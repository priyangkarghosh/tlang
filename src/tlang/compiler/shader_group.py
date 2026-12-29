# -------------------------------------------------------------
# @file          shader_group.py
# @description   ShaderGroup: the kernels and pipelines under one folder of shaders.
# @license       MIT
# -------------------------------------------------------------

from __future__ import annotations

import difflib
from collections.abc import Callable, Iterator, Mapping, Sequence
from enum import IntEnum
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from tlang.compiler.extern_types import definition, extern_dtype, extern_packer, int_enum
from tlang.compiler.rewrite import listed
from tlang.errors import SourceLocation, TlangAttributeError

if TYPE_CHECKING:
    from tlang.compiler.shader import Shader
    from tlang.compiler.struct_packer import StructPacker
    from tlang.runtime.buffer_layout import BufferLayout
    from tlang.runtime.kernel import Kernel
    from tlang.runtime.pipeline import Pipeline


class ShaderGroup:
    """The kernels and pipelines of a module, or of a folder of them, as attributes.

    Example:
        shaders.optics.bind(_scene=scene)
        shaders.optics.probe_find.dispatch()

        shaders.cascade.reciprocal[3].recip.dispatch()  # a precompiled variant of a module

    Where a module and a kernel have the same name, it is the module.
    """

    def __init__(
        self, prefix: str, shaders: Mapping[str, Shader],
        failures: Mapping[str, Sequence[Exception]] | None = None,
    ) -> None:
        def inside(name: str) -> bool: return not prefix or name == prefix or name.startswith(under)

        under = prefix + '.' if prefix else ''
        self._prefix = prefix
        self._modules = {name: shader for name, shader in shaders.items() if inside(name)}
        self._failures = {name: errors for name, errors in (failures or {}).items() if inside(name)}
        self._children = {name[len(under):].split('.')[0]
                          for name in (*self._modules, *self._failures) if name != prefix}
        self._artifacts: dict[str, Kernel | Pipeline] | None = None
        self._shared: dict[str, list[str]] = {}  # the modules of a name that several have
        self._groups: dict[str, ShaderGroup] = {}
        self._layouts: dict[str, BufferLayout] = {}
        self._variant_groups: dict[tuple[Any, ...], ShaderGroup] = {}

    @property
    def prefix(self) -> str:
        return self._prefix

    @property
    def kernels(self) -> dict[str, Kernel]:
        """Its kernels by name. Raises if two of its modules share a name."""
        from tlang.runtime.kernel import Kernel
        return self._of_kind(Kernel)

    @property
    def pipelines(self) -> dict[str, Pipeline]:
        """Its pipelines by name. Raises if two of its modules share a name."""
        from tlang.runtime.pipeline import Pipeline
        return self._of_kind(Pipeline)

    def _of_kind[T](self, kind: type[T]) -> dict[str, T]:
        members = self._members()
        for name, modules in self._shared.items():
            if not any(isinstance(self._modules[m].artifacts[name], kind) for m in modules): continue
            raise KeyError(self._shared_message(name))  # an AttributeError would go to __getattr__
        return {name: a for name, a in members.items() if isinstance(a, kind)}

    @property
    def default_barrier_bits(self) -> int | None:
        """Every kernel's `default_barrier_bits`, or None if they differ."""
        bits = {kernel.default_barrier_bits for kernel in self._all_kernels()}
        return bits.pop() if len(bits) == 1 else None

    @default_barrier_bits.setter
    def default_barrier_bits(self, bits: int) -> None:
        for kernel in self._all_kernels(): kernel.default_barrier_bits = bits

    def bind(self, **resources: Any) -> None:
        """Binds these to every kernel and pipeline. Each takes the names it uses."""
        for artifact in self._all(): artifact._bind(resources)

    def layout(self, buffer: str) -> BufferLayout:
        """How a buffer's members are laid out, from a kernel or pipeline that uses it."""
        from tlang.runtime.buffer_layout import layout_of

        if buffer in self._layouts: return self._layouts[buffer]
        found: dict[str, BufferLayout] = {}
        names: set[str] = set()
        for label, artifact in self._labelled():
            used = {*artifact.bindings, *artifact.uniform_blocks}
            if buffer in used: found[label] = layout_of(artifact, buffer)
            names |= used
        if not found:
            near = difflib.get_close_matches(buffer, names, n=1)
            raise KeyError(f"no kernel or pipeline uses a buffer '{buffer}'"
                           + (f". Did you mean '{near[0]}'?" if near else ''))

        (first, layout), *others = found.items()
        for other, its_layout in others:
            if its_layout == layout: continue
            raise KeyError(f"'{first}' and '{other}' declare buffer '{buffer}' differently: "
                           f"get it from one of their modules")
        self._layouts[buffer] = layout
        return layout

    def enum(self, name: str) -> type[IntEnum]:
        """An `[extern] enum` of these modules, as an `IntEnum`.

        Example:
            Held = shaders.enum('Held')
            Held.MEDIUM  # <Held.MEDIUM: 1>
        """
        return int_enum(self._extern('enum', name, lambda shader: shader._extern_enums))

    def constant(self, name: str) -> Any:
        """An `[extern]` constant's value: the one `ShaderManager` was given, else its default.

        A struct's is a dict of its members.
        """
        extern = self._extern('constant', name, lambda shader: shader.externs)
        if not extern.resolved:
            first = extern.precompile[0]
            raise KeyError(f"'{name}' is precompiled for each of {list(extern.precompile)}: pick "
                           f"one, as in shaders.{extern.module}[{first!r}].constant('{name}')")
        return extern.value

    def struct(self, name: str) -> np.dtype:
        """An `[extern] struct`'s numpy dtype, as std430 lays out an item of an array in a buffer.

        It's the dtype that `layout()` gives a `[buffer] Name items[];`.
        """
        return extern_dtype(self._extern('struct', name, lambda shader: shader._extern_structs))

    def packer(self, name: str) -> StructPacker:
        """An `[extern] struct`'s packer, which writes an item to a buffer from its members by name.

        It lays the item out as `struct()` does, and is as fast as a `struct.Struct`.

        Example:
            cell = shaders.packer('CellHeader')
            cell.pack_into(data, i * cell.size, interiorShape=-1, shapeStart=0, held=Held.SPANS,
                           _pad0=0)
        """
        return extern_packer(self._extern('struct', name, lambda shader: shader._extern_structs))

    def _extern(self, kind: str, name: str, declared: Callable[[Shader], Mapping[str, Any]]) -> Any:
        """The declaration of `name` that these modules share."""
        found = [(module, decl) for module, shader in sorted(self._modules.items())
                 if (decl := declared(shader).get(name)) is not None]
        if not found: self._missing(kind, name, declared)

        distinct: list[tuple[tuple, str]] = []
        for module, decl in found:
            if all(definition(decl) != seen for seen, _ in distinct):
                distinct.append((definition(decl), module))
        if len(distinct) > 1:
            modules = [module for _, module in distinct]
            raise KeyError(f"{listed([repr(m) for m in modules])} declare {kind} '{name}' "
                           f"differently: get it from one of them, as in "
                           f"shaders.{modules[0]}.{kind}('{name}')")
        return found[0][1]

    def _missing(
        self, kind: str, name: str, declared: Callable[[Shader], Mapping[str, Any]],
    ) -> NoReturn:
        for module, shader in sorted(self._modules.items()):
            if (line := shader._hidden.get(kind, {}).get(name)) is None: continue
            if kind == 'constant': how = f"declare it as one, such as '[extern] int {name} = 4;'"
            else: how = f"write '[extern] {kind} {name} {{ ... }};'"
            message = f"{kind} '{name}' isn't an [extern], so Python can't read it: {how}"
            raise TlangAttributeError(message, SourceLocation(module, line))
        for module, errors in self._failures.items():
            raise KeyError(f"no [extern] {kind} '{name}', as module '{module}' failed to "
                           f"build") from errors[0]

        names = {other for shader in self._modules.values() for other in declared(shader)}
        near = difflib.get_close_matches(name, names, n=1)
        raise KeyError(f"no [extern] {kind} '{name}'"
                       + (f" under '{self._prefix}'" if self._prefix else '')
                       + (f". Did you mean '{near[0]}'?" if near else ''))

    def _labelled(self) -> Iterator[tuple[str, Kernel | Pipeline]]:
        # each with a name of its own, those of each variant included
        for module, shader in self._modules.items():
            for key, built in shader.variants.items() or [((), shader)]:
                values = f"[{', '.join(f'{k}={v!r}' for k, v in key)}]" if key else ''
                for name, artifact in built.artifacts.items():
                    yield f'{module}:{name}{values}', artifact

    def _all(self) -> Iterator[Kernel | Pipeline]:
        return (artifact for _, artifact in self._labelled())

    def _all_kernels(self) -> Iterator[Kernel]:
        return (a for a in self._all() if hasattr(a, 'dispatch'))

    def __getitem__(self, key: Any) -> ShaderGroup:
        values = key if isinstance(key, tuple) else (key,)
        group = self._variant_groups.get(values)
        if group is not None: return group

        shader = self._modules.get(self._prefix)
        if shader is None or not shader.variants:
            raise KeyError(
                f"'{self._prefix}' is not a module with [extern(precompile=[...])] variants")
        axes = [e for e in shader.externs.values() if e.precompile]
        if len(values) != len(axes):
            raise KeyError(f"'{self._prefix}' takes {len(axes)} variant value(s), for "
                           f"{', '.join(a.name for a in axes)} in that order")
        variant = shader.variants.get(tuple(sorted(zip((a.name for a in axes), values))))
        if variant is None:
            allowed = '; '.join(f'{a.name} in {list(a.precompile)}' for a in axes)
            raise KeyError(f"'{self._prefix}[{key!r}]' was not precompiled ({allowed})")

        group = self._variant_groups[values] = ShaderGroup(self._prefix, {self._prefix: variant})
        return group

    def _members(self) -> dict[str, Kernel | Pipeline]:
        if self._artifacts is None:
            artifacts: dict[str, Kernel | Pipeline] = {}
            owners: dict[str, str] = {}
            for module, shader in sorted(self._modules.items()):
                for name, artifact in shader.artifacts.items():
                    if name in artifacts and artifacts[name] is not artifact:
                        self._shared.setdefault(name, [owners[name]]).append(module)
                    artifacts[name], owners[name] = artifact, module
            self._artifacts = artifacts
        return self._artifacts

    def _shared_message(self, name: str) -> str:
        return (f"'{name}' is in both {' and '.join(repr(m) for m in self._shared[name])}: "
                f"get it from one module")

    def _underscored(self, name: str) -> str:
        # Python and other libraries ask for names of their own, also before __init__ has run
        if name.startswith('__') or '_children' not in self.__dict__: return name
        if name in self._children:
            path = f'{self._prefix}.{name}' if self._prefix else name
            if path not in self._modules: return f"'{name}' starts with an underscore: rename the folder"
            return f"'{name}' starts with an underscore: get it with shaders['{path}'].group"
        for module, shader in self._modules.items():
            if name not in shader.artifacts: continue
            return (f"'{name}' starts with an underscore: get it with "
                    f"shaders['{module}'].artifacts['{name}']")
        return name

    def __getattr__(self, name: str) -> Any:
        if name.startswith('_'): raise AttributeError(self._underscored(name))
        if name in self._children:
            group = self._groups.get(name)
            if group is None:
                group = self._groups[name] = ShaderGroup(
                    f'{self._prefix}.{name}' if self._prefix else name, self._modules, self._failures)
            return group
        members = self._members()
        if name in members:
            if name in self._shared: raise AttributeError(self._shared_message(name))
            return members[name]
        for module, errors in self._failures.items():
            raise AttributeError(f"no '{name}', as module '{module}' failed to build") from errors[0]
        for module, shader in self._modules.items():
            if not any(name in variant.artifacts for variant in shader.variants.values()): continue
            axes = [e for e in shader.externs.values() if e.precompile]
            allowed = '; '.join(f'{a.name} in {list(a.precompile)}' for a in axes)
            first = ', '.join(repr(a.precompile[0]) for a in axes)
            raise AttributeError(f"'{module}' is precompiled for each value of its constants "
                                 f"({allowed}): pick one, as in {module}[{first}].{name}")
        near = difflib.get_close_matches(name, (*self._children, *members), n=1)
        raise AttributeError(f"no kernel, pipeline or module '{name}'"
                             + (f" under '{self._prefix}'" if self._prefix else '')
                             + (f". Did you mean '{near[0]}'?" if near else ''))

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *self._members(), *self._children})

    def __repr__(self) -> str:
        return f'ShaderGroup({self._prefix!r}, {len(self._modules)} modules)'
