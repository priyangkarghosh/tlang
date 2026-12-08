# -------------------------------------------------------------
# @file          shader_group.py
# @description   The modules under one dotted prefix of a ShaderManager's tree, with their
#                kernels and pipelines as attributes: `shaders.optics.probe_find`.
# -------------------------------------------------------------

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from tlang.compiler.shader import Shader
    from tlang.runtime.kernel import Kernel
    from tlang.runtime.pipeline import Pipeline


class ShaderGroup:
    """The modules at and under one dotted prefix of a shader tree.

    Each kernel and pipeline of those modules is an attribute, as is the group one level down:
    `shaders.optics.probe_find`, `shaders.optics.probes`. A name that is both, or an artifact name
    two modules share, raises on access. A module with `[extern(precompile=[...])]` axes is indexed by
    their values in declaration order: `shaders.cascade.reciprocal[3]` is that variant's group. The group
    holds the same Kernel objects as its modules, so setting a group's barrier bits reaches every use.
    """

    def __init__(self, prefix: str, shaders: Mapping[str, Shader]) -> None:
        self._prefix = prefix
        self._modules = {name: shader for name, shader in shaders.items()
                         if name == prefix or name.startswith(prefix + '.')}
        self._children = {name[len(prefix) + 1:].split('.')[0] for name in self._modules if name != prefix}
        self._artifacts: dict[str, Kernel | Pipeline] | None = None
        self._shared: dict[str, list[str]] = {}  # artifact names more than one module uses -> those modules
        self._groups: dict[str, ShaderGroup] = {}
        self._variant_groups: dict[tuple[Any, ...], ShaderGroup] = {}

    @property
    def prefix(self) -> str:
        return self._prefix

    @property
    def kernels(self) -> dict[str, Kernel]:
        from tlang.runtime.kernel import Kernel
        members = self._members()
        if self._shared: raise AttributeError(self._shared_message(next(iter(self._shared))))
        return {name: a for name, a in members.items() if isinstance(a, Kernel)}

    @property
    def default_barrier_bits(self) -> int | None:
        """The kernels' shared `Kernel.default_barrier_bits`, or None while they differ. Setting it sets every kernel's."""
        bits = {kernel.default_barrier_bits for kernel in self._all_kernels()}
        return bits.pop() if len(bits) == 1 else None

    @default_barrier_bits.setter
    def default_barrier_bits(self, bits: int) -> None:
        for kernel in self._all_kernels():
            kernel.default_barrier_bits = bits

    def _built(self) -> list[Shader]:
        """Every module's built Shaders: the module itself, or each of its variants."""
        return [built for shader in self._modules.values() for built in (shader.variants.values() or [shader])]

    def _all_kernels(self) -> list[Kernel]:
        return [kernel for shader in self._built() for kernel in shader.kernels.values()]

    def bind(self, **resources: Any) -> None:
        """Binds every kernel and pipeline in the group, variants included. Each takes only the names it uses."""
        for shader in self._built():
            for artifact in (*shader.kernels.values(), *shader.pipelines.values()):
                artifact.bind(**resources)

    def __getitem__(self, key: Any) -> ShaderGroup:
        values = key if isinstance(key, tuple) else (key,)
        group = self._variant_groups.get(values)
        if group is not None: return group

        shader = self._modules.get(self._prefix)
        if shader is None or not shader.variants:
            raise KeyError(f"'{self._prefix}' is not a module with [extern(precompile=[...])] variants")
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
                for name, artifact in (*shader.kernels.items(), *shader.pipelines.items()):
                    if name in artifacts and artifacts[name] is not artifact:
                        self._shared.setdefault(name, [owners[name]]).append(module)
                    artifacts[name], owners[name] = artifact, module
            self._artifacts = artifacts
        return self._artifacts

    def _shared_message(self, name: str) -> str:
        return f"'{name}' is in both {' and '.join(repr(m) for m in self._shared[name])}: get it from one module"

    def __getattr__(self, name: str) -> Any:
        if name.startswith('_'): raise AttributeError(name)
        members = self._members()
        if name in members:
            if name in self._children:
                raise AttributeError(f"'{self._prefix}.{name}' is both a kernel or pipeline and a module group")
            if name in self._shared: raise AttributeError(self._shared_message(name))
            return members[name]
        if name in self._children:
            group = self._groups.get(name)
            if group is None:
                group = self._groups[name] = ShaderGroup(f'{self._prefix}.{name}', self._modules)
            return group
        if any(shader.variants for shader in self._modules.values()):
            raise AttributeError(f"no kernel, pipeline or module '{name}' under '{self._prefix}'. "
                                 f"Kernels of a module with precompiled variants come from indexing it")
        raise AttributeError(f"no kernel, pipeline or module '{name}' under '{self._prefix}'")

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *self._members(), *self._children})

    def __repr__(self) -> str:
        return f'ShaderGroup({self._prefix!r}, {len(self._modules)} modules)'
