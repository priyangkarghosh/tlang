# -------------------------------------------------------------
# @file          attribute_manager.py
# @author        Priyangkar Ghosh
# @created       2025-06-10
# @description   Finds the `[name(args)]` and `#name<args>` attributes of a module and runs them.
# @license       MIT
# -------------------------------------------------------------

import logging
logger = logging.getLogger(__name__)

import regex as re
import bisect

from tlang.frontend.attribute import Attribute
from tlang.frontend.attribute_handlers import REGISTRY
from tlang.frontend.attribute_registry import AttrCtx, Diagnostics, Scope, bind_params
from tlang.errors import SourceLocation, TlangSyntaxError
from tlang.frontend.function_manager import FunctionList
from tlang.shader_source_line import ShaderSourceLine
from tlang.shader_utils import mask_comments_and_strings


_BLOCK_OPEN = re.compile(r'\s*\[')
_PROTOTYPE = re.compile(r'\s*[A-Za-z_]\w*(?:\s+(?!layout\b)\w+)+\s*\(')
# possessive, as a parenthesis that never closes would take exponential time
ATTR_PATTERN = re.compile(
    r'''
    (?P<name>\w+!?)
    (?:\( (?P<args> (?: [^()]++ | \( (?&args) \) )*+ ) \))?
    ''',
    re.VERBOSE | re.DOTALL
)
ALT_ATTR_PATTERN = re.compile(r'#(?P<name>\w+!?)\s*<\s*(?P<args>.*?)\s*>')

# far longer than any attribute takes, so that one that hangs is an error
ATTR_MATCH_TIMEOUT_SECONDS = 5.0

# the list keeps the commas in `precompile=[1, 2]` from splitting it
ARG_PATTERN = re.compile(r"""
    \s*
    (?:@?(?P<key>\w+)\s*=\s*)?
    (?P<value>
        '[^']*'
        |"[^"]*"
        |\[[^\[\]]*\]
        |[^,]+
    )
    \s*(?:,|$)
""", re.VERBOSE)


def _leading_blocks(masked: str) -> tuple[list[tuple[int, int]], int]:
    """The inside of each '[...]' that `masked` starts with, and where the last one ends."""
    blocks: list[tuple[int, int]] = []
    end = 0
    while (opening := _BLOCK_OPEN.match(masked, end)):
        depth = 0
        for i in range(opening.end() - 1, len(masked)):
            if masked[i] == '[': depth += 1
            elif masked[i] == ']': depth -= 1
            if not depth: break
        else:
            break
        blocks.append((opening.end(), i))
        end = i + 1
    return blocks, end


class AttributeManager:
    @classmethod
    def match_attr(cls, attr_str: str, location: SourceLocation | None = None) -> Attribute | None:
        text = attr_str.strip()
        try:
            m = ATTR_PATTERN.fullmatch(text, timeout=ATTR_MATCH_TIMEOUT_SECONDS)
        except TimeoutError:
            name = nm.group(0) if (nm := re.match(r'\w+!?', text)) else text
            raise TlangSyntaxError(
                f"Attribute '{name}' took longer than {ATTR_MATCH_TIMEOUT_SECONDS:g}s to parse "
                f"-- aborting instead of hanging. This usually means unbalanced parentheses "
                f"somewhere in its argument list.", location,
            )
        if m:
            raw_args = m.group('args') or ''
            return Attribute(m.group('name'), raw_args, *cls.split_args(m.group('name'), raw_args))
        return None

    @classmethod
    def split_args(cls, name: str, raw_args: str) -> tuple[list[str], dict[str, str]]:
        """An attribute's arguments. One that takes GLSL has none: its handler reads `raw_args`."""
        if REGISTRY.is_raw(name): return [], {}
        return cls.parse_args(raw_args)

    @staticmethod
    def parse_args(arg_str: str) -> tuple[list[str], dict[str, str]]:
        args: list[str] = []
        kwargs: dict[str, str] = {}
        # masked, as a comment may hold a comma
        masked = mask_comments_and_strings(arg_str, mask_strings=False)
        for m in ARG_PATTERN.finditer(masked):
            val = m.group("value").strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
                val = val[1:-1].strip()

            if len(val):
                key = m.group("key")
                if key: kwargs[key] = val
                else: args.append(val)
        return args, kwargs

    @classmethod
    def split_attr_block(
        cls, block_str: str, location: SourceLocation | None = None,
        diagnostics: Diagnostics | None = None,
    ) -> list[Attribute]:
        attrs: list[Attribute] = []
        stack_depth = start = 0
        masked = mask_comments_and_strings(block_str)

        def fail(message: str) -> None:
            if diagnostics is None: raise TlangSyntaxError(message, location)
            diagnostics.fail(message, location, TlangSyntaxError)

        def take(end: int) -> None:
            part = masked[start:end]  # blank where a comment comes before or after the attribute
            if not part.strip(): return
            text = block_str[start + len(part) - len(part.lstrip()):start + len(part.rstrip())]
            if (attr := cls.match_attr(text, location)) is None:
                fail(f"Malformed attribute '{text}' in [{block_str.strip()}]. "
                     f"Expected 'name' or 'name(args)'.")
                return
            attrs.append(attr)

        for i, c in enumerate(masked):
            if c == '(': stack_depth += 1
            elif c == ')': stack_depth -= 1
            elif c == ',' and not stack_depth:
                take(i)
                start = i + 1

        if stack_depth != 0:
            fail(f"Unbalanced parentheses in attribute block [{block_str.strip()}]"
                 f" ({'missing' if stack_depth > 0 else 'unexpected'} ')')")
            return attrs
        take(len(masked))
        return attrs

    @classmethod
    def process_attrs(
        cls, shader_name: str, src_map: dict[int, ShaderSourceLine], funcs: FunctionList, strict: bool = True,
    ) -> list[Attribute]:
        diagnostics = Diagnostics(strict=strict)
        cls._attach_func_ctx_attrs(shader_name, funcs, diagnostics)
        return cls._attach_glob_ctx_attrs(shader_name, src_map, funcs, diagnostics)

    @classmethod
    def _dispatch_global(
        cls, attr: Attribute, shader_name: str, funcs: FunctionList, index: int,
        glob_attachments: list[Attribute], diagnostics: Diagnostics,
        src_map: dict[int, ShaderSourceLine] | None = None, end_index: int | None = None,
        line_tail: str = '',
    ) -> tuple[str, bool]:
        """The text that replaces an attribute, and whether it replaces the rest of its line too."""
        if (rows := REGISTRY.resolve_scope(attr.name, Scope.GLOBAL, attr.location, diagnostics)) is None:
            return '', False  # diagnosed by resolve_scope
        spec = rows[0]  # rows of one name agree on `deferred`

        if spec.deferred:
            # ShaderProcessor runs it, when it knows the function's stage
            if fn := funcs.find_next(index): fn.attrs.append(attr)
            else: diagnostics.fail(f"[{attr.name}]: no function follows it", attr.location)
            return f"//<<ATTR '{attr.name}'>>//\n", False

        assert spec.handler is not None, f"attribute '{attr.name}' is non-deferred but has no handler"
        bound = bind_params(spec.params, attr, REGISTRY.canonical, spec.variadic)
        ctx = AttrCtx(
            shader_name=shader_name, diagnostics=diagnostics, attr=attr,
            funcs=funcs, index=index, glob_attachments=glob_attachments,
            src_map=src_map, end_index=end_index, line_tail=line_tail,
        )
        spec.handler(ctx, bound)
        text = ctx.result if ctx.result is not None else f"//<<ATTR '{attr.name}'>>//\n"
        return text, ctx.tail_consumed

    @classmethod
    def _dispatch_funcbody(cls, attr: Attribute, shader_name: str, diagnostics: Diagnostics) -> str:
        if (rows := REGISTRY.resolve_scope(attr.name, Scope.FUNCBODY, attr.location, diagnostics)) is None:
            return ''
        spec = rows[0]
        if spec.literal is not None: return spec.literal
        if spec.handler is not None:
            bound = bind_params(spec.params, attr, REGISTRY.canonical, spec.variadic)
            spec.handler(AttrCtx(shader_name=shader_name, diagnostics=diagnostics, attr=attr), bound)
            return f"//<<ATTR '{attr.name}'>>//\n"
        return ''

    @classmethod
    def _attach_func_ctx_attrs(cls, shader_name: str, funcs: FunctionList, diagnostics: Diagnostics):
        for func in funcs.items:
            line_indices, i = sorted(func.line_body), 0
            while i < len(line_indices):
                idx_out, repl = cls._process_attr_line(
                    shader_name, line_indices[i], func.line_body, Scope.FUNCBODY, diagnostics
                )
                func.line_body[idx_out].data = repl
                i = bisect.bisect_right(line_indices, idx_out)

    @classmethod
    def _attach_glob_ctx_attrs(
        cls, shader_name: str, src_map: dict[int, ShaderSourceLine], funcs: FunctionList, diagnostics: Diagnostics,
    ) -> list[Attribute]:
        glob_attachments: list[Attribute] = []
        line_indices, i = sorted(src_map), 0
        while i < len(line_indices):
            idx_out, repl = cls._process_attr_line(
                shader_name, line_indices[i], src_map, Scope.GLOBAL, diagnostics,
                funcs=funcs, glob_attachments=glob_attachments
            )
            src_map[idx_out].data = repl
            i = bisect.bisect_right(line_indices, idx_out)
        return glob_attachments

    @classmethod
    def _process_attr_line(
        cls,
        shader_name: str,
        index: int,
        map: dict[int, ShaderSourceLine],
        scope: Scope,
        diagnostics: Diagnostics,
        **kwargs
    ) -> tuple[int, str]:
        init = map[index].data
        stripped = init.lstrip()
        if stripped.startswith('['):
            return cls._process_block_attr_line(shader_name, index, map, scope, diagnostics, **kwargs)
        if stripped.startswith('#'):
            return cls._process_alt_attr_line(shader_name, index, map, scope, diagnostics, init, **kwargs)
        return index, init

    @classmethod
    def _process_block_attr_line(
        cls,
        shader_name: str,
        index: int,
        map: dict[int, ShaderSourceLine],
        scope: Scope,
        diagnostics: Diagnostics,
        **kwargs
    ) -> tuple[int, str]:
        # an error must leave `map` as it was, so it changes last
        start_index, init = index, map[index].data
        line_str = init
        while True:
            masked = mask_comments_and_strings(line_str)
            if masked.count('[') <= masked.count(']') or (index + 1) not in map: break
            index += 1
            line_str += map[index].data
        end_index = index

        def handle_attr(attr: Attribute, tail: str) -> tuple[str, bool]:
            if scope is Scope.GLOBAL:
                return cls._dispatch_global(
                    attr, shader_name, kwargs['funcs'], start_index, kwargs['glob_attachments'],
                    diagnostics, src_map=map, end_index=end_index, line_tail=tail,
                )
            return cls._dispatch_funcbody(attr, shader_name, diagnostics), False

        # what follows the attributes may have brackets of its own, as in `[buffer] vec2 name[];`
        location = map[start_index].location(start_index)
        blocks, run_end = _leading_blocks(masked)
        tail = line_str[run_end:]
        if _BLOCK_OPEN.match(masked, run_end):
            diagnostics.fail(f"'{tail.strip().splitlines()[0]}' has no closing ']'", location, TlangSyntaxError)
            return start_index, init

        attrs: list[Attribute] = []
        for start, end in blocks:
            for attr in cls.split_attr_block(line_str[start:end].strip(), location, diagnostics):
                attr.location = location
                attr.args_line = start_index + line_str.count('\n', 0, line_str.find(attr.raw_args, start))
                attrs.append(attr)

        if scope is Scope.GLOBAL and attrs and _PROTOTYPE.match(masked, run_end):
            diagnostics.fail(
                f"[{attrs[-1].name}] goes on a function's definition, not on a declaration of it "
                f"('{tail.strip().splitlines()[0]}')", location, TlangSyntaxError,
            )

        out_line, tail_consumed = '', False
        for i, attr in enumerate(attrs):
            piece, consumed = handle_attr(attr, tail if i == len(attrs) - 1 else '')
            out_line += piece
            if i == len(attrs) - 1 and consumed: tail_consumed = True

        if not tail_consumed: out_line += tail

        for i in range(start_index, end_index): map[i].data = '\n'
        return end_index, out_line

    @classmethod
    def _process_alt_attr_line(
        cls,
        shader_name: str,
        index: int,
        map: dict[int, ShaderSourceLine],
        scope: Scope,
        diagnostics: Diagnostics,
        line: str,
        **kwargs
    ) -> tuple[int, str]:
        # not an attribute, but #define and the like
        if not (match := ALT_ATTR_PATTERN.search(line)):
            return index, line

        raw_args = match.group('args') or ''
        attr = Attribute(match.group('name'), raw_args, *cls.split_args(match.group('name'), raw_args), location=map[index].location(index))
        if scope is Scope.GLOBAL:
            replacement, _tail_consumed = cls._dispatch_global(
                attr, shader_name, kwargs['funcs'], index, kwargs['glob_attachments'],
                diagnostics, src_map=map, end_index=index,
            )
        else:
            replacement = cls._dispatch_funcbody(attr, shader_name, diagnostics)
        return index, replacement + line[match.end():]
