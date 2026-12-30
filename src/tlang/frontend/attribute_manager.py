# -------------------------------------------------------------
# @file          attribute_manager.py
# @author        Priyangkar Ghosh
# @created       2025-06-10
# @description   Finds the `[name(args)]` attributes of a module and runs them.
# @license       MIT
# -------------------------------------------------------------

from itertools import accumulate

import regex as re

from tlang.frontend.attribute import Attribute
from tlang.frontend.attribute_handlers import REGISTRY
from tlang.frontend.attribute_registry import AttrCtx, Diagnostics, bind_params
from tlang.errors import SourceLocation, TlangSyntaxError
from tlang.frontend.function_manager import FunctionList
from tlang.shader_source_line import ShaderSourceLine
from tlang.shader_utils import mask_comments_and_strings, mask_directives


_BLOCK_OPEN = re.compile(r'\s*\[')
_LINE_START = re.compile(r'[^\S\n]*\[')
_LINE_MIDDLE = re.compile(r';[ \t]*\[')
_PROTOTYPE = re.compile(r'\s*[A-Za-z_]\w*(?:\s+(?!layout\b)\w+)+\s*\(')
# possessive, as a parenthesis that never closes would take exponential time
ATTR_PATTERN = re.compile(
    r'''
    (?P<name>\w+)\s*
    (?:\( (?P<args> (?: [^()]++ | \( (?&args) \) )*+ ) \))?
    ''',
    re.VERBOSE | re.DOTALL
)

# the list keeps the commas in `precompile=[1, 2]` from splitting it
ARG_PATTERN = re.compile(r"""
    \s*
    (?:(?P<key>\w+)\s*=\s*)?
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
    def match_attr(cls, attr_str: str) -> Attribute | None:
        if (m := ATTR_PATTERN.fullmatch(attr_str.strip())) is None: return None
        name, raw_args = m.group('name'), m.group('args') or ''
        # one that takes GLSL has no arguments: its handler reads `raw_args`
        is_raw = (spec := REGISTRY.get(name)) is not None and spec.raw
        return Attribute(name, raw_args, *([], {}) if is_raw else cls.parse_args(raw_args))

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
                if key in kwargs: raise TlangSyntaxError(f"'{key}' is given twice")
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
            try: attr = cls.match_attr(text)
            except TlangSyntaxError as e: return fail(f'[{text}]: {e.message}')
            if attr is None:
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
        """Runs a module's attributes, and returns those that no handler takes."""
        diagnostics = Diagnostics(strict=strict)
        left: list[Attribute] = []
        done = 0

        # one in a comment or a macro isn't an attribute
        lines = [src_map[index].data for index in sorted(src_map)]
        masked = mask_directives(mask_comments_and_strings(''.join(lines) + '\n\n;', mask_strings=False))
        if masked[-1] != ';':
            opens = max(index for index in src_map if '/*' in src_map[index].data)
            diagnostics.fail("a '/*' here never ends", SourceLocation(shader_name, opens), TlangSyntaxError)
        starts = list(accumulate(map(len, lines), initial=0))
        for index, start, end in zip(sorted(src_map), starts, starts[1:]):
            if _LINE_MIDDLE.search(masked, start, end):
                diagnostics.fail('an attribute goes at the start of a line', SourceLocation(shader_name, index),
                                 TlangSyntaxError)
            if index <= done or not _LINE_START.match(masked, start): continue
            done = cls._process_line(shader_name, index, src_map, funcs, left, diagnostics)
        cls._check_places(src_map, funcs, diagnostics)
        return left

    @staticmethod
    def _check_places(
        src_map: dict[int, ShaderSourceLine], funcs: FunctionList, diagnostics: Diagnostics,
    ) -> None:
        """Only other attributes may come between a function and its own."""
        for fn in funcs.items:
            if not fn.attrs: continue
            attr = fn.attrs[0]
            lines = range(attr.location.line, fn.line_start)
            text = ''.join(src_map[n].data for n in lines if n in src_map)
            if mask_directives(mask_comments_and_strings(text)).strip():
                diagnostics.fail(f"[{attr.name}] goes just before '{fn.name}', so move what is "
                                 f"between them", attr.location, TlangSyntaxError)

    @classmethod
    def _process_line(
        cls, shader_name: str, index: int, src_map: dict[int, ShaderSourceLine], funcs: FunctionList,
        left: list[Attribute], diagnostics: Diagnostics,
    ) -> int:
        """Runs the attributes that start at `index`, and returns the line they end on."""
        # an error must leave `src_map` as it was, so it changes last
        end_index, text = index, src_map[index].data
        while True:
            masked = mask_comments_and_strings(text)
            if masked.count('[') <= masked.count(']') or end_index + 1 not in src_map: break
            end_index += 1
            text += src_map[end_index].data

        # what follows the attributes may have brackets of its own, as in `[buffer] vec2 name[];`
        location = src_map[index].location(index)
        blocks, run_end = _leading_blocks(masked)
        tail = text[run_end:]
        if _BLOCK_OPEN.match(masked, run_end):
            diagnostics.fail(f"'{tail.strip().splitlines()[0]}' has no closing ']'", location, TlangSyntaxError)
            return index

        attrs: list[Attribute] = []
        for start, end in blocks:
            for attr in cls.split_attr_block(text[start:end].strip(), location, diagnostics):
                attr.location = location
                attr.args_line = index + text.count('\n', 0, text.find(attr.raw_args, start))
                attrs.append(attr)

        of_definitions = [attr.name for attr in attrs if attr.name != 'abstract']
        if of_definitions and _PROTOTYPE.match(masked, run_end):
            diagnostics.fail(
                f"[{of_definitions[-1]}] goes on a function's definition, not on a declaration of "
                f"it ('{tail.strip().splitlines()[0]}')", location, TlangSyntaxError,
            )

        for attr in attrs:
            if (spec := REGISTRY.find(attr, diagnostics)) is None: continue
            if spec.deferred:
                # ShaderProcessor runs it, when it knows the function's stage
                if fn := funcs.find_next(index): fn.attrs.append(attr)
                else: diagnostics.fail(f"[{attr.name}]: no function follows it", location)
                continue

            args = bind_params(spec.params, attr, spec.variadic)
            if spec.handler is None:
                left.append(attr)
                continue

            ctx = AttrCtx(shader_name, diagnostics, attr, funcs, src_map, index, end_index,
                          line_tail=tail if attr is attrs[-1] else '')
            spec.handler(ctx, args)
            if attr is attrs[-1]: tail = ctx.line_tail

        for i in range(index, end_index): src_map[i].data = '\n'
        src_map[end_index].data = tail
        return end_index
