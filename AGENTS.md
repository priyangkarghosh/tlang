tlang is a GLSL preprocessor for Python and ModernGL, published as a library. This file holds the conventions for
working on it. How the compiler works is in `docs/architecture.md`, and how to use tlang is in `docs/usage.md`.
`CLAUDE.md` imports this file.

Code from before these rules doesn't follow all of them. Bring what you change into line, and leave the rest for a
change of its own.

## Principles

- **The `.tlang` syntax and the public API are the product.** The public API is what `tlang/__init__.py` exports,
  and the public members of those classes. Refactoring never makes a user edit a shader or a call. A break is a
  decision for the maintainer.
- **Imports run one way**: `compiler`, then `frontend`, then the leaves. `runtime` takes nothing from the first two.
  What the runtime needs from the compiler is handed to it when a kernel is built. `tests/test_layers.py` checks
  this.
- **No GLSL parser.** tlang finds attributes, function headers and blocks. What a program uses is the driver's to
  say, so ask it by reflection before scanning text. A scan that can't be sure errs to the safe side.
- **The dead-code passes stay.** The driver strips unused code too, but it counts a program's blocks and images as
  declared, before it strips any. Without the passes, a kernel that includes a large module doesn't compile.
- **Fail early, at the cause.** A mistake raises when the tree builds or the resource is bound, not as a wrong picture
  later.

## Comments and docstrings

- **Public classes, functions and methods have a docstring**, unless the name and signature already say everything.
  Private ones have one only for what the code can't show.
- **Docstrings are short and easy to understand.** Most are one sentence saying what the thing does. Add a second
  only for what a caller must know, such as a unit or a side effect. A class may have a short example. There are no
  `Args:` or `Returns:` sections.
- How it works inside goes in a comment, and design reasoning in `docs/`.
- Use the exact technical term, not a paraphrase of it: "per-frame", "lazily", "idempotent".
- **Comments are concise**: one short line in lowercase, without a full stop. They say why, not what the code shows.
  A GL or driver rule is named (`C5058`), as nobody can guess it.
- Write short, plain sentences. Split a chain of clauses into sentences, or into a list.
- Each line of a comment is one whole sentence, or one whole label. A second sentence starts a new line. One that doesn't
  fit a line is too long, so shorten or split it, never wrap it.
- A comment makes sense to someone who hasn't read the code around it. Name the things it is about instead of `it`,
  `that` or `what is there`.
- Rename, split a function or add a named local before adding a comment.
- Comments describe the code as it is. They carry no history ("used to", "now", "no longer"), no commented-out code
  and no names of plans or tickets. History goes in the commit message and `CHANGELOG.md`.
- A file opens with the `@file` / `@description` / `@license` header, its description one to three lines. There are no
  section dividers. A file that needs them holds two concepts.

## Formatting

- Lines are at most 100 characters in Python and 120 in Markdown. Lift part of a long expression into a named local
  rather than breaking it mid-call.
- A module reads top to bottom as imports, type aliases, constants, helpers, classes. Imports come in three sorted
  groups: the standard library, third party, `tlang`.
- Put a blank line between a function's steps.
- A helper or a variable for a one-liner exists only when it is used several times or the line is long.
- Single quotes for strings, unless the string holds one.
- A constant's value shows where it comes from. GL enums are imported, never written as hex literals.

## API

- Code runs on the oldest Python in `pyproject.toml`'s `requires-python`.
- Public signatures are fully typed. Records are dataclasses, not dicts.
- A public name exists only when a user needs it. Everything else starts with an underscore.
- Names say what the thing is, and one concept has one name in the code, the errors and the docs.
- Arguments that aren't obvious at the call are keyword-only.

## Errors and logging

- What a user can cause raises a `TlangError` subclass, with a `SourceLocation` when it comes from a `.tlang` file.
  Never a bare `assert` or a driver's own error.
- A message names what is wrong (the kernel, the block, the line) and what to do about it. `errors.md` in the skill
  lists them.
- Catch only what you can handle. A module logs to `logging.getLogger(__name__)` and never prints.

## Performance

- `Kernel.bind`, `dispatch` and `Graph.launch` run a hundred times a frame. They query nothing from GL. What
  can be done once, when a kernel or a graph is built, is done there.
- Time a change in a real frame, interleaved A B B A. A profiler misleads here: the first GL call that waits for the
  driver's thread is charged for all the work before it.

## Tests

- `python -m pytest -m "not gl"` needs no GPU. `python -m pytest` runs everything. Run both from the checkout under
  test, with its `src` first on `PYTHONPATH` if tlang is installed from elsewhere.
- **Every fix comes with a test that fails without it, and every feature with tests of its own.**
- Test without GL what can be: parsing, assembly and generated text. Mark the rest `gl`. Importing a test module
  touches no GL.
- Check what a shader computed, not only that it compiled. One that binds the wrong buffer compiles too.
- What reorders or skips work is also tested against doing it the plain way, over random inputs from fixed seeds.
- A test's name says what must hold (`test_launch_refuses_what_was_released`). It needs no docstring then.

## Shaders

For `examples/shaders` and the shaders the docs show, which users copy.

- A file reads top to bottom as `[include]`s, `[extern]` constants, constants, structs, `[uniforms]` structs, buffers,
  helpers, then the entry points.
- Declare resources as structs. Raw `[glsl(...)]` is only for what they can't express.
- A function's description is the first lines inside its body: lowercase, saying what the name and signature can't.
- Comments follow the rules above.

## With every public change

- An entry under `[Unreleased]` in `CHANGELOG.md`, written for users.
- `docs/usage.md`, and the skill in `plugins/tlang/skills/tlang`, which is what agents know of tlang.
- After changing an `AttrSpec`, run `python scripts/gen_attribute_docs.py`. Never edit what it generates.
- At a release, the date as the version, year first (`26.12.28`), in `pyproject.toml`, `plugin.json` and
  `marketplace.json`. The `[Unreleased]` section gets its name, and the commit a tag.
