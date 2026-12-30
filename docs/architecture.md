# tlang architecture

How the compiler works, for contributors. For using tlang see
[usage.md](usage.md).

## Source layout

```
src/tlang/
├── errors.py, draw_state.py, shader_source_line.py,     used by all of the others
│   shader_stages.py, shader_utils.py
├── frontend/   a file's attributes and functions
├── compiler/   the plan of a tree of files, and its GL programs
└── runtime/    what runs them
```

`compiler` imports `frontend`, and `runtime` imports neither (`tests/test_layers.py`). The public names
are in `tlang/__init__.py`.

## The pipeline

```
.tlang files
     │
     ├─ ShaderProcessor        per file: extract functions, resolve attributes
     │      ├─ FunctionManager     find function definitions, split out their bodies
     │      ├─ AttributeManager    parse [attrs], dispatch through the registry
     │      ├─ InterfaceRegistry   parse [varyings]/[buffer] structs,
     │      │                      desugar them to GLSL, record the declarations
     │      ├─ declare_enums       write each enum's values as constants
     │      ├─ declare_structs     take the structs' defaults out of them
     │      └─ (module text)       everything but the functions
     │
     ├─ DependencyManager      resolve [include] graph, render {{ constants }}
     │
     ├─ resolve_enums          per module: the enums it sees, as GLSL in its text and functions
     │
     ├─ resolve_constructors   per module: its struct calls with named or default arguments, as GLSL's
     │
     ├─ resolve_interfaces     per module: merge own + dependency interfaces,
     │                         resolve [in(...)] and [out(...)], emit per-stage GLSL, validate
     │
     ├─ extern_structs         per module: its [extern] structs, from its rendered text
     │
     ├─ rank_buffers           project-wide block popularity → preference ranks
     │
     ├─ Planner                per entry point: the modules' text, then the functions it
     │                         reaches (CallGraph) → DCE → allocate bindings,
     │                         for one ShaderPlan per module
     │
     ├─ compiled_ahead         the binaries of all programs: from the BinaryStore, or compiled at
     │                         once on the driver's threads
     │
     └─ Shader                 per kernel and program: link → verify → wrap
            ├─ Kernel          compute entry points
            └─ Pipeline        [program(...)] declarations
```

`TreePlanner` drives it as far as the plans, and `ShaderManager` links those. All of it happens
when a `ShaderManager` is made. The cache keeps the plans, so a hit only links.

moderngl compiles only from source, one program at a time. So tlang compiles them itself, and loads each binary into
an empty program that moderngl made (`program_binary.py`). It fills in what moderngl reads of a program by the same
queries. `BinaryStore` keeps the binaries by a hash of the driver and `ArtifactPlan.code`, which leaves comments and
line numbers out, so an edit compiles only what it changed. Whatever can't be loaded is compiled by moderngl, which
also reports the errors.

`StageStore` does the same for the passes. `_reduced` takes a stage's text to its GLSL and what that writes, and only
its arguments may decide what it gives, as they are the key. A stage that logs a warning isn't kept, so that the warning is given again.

The cache's key, `tree_key`, hashes all that a build reads: the files, the constants, the options and the driver's
limits. `_canonical` writes a constant as text that is the same in every process. An object whose classes are all
Python's, such as a dataclass or a pydantic model, is written as its `vars()`, as its pickle may not be the same: a
pydantic model's holds a set. Anything else that isn't a plain value counts as its pickle.

## The core data structure

The intermediate representation is `dict[int, ShaderSourceLine]` — a sparse map from
1-based source line number to `(vctx, data)`, where `vctx` is the "virtual context" (the
module the line came from) and `data` is the line's text.

Sparse, because `FunctionManager.extract_funcs` **pops** each function's lines out of the
map into `FunctionDef.line_body`. What remains in `src_map` is the file's module-level
code. This is why:

- a stage function's body is not part of the module text other files can include, and
- `source_text` can detect gaps (`index - prev_index != 1`) and emit a `#line`
  directive to resynchronise the driver's view.

`#line` accounting is the reason for the whole structure. Every generated stage carries
directives mapping back to the original `.tlang` file and line, so driver errors are
reported against your source rather than against generated output.

A directive names its module, as in `#line 3 "demo"`, which needs `GL_ARB_shading_language_include`. Where the driver
lacks it, `number_modules` writes a number in place of each name, last of all, and `ArtifactPlan.modules` turns those
in the driver's errors back into names.

As function bodies leave `src_map`, anything that applies to all of the text, such as constant
substitution, is done to `src_map`, every `func.line_body` and every `func.config`.

## Attributes: the registry

`attribute_registry.py` provides the machinery; `attribute_handlers.py` holds the data.

An attribute is one `AttrSpec` row:

```python
AttrSpec(
    name='geometry', stage=ShaderStage.GEOM, deferred=True,
    params=(Param('in', str, choices=(...), default='triangles'), ...),
    summary='Makes the next function a geometry stage.',
    example="[geometry(in='points', out='triangle_strip', max_verts=6)]",
)
```

A row with a `stage` gives its function that stage, and its arguments become the stage's layout.

Everything else derives from the table:

- **Dispatch** — `AttributeManager` finds the row, coerces the arguments against `params` and
  calls the row's handler.
- **Validation** — `Param.type` coercion means `[fragment(early_tests=false)]` yields a real
  `False`, not the truthy string `'false'`. `Param.choices` rejects invalid values with
  the legal set listed.
- **Diagnostics** — unknown names get a `difflib` did-you-mean.
- **Documentation** — `scripts/gen_attribute_docs.py` renders the table to Markdown, so
  the reference cannot drift from the implementation.

Some attributes resolve immediately; those of a function are deferred onto
`FunctionDef.attrs` and resolved by `ShaderProcessor` once the owning function's stage is
known.

`StageConfig` collects a function's layout qualifiers and raw declarations separately,
merging qualifiers by direction so conflicts (a `[glsl]` line
contradicting the stage's arguments) are detected rather than emitted twice. It is
flattened to the `list[str]` that `func.config` exposes.

## Dependencies and templating

`DependencyManager` owns the include graph and the Jinja environment.

`resolve_dependencies(name)` returns a module's full transitive dependency list in
topological order, memoised, raising `TlangDependencyError` on cycles and missing
modules. Nothing else walks the includes.

`render(text, module, line)` does all constant substitution, with Jinja. A missing constant is an
error with a line.

## Resource interfaces

`[varyings]` and `[buffer]` declare a resource once as a struct.
`interface_registry.py` parses the struct, computes location spans, and emits flat GLSL.

Each declaration does two things: it **desugars to ordinary GLSL** written back into the
same `src_map` slots it occupied, and it **records an `InterfaceDecl`** that drives
validation and reflection. After that it is as if the GLSL had been written by hand.

All of the GLSL of a declaration goes on its first line and the other lines it took become empty, so every line after it
keeps its number.

`[buffer]` desugars into module text. **`[varyings]` does not** — the same declaration
is `out` in one stage and `in` in the next, so there is no correct module-scope form.
Varyings reach a stage only through an `[in(...)]` or `[out(...)]` reference, which emits
into `func.config`.

Emission is **flat**, not GLSL interface blocks: blocks are illegal for vertex inputs and
fragment outputs.

Locations need no allocator. Both stages reference the same declaration, so member index
determines the location and the sides agree by construction. `location_span` maps a GLSL
builtin type to the number of slots it consumes: `mat4` is 4, `dvec3` is 2. A type it doesn't know
is an error, unless `[varyings(locations=false)]`.

Resolution is a second pass (`ShaderProcessor.resolve_interfaces`), driven by
`TreePlanner` after every module is registered — an interface may be declared in a
dependency, so the include graph must be known first — and before constant substitution,
so a `{{ N }}` in an emitted array suffix is rendered rather than passed to the driver.

## Enums

`compiler/enums.py`. `enum Profile { AIR, RADIAL = 4 };` is lowered in two passes, by text, as `[buffer]` is.

`declare_enums` runs in `ShaderProcessor`, after the attributes. It reads each declaration from the masked text (so a
comment or a string can't start one) and writes each value as `const int tlang_Profile_AIR = 0;` in the slot of the
value, and blanks the rest, so every line keeps its number. A value given as a number is worked out in Python. Any other
is left as GLSL for the driver, with the earlier values of its enum named as their constants.

`TreePlanner._resolve_enums` runs once the include graph is known, before the interfaces, whose members may be enums.
An `EnumScope` holds the enums that a module sees: its own and those of its includes. It checks that no two have one
name and that none has the name of a struct, a function, a macro or a const that the module sees, then rewrites the
module's text, its functions and its interfaces' member types: `Profile.AIR` becomes the constant and `Profile` alone
becomes the enum's type. Only those two forms are rewritten, outside comments and strings, so `shape.Profile` is left
alone. An include sees none of the enums of the modules that include it. The constants are module text, as any other
const: the dead-code passes keep them, and the build cache's key, which hashes the files, changes with them.

## Struct constructors

`compiler/struct_args.py`, in the same two passes as the enums, after them, so a default may be an enum's value.

`declare_structs` runs in `ShaderProcessor`. It reads each struct at module scope, records its members and their
defaults, and takes the defaults out of the text, so the struct is GLSL and lays out as without them.

`TreePlanner._resolve_constructors` gives each module a `StructScope` of the structs it sees: its own and those of its
includes. In its text and functions, `S(` is a call where `S` is such a struct and what comes before it starts an
expression. A call is written again only when an argument is `name = value` or a struct with defaults is given fewer
or more than its members: then it becomes GLSL's positional call, with the defaults in it. Others are left byte for
byte. The arguments are split with `split_top_level`, and each keeps its line breaks, so the lines after a call keep
their numbers.

## What Python reads

`compiler/extern_types.py`. An `[extern]` before an enum or a struct leaves its text as it is, and puts its name in
`FunctionList.extern_types`. An enum's record is the numbers of its values, which `declare_enums` works out. A struct's
is read once the text is rendered, from the module's text after its includes', so a member may be an include's struct
and an array may be sized by a `{{ N }}`. `std430.py` lays it out as an item of a buffer, written as `layout()` reads
one from the driver, so the two dtypes are equal.

`struct_packer.py` writes an item from the same layout: `struct_scalars` gives where each scalar starts, in order, and
they become a `struct.Struct` format, with `x` for the padding. Its `pack_into` is Python made once per struct, with a
keyword-only parameter per member. It unpacks each sequence into locals, which checks its length, and calls the
`Struct` with plain arguments. That makes it faster than a `Struct` called with `*` arguments. Only when the call
raises does `_explain` look for the member at fault.

The records are part of the `ShaderPlan`, which the cache keeps, so a hit reads them too. Each `Shader` has its own
module's, and `ShaderGroup` looks in each of its modules for a name.

## Bindings

Allocation happens **per compiled artifact**, after dead-code elimination:

1. `TreePlanner` scans all rendered modules once for block *popularity* and reduces it
   to a `preference_rank` map. This is advisory, not authoritative.
2. `Planner` assembles an entry point's source, and removes what it doesn't use.
3. `allocate` reserves explicit `layout(binding = N)` pins
   first, then gives each remaining live SSBO block a context-wide index from its
   preference rank, so one name sits on one index in every artifact. Ranks past the
   binding-index ceiling share the top indices counting down; a name whose index is
   already taken in the artifact takes the lowest free one. Uniform blocks take the lowest
   free index in preference-rank order.
4. After linking, `finish_link` reflects the program's storage blocks and asserts the
   map matches what tlang intended.

A compute kernel is one artifact. A `[program(...)]` is one artifact spanning its stages,
so a block shared between vertex and fragment gets one binding in both.

SSBO blocks and uniform blocks are separate GL namespaces, so each allocates
from its own pool through the same code path, and `finish_link` reflects both.
`Kernel.bindings` stays SSBO-only; `Kernel.uniform_blocks` is the uniform counterpart.

Two limits are checked: the binding index (`GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS`, often 96) and the
count of blocks of a stage (`GL_MAX_<STAGE>_SHADER_STORAGE_BLOCKS`, often 16).

GL accepts two blocks on one binding, and reads wrong data. So `finish_link` finds what the
analysis of the text missed.

## Dead-code elimination

The whole module goes into every stage, so `dead_code.py` removes what a stage doesn't use: first
functions, then blocks, samplers and images. A tree with many includes would otherwise pass the limit
of blocks per stage.

It reads text, not a syntax tree, and keeps whatever may be used: a block kept for nothing costs one
binding, while one removed by mistake is a confusing compile error.

`call_graph.py` finds the functions of other files that an entry point calls. A call of an `[abstract]` function finds
its declaration, and `_definitions` puts the definition in its place, which depends on the module that is built. The
declaration stays in the module's text as a prototype, so what calls it may come before the definition.

## Errors

`errors.py` defines a single hierarchy rooted at `TlangError`, each carrying an optional
`SourceLocation(module, line)` that renders as `demo:26`. `TlangCompileError` also carries
the stage, entry point, and the exact GLSL handed to the driver.

The design principle is that a preprocessor's job is to fail where the mistake is. Every
diagnostic should name the file, the line, and — where a set of valid options exists —
what would have been correct.

`strict=False` logs build failures instead. A kernel that failed raises an `AttributeError` when it is
first asked for.

## Runtime layer

- `artifact.py`: `Artifact`, a linked program and what is bound to it by name. `Kernel` adds
  dispatching, and `Pipeline` adds drawing.
- `binding_shadow.py`: GL has one binding table of each kind for every program, so binding one
  replaces another's. Each table has a `generation`, which moves whenever something binds to it. An
  artifact that finds it moved binds its resources again before it runs.
- `graph.py`: `Graph`, a frame's passes laid out once. `graph_passes.py` has the passes and what they
  read and write, and `graph_ops.py` the GL calls it replays. `graph_transfers.py` has its clears, copies
  and uploads, and `graph_times.py` the timestamps that it reads some frames later.
- `texture.py`, `buffer.py` and `draw_targets.py`: `Texture`, `Buffer`, and what pipelines draw to.
- `prepared_draw.py`: a pipeline's draw whose GL calls are found once.
- `pinned_buffer.py`: `PinnedBuffer`, memory that the CPU and GPU share. Uploads and late reads use it.
- `late_copies.py`: the copies that a late read takes, a queue for each part read.

`bind()` sets uniforms, and keeps the rest for the next dispatch or draw to bind.

## Design constraints worth preserving

- **The compiler needs GL only for the binding limits and to link.** All before that is text.
- **No GLSL parser.** tlang needs to locate attributes, function headers and buffer
  blocks. It does not need to understand types, expressions or scope. Every design here
  stays inside that boundary, and that boundary is what keeps the codebase small.
- **The `.tlang` surface syntax is the product.** Internal restructuring should not
  require users to edit shaders.
