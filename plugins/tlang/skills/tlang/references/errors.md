# Errors

Every exception derives from `TlangError` and (usually) carries a source location
that renders as `module:line`. Every message below was triggered for real against a
live GL context (`moderngl.create_context(require=460, standalone=True)`, RTX 3090)
and is pasted verbatim, not paraphrased.

```python
from tlang.errors import (
    TlangError, TlangSyntaxError, TlangAttributeError, TlangDependencyError,
    TlangBindingError, TlangCompileError, TlangLinkError, TlangBuildError,
)
```

| Exception | Raised when |
|---|---|
| `TlangSyntaxError` | malformed attribute, unbalanced brackets, unterminated body, malformed `[varyings]`/`[buffer]` struct |
| `TlangAttributeError` | unknown/misapplied attribute, bad arguments, invalid `[program(...)]`, an interface that isn't there or doesn't match |
| `TlangDependencyError` | missing module, circular `[include]`, duplicate module name, missing shader dir, missing template constant, `{{ }}` template syntax error |
| `TlangBindingError` | binding conflict/exhaustion, unknown block name at runtime, stage over its block limit |
| `TlangCompileError` | a stage failed to compile — carries `.stage`, `.entry_point`, `.source` |
| `TlangLinkError` | a `[program(...)]` failed to link |
| `TlangBuildError` | more than one module in the tree failed — `.failures` maps module -> its errors |
| `TlangError` (base) | `BufferPool`/`TempHandle` misuse (use-after-free, double-free, bad size), a non-positive `debug_log_capacity`, polling the printf ring with `use_mapping=True` when it has no real pinned mapping |

`e.source` (on `TlangCompileError`) always has the exact GLSL handed to the driver, with
tlang's `#line` directives intact, so a driver message's line number points back at your
`.tlang` file. `shaders['module'].sources` has it too, by entry point. For those that didn't fail, it
has it only if built with `ShaderManager(..., keep_sources=True)`.

## Attribute and syntax errors

**Unknown attribute — did-you-mean:**
```
demo:2: Unknown attribute 'vertx'. Did you mean 'vertex'?
```

**What tlang has another way to write:**
```
demo:2: Unknown attribute 'uniforms'. Write each uniform as GLSL, at module scope: 'uniform int count;', or 'layout(std140) uniform Frame { ... };' for a block.
demo:2: Unknown attribute 'numthreads'. Write [compute(8, 8, 1)].
```

**Two stages on one function:**
```
demo:2: 'cs_go' is already a compute stage
```

**Malformed interface struct** (an instance name after the closing brace — a flat
interface struct doesn't take one):
```
demo:1: struct 'Bad': expected ';' immediately after the closing '}' (a flat interface struct takes no instance name), found 'named_instance;'
```

**An unbalanced parenthesis inside an attribute's argument list** — including one inside
a `//` comment, since the comment is part of the argument text:
```
demo:3: Malformed attribute 'glsl(
    uniform float dt;
    // the substep length, used for the clamp (see Sec4.3 Eq. 10
)' in [glsl(
    uniform float dt;
    // the substep length, used for the clamp (see Sec4.3 Eq. 10
)]. Expected 'name' or 'name(args)'.
```
Comments inside an attribute's parentheses are otherwise fine, including ones containing
commas and *balanced* parentheses. Attribute parsing is also time-bounded, so no input
can hang the preprocessor; exceeding the bound raises `TlangSyntaxError` naming the
attribute rather than spinning.

**An attribute with no closing bracket, or with no function after it** (a prototype isn't one):
```
demo:1: '[compute' has no closing ']'
demo:1: [vertex]: no function follows it
```

**An argument an attribute doesn't take:**
```
demo:1: [tess_control]: unexpected argument 'b' (expected: vertices)
```

## Texel errors

**An image's texel changed in place**, or only one of its channels written:
```
demo:8: '_out' is an image, whose texels can't be changed in place, as another thread may write one between the read and the write. Read it and write it with '=', or use imageAtomicAdd or its like
demo:8: '_out' is an image, which takes a whole texel at a time: '_out[...] = v'
```

**A sampler that can't be written:**
```
demo:8: 'tex' is a sampler2D parameter, which can't be written: write the uniform by its name, or take an image
demo:8: '_maps' is a sampler2D array, which can't be written
```

## `[varyings]`, `[in(...)]` and `[out(...)]` errors

**Typo in `[in(...)]` — reported twice: once at the attribute, once at the
program's cross-stage check, both with did-you-mean:**
```
demo:12: [in(VertexOu)]: no interface named 'VertexOu' is declared or included. Did you mean 'VertexOut'?
demo: program 'default': vertex stage 'vs_main' writes interface 'VertexOut' (declared demo:3) but fragment stage 'fs_main' reads 'VertexOu' (used at demo:12). Did you mean 'VertexOut'?
```

**Two modules declare the same interface name with different members:**
```
a: 'VertexOut' is declared differently in two modules: b:3 has 'vec4 color' but a:4 has 'vec3 color'
```

**A second `[in(...)]` or `[out(...)]` on one function:**
```
demo:9: [out(B)]: function 'vs_main' already declares an 'out' interface ('A' at demo:8); a stage may reference one interface per direction
```

**On a compute stage**:
```
demo:6: [in(A)]: function 'cs_bad' is a compute stage; compute has no stage interface direction to attach 'A' to
```

**`[in(...)]` naming a `[buffer]` struct instead of `[varyings]`:**
```
demo:6: [in(Frame)]: 'Frame' is a buffer interface (declared demo:3), not varyings; only a [varyings] declaration can be referenced with [in(...)]
```

**Missing `[varyings(locations=false)]` on a member with no measurable location
span** (raised once per stage that uses the interface, so it can appear twice for
one declaration):
```
demo:3: interface 'Batch' member 'vec4 items[{{ N }}]' has no measurable location span; add [varyings(locations=false)] or give the array a literal size
```

## `[buffer]` single-declarator shorthand errors

**Two declarators in one shorthand statement** (a block has exactly one name, so this is
ambiguous — works the same whether the declarator is on its own line or shares
`[buffer]`'s own line):
```
demo:1: [buffer]: shorthand declares 2 members (vec2 a[], vec2 b[]) -- a buffer block has exactly one name, so multiple declarators here are ambiguous; give each its own block, or use the struct form: '[buffer(...)]
struct Name { ... };'
```

**Duplicate block name where one side was derived by the shorthand** — names both the
derived block name and the member it came from, since the block name never appears
literally in the shorthand's own source line:
```
demo:5: interface 'PtcPositions' is declared twice in this module (first at demo:3 (derived from [buffer] member 'ptcPositions'), again at demo:5)
```

**Invalid `name=` override:**
```
demo:1: [buffer(name=...)]: '123bad' is not a valid GLSL block name -- give a valid identifier
```

## `[extern]` errors

A missing constant (naming it, its declared type, the module, and what to add to
`constants=`) — several missing in one module are collected and reported together, not one
build attempt per constant:
```
demo:1: [extern] int BLOCK_SIZE is required but 'BLOCK_SIZE' was not supplied -- add constants={'BLOCK_SIZE': <int>, ...} to ShaderManager(...), or give it a default: '[extern] int BLOCK_SIZE = ...;'
demo:2: [extern] float PTC_RADIUS is required but 'PTC_RADIUS' was not supplied -- add constants={'PTC_RADIUS': <float>, ...} to ShaderManager(...), or give it a default: '[extern] float PTC_RADIUS = ...;'
```

**Wrong type supplied** (names the constant, its declared type, and what was actually given):
```
demo:1: [extern] int BLOCK_SIZE expects an int, got str ('big')
```

**Duplicate name** — against another `[extern]` or a hand-written `const`, same rule either way:
```
demo:2: [extern] int BLOCK_SIZE: 'BLOCK_SIZE' is already declared as a const in this module (at demo:1)
```

**Unsupported type** (only `int`/`uint`/`float`/`bool` are declarable):
```
demo:1: [extern]: 'DIR' has type 'vec2', but [extern] only supports bool, float, int, uint
```

**An array** (`[extern]` declares exactly one scalar constant):
```
demo:1: [extern]: 'SIZES' can't be an array -- [extern] declares a single scalar constant
```

**Inside a function body** — module scope only, same message every global-scope-only
attribute gets when misplaced:
```
demo:2: 'extern' is a global/file-level attribute; it cannot be used here
```

**A malformed `= default`:**
```
demo:1: [extern] bool FLAG: 'maybe' is not a valid bool default (use true/false)
```

## `[extern(precompile=[...])]` errors

**Unknown argument** — the only argument `[extern]` takes is `precompile` (positional or
keyword; a bare unrecognised word or an unrecognised `key=...` are the same error):
```
demo:1: [extern]: unknown argument 'bogus' (expected: precompile)
demo:1: [extern]: unknown argument 'oops' (expected: precompile)
```

**`precompile=[...]` combined with `= default`** — `precompile=[...]` already supplies every
value this constant will ever take, so a `constants=`-fallback default has nothing left to fall
back to:
```
demo:1: [extern(precompile=...)] int mode: a precompiled constant can't also declare a '= default' -- 'precompile=[...]' is already what supplies every value it will ever take; a '= default' has nothing left to fall back to
```

**A malformed value in the list** (reuses the same per-type parser as a declared `= default`,
so the message matches):
```
demo:1: [extern(precompile=...)] int X: 'x' is not a valid int default
```

**An empty list:**
```
demo:1: [extern(precompile=...)] int X: 'precompile=[...]' is empty -- list at least one value, or omit it
```

**A value of the wrong type for the declared type:**
```
demo:1: [extern(precompile=...)] bool flag: '2' is not a valid bool default (use true/false)
```

**A value that wasn't precompiled**, or not one for each constant:
```
KeyError: 'demo[3]' was not precompiled (mode in [1, 2, 4])
KeyError: 'demo' takes 2 variant value(s), for mode, flag in that order
```

**A kernel of such a module without a value:**
```
AttributeError: 'demo' is precompiled for each value of its constants (mode in [1, 2, 4]): pick one, as in demo[1].cs_solve
```

## Duplicate top-level declaration errors

`ShaderManager` scans every module's merged `[include]` closure for same-named
top-level `const`s and raw `buffer`/`uniform` blocks before that text is
rendered or handed to a driver -- otherwise the collision surfaces only as the driver's
own redefinition error, at a generated-GLSL line number, naming neither module. All
duplicates in the tree are collected and reported together.

**Two included modules declare the same `const`:**
```
const 'EPSILON' is declared twice across the include closure (first at a:1, again at b:1)
```

**Two included modules declare a raw `buffer`/`uniform` block with the same name**
(not the `[buffer]` attribute form -- that's caught separately, and
earlier, by `InterfaceTable.add` above):
```
buffer block 'Config' is declared twice across the include closure (first at a:1, again at b:1)
```

## `[program(...)]` errors

**Compute entry point named as a raster stage:**
```
demo:2: Program 'default': vertex='cs_x' is in the vertex slot, but 'cs_x' is [compute], not [vertex]
```

**`tess_control` without `tess_eval`** (`tess_eval` alone is fine):
```
demo:2: Program 'default' has a tess_control stage but no tess_eval stage, which it needs
```

**A raster stage function no `[program(...)]` references** — a warning, not a raised
error, even under `strict=True`; the function is compiled then discarded:
```
demo:7: function 'vs_main' has stage 'vertex' but is not referenced by any [program(...)] -- likely a typo or a stale entry point
```

## Binding errors

**`bind()` or a dispatch given a name that no shader has**, so probably misspelt:
```
blur: 'blur' was given '_scnee', which no shader mentions. Did you mean '_scene'?
```

**A kernel that runs without something it uses**: a buffer, a texture, an image, or a uniform that was
never set and has no default in the GLSL (`uniform float gain = 1.0;`). It names all of them:
```
cs_go: Kernel 'cs_go' dispatched with nothing bound for: B, gain (bind them first, or pass allow_unbound={...})
```
Fix by binding it, with `kernel.bind(B=buffer, gain=2.0)`.
`dispatch(..., allow_unbound={'Name'})` opts out deliberately.

**A `TempHandle` recorded on a kernel was freed back to the `BufferPool`** before the
dispatch that would have used it. The pool recycles the underlying buffer, so this would
otherwise dispatch against memory someone else now owns:
```
cs_go: Kernel 'cs_go': buffer bound to 'A' has been freed (recycled temp buffer) -- re-bind before dispatching
```

**`bind(...)` given a value that doesn't fit what the artifact declares the name as** —
raised before anything is bound. Usually one bind dict serving artifacts that use a name
differently (see the build-time warning below); rename one declaration:
```
cs_blur: Kernel 'cs_blur': bind() got moderngl.Buffer for 'gain', which this artifact declares as a uniform (float). A bind dict shared between artifacts needs one meaning per name -- rename one of the declarations.
```
**Build-time warning: one name, different meanings across artifacts** (a warning, since
artifacts that never share a bind dict may reuse a name; also in `shaders.name_conflicts`):
```
WARNING tlang.compiler.shader_manager: Resource name 'gain' means different things across artifacts: blur:cs_blur as uniform (float); fade:cs_fade as uniform (vec2). One bind(**resources) dict cannot serve these artifacts together -- rename one if they share one.
```

**A stage over its per-kind block limit** (`GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS`
etc., read from the driver, not hardcoded — this GPU reports 16) — names the
artifact, the count, and every block name:
```
cs_overflow: Artifact 'cs_overflow': compute stage references 17 SSBO blocks ['Blk0', 'Blk1', 'Blk10', 'Blk11', 'Blk12', 'Blk13', 'Blk14', 'Blk15', 'Blk16', 'Blk2', 'Blk3', 'Blk4', 'Blk5', 'Blk6', 'Blk7', 'Blk8', 'Blk9'] but the driver allows only 16 (GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS)
```

**A block that tlang can't bind** — one that a macro declares, or an array of blocks:
```
cs: Artifact 'cs': tlang didn't find block 'Bx', so it has no binding. A macro can't declare a block: write it out.
cs: Artifact 'cs': block 'A' is at binding 1, where tlang put it at 0. If it is an array of blocks, declare each as a block of its own.
```

## Atomic counter binding errors

Atomic counters (`uniform atomic_uint x;`) are a 2-D pool -- `(binding, offset)`, not a single
index -- because GL is designed to pack several counters into one binding at successive 4-byte
offsets (`layout(binding=0, offset=0)` / `layout(binding=0, offset=4)` is the idiomatic, intended
form, not a conflict). Unlike SSBO/UBO blocks or sampler/image uniforms, an atomic counter is
completely invisible to moderngl's own reflection, so an unpinned declaration is patched into the
generated GLSL as `layout(binding = N, offset = M)` -- there is no post-link `.value` to assign
the way there is for a sampler.

**Two counters explicitly pinned to the same `(binding, offset)`** (sharing one binding at
*different* offsets, the idiomatic form above, is never an error):
```
cs_conflict: Artifact 'cs_conflict': atomic counters 'a' and 'b' are both explicitly bound to binding=1, offset=0
```

**An explicit `binding=` pin past the driver's binding-index ceiling** (`GL_MAX_ATOMIC_COUNTER_
BUFFER_BINDINGS` is 8 on this GPU/driver; moderngl's `ctx.info` doesn't carry it, so tlang
asks GL directly):
```
cs_ceil: Artifact 'cs_ceil': binding 10 on atomic counter 'a' exceeds the driver's binding-index ceiling (8, from GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS)
```

**The binding pool is exhausted** while packing an unpinned counter (every binding up to the
ceiling is already claimed, by a pin or by an earlier unpinned counter's own packed binding):
```
cs_exhaust: Artifact 'cs_exhaust': out of atomic counter bindings while assigning 'overflow' (binding-index ceiling 8, from GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS)
```

A limit the context genuinely doesn't report falls back to 8 and says so — once per
context and limit, as a warning (`GL_MAX_IMAGE_UNITS not reported by this driver/context --
falling back to 8.`), and as `(not reported, using fallback)` in any error that uses it.
Limits missing only from moderngl's `ctx.info` table (`GL_MAX_IMAGE_UNITS`,
`GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS`, several per-stage counts) are read from GL itself
and never warn.

**Two counters sharing one binding were bound to different buffers or
different range offsets** -- GL has exactly one bound range per binding, so every name sharing a
binding must agree on where that range starts:
```
cs_share: Kernel 'cs_share': atomic counters sharing binding 0 were bound to different buffers/offsets -- bind every counter that shares one binding to the same buffer and the same range offset
```

**A counter that nothing was bound to.** Binding it with raw GL counts too:
```
cs_go: Kernel 'cs_go' dispatched with atomic counter 'hits' unbound: nothing is bound at atomic-counter binding 0 (bind it with bind(hits=...), or pass allow_unbound={...})
```

## `printf(...)` errors

**Specifier count doesn't match argument count** -- checked at BUILD TIME, in both release and
debug builds (this is a real bug in the shader source, not a debug-only nicety):
```
demo:1: printf format 'a %d b %d c %d' has 3 specifier(s) but 2 argument(s) were passed
```

**First argument isn't a string literal** -- GLSL has no strings, so tlang needs the format text at
build time; a variable or expression there can't be lifted out the way a literal can:
```
demo:1: printf(...) requires a string literal as its first argument -- GLSL has no strings, so tlang needs the format text at build time, not at runtime
```

**Unsupported specifier** (only `%d`, `%u`, `%f`, `%x`, `%%` are recognised):
```
demo:1: printf format '%s' uses unsupported specifier '%s' -- supported: %d, %u, %f, %x, %%
```

**A non-positive `debug_log_capacity`** passed to `ShaderManager(debug=True, ...)`:
```
printf log capacity must be positive, got 0
```

**Polling the printf ring's pinned mapping when there isn't one** (`GL_ARB_buffer_storage`
unavailable -- the fallback buffer has no real `.mapping` to read without a GL call):
```
printf log has no real mapping (GL_ARB_buffer_storage fallback) -- poll with use_mapping=False
```

## Functions

**Two functions that one entry point calls, with one name and the same parameter types:**
```
b:2: 'scale(float)' is defined twice: at a:2 and at b:2
```
Rename one. A function's own file comes first, so a call reaches an include's only if its file has none.

**A function named like one of GLSL's own** is used in its place, with a warning:
```
demo:3: 'mix' is used instead of GLSL's own function of that name. Rename it, unless that is meant.
```

A function can't be called from outside one, as in `float x = f();` at the top of a file: functions come after all
else, so the driver doesn't know it there.

## Extension groups — what `[extend(...)]` actually enables

`[extend(name)]` takes either a raw `GL_*` extension or one of tlang's
group aliases. The groups expand to exactly this, and nothing else — so "I asked for the
`int64` group and int64 atomics still don't resolve" is a checkable statement rather than
a dead end:

| group | expands to |
|---|---|
| `int64` | `GL_ARB_gpu_shader_int64`, `GL_EXT_shader_atomic_int64`, `GL_KHR_shader_atomic_int64`, `GL_NV_shader_atomic_int64`, `GL_NV_gpu_shader5` |
| `vulkan_glsl` | `GL_KHR_vulkan_glsl` |

The subgroup extensions need no `[extend]`: tlang enables the ones that the functions and variables a kernel names
need, such as `GL_KHR_shader_subgroup_arithmetic` for `subgroupAdd`. Any other name is an error:
```
demo:1: [extend]: 'int46' is neither a GL_ extension nor one of vulkan_glsl, int64. Did you mean 'int64'?
```

**`GL_NV_gpu_shader5` is in the `int64` group deliberately, and is load-bearing.** On
NVIDIA the 64-bit atomic *builtin overloads* are gated behind it — NV's int64 **type**
extension — not behind the extension whose name says "atomic_int64". Without it,
`atomicCompSwap` on a `uint64_t` fails with a message that blames the hardware rather
than the extension list:

```
error C1115: unable to find compatible overloaded function "atomicCompSwap(uint64_t, u64vec2)"
```

Verified on RTX 3090 / NVIDIA 616.64 / GL 4.6: the group without `GL_NV_gpu_shader5`
fails that shader, and with it compiles. If you see C1115 on a 64-bit atomic, check the
emitted `#extension` lines before concluding the GPU can't do it.

## Dependency/template errors

**Circular `[include]`:**
```
a: Circular dependency detected at 'a'
```

**Missing `[include]` target:**
```
a:1: Missing dependency: 'lib.nosie'. Did you mean 'lib.noise'?
```

**An `[include]`d module failed to build** — the including module can't build either, and
says which include is to blame (fix that module; this error goes away with it). Under
`strict=True` it doesn't count as a separate failure: if `lib` is the only real failure,
`lib`'s own error is what's raised.
```
demo: [include(lib)] failed to build, so 'demo' cannot either (see 'lib' for the cause)
```

Every error in this section, and every attribute error raised while a module is parsed,
fails only its own module (and the modules that include it): `strict=False` logs it and
collects it in `shaders.failures` while the rest of the tree builds; `strict=True` builds the
rest and raises once at the end.

**Duplicate module name** (two files map to the same dotted name):
```
a.b: Duplicate module name 'a.b' (from '<path>\dup_module\a\b.tlang')
```

**Shader directory does not exist:**
```
<path>: Shader directory does not exist: '<path>'
```

**Shader directory has no `.tlang` files:**
```
<path>: No '.tlang' files found under '<path>'
```

**Missing template constant** — every `{{ NAME }}` needs a matching key in
`constants`:
```
demo:3: Undefined template constant in 'demo': 'MISSING' is undefined
```

**`{{ }}` collides with a GLSL brace initializer** (`mat2({{1.0, 0.0}, {0.0, 1.0}})`
parses as Jinja, not GLSL) — fix with a space (`{ {1.0, 0.0}, ... }`) or constructor
form:
```
demo:4: Template syntax error while rendering 'demo': unexpected '}'
```

## Compile / link errors

**A genuine GLSL compile error** — carries `.stage`, `.entry_point`, `.source` (the
exact GLSL handed to the driver, with `#line` directives):
```
demo:4: Failed to compile compute shader 'cs_bad': GLSL Compiler failed

compute_shader
==============
demo(4) : error C0000: syntax error, unexpected ';', expecting "::" at token ";"
```

**One in a program's stage** — the same, and it says which program:
```
demo:5: Failed to compile fragment shader 'fs' of program 'p': GLSL Compiler failed

fragment_shader
===============
demo(5) : error C1503: undefined variable "broken_ident"
```

**A `[program(...)]` link failure** (e.g. a raw `[glsl(...)]` on each stage
declaring the same varying name with mismatched types — the struct form
form catches this before it ever reaches the driver; raw declarations don't get that
check):
```
demo: Failed to link program 'default': GLSL Linker failed

Program
=======
Link info
---------
error: Type mismatch between variables of same name "vcolor"
```

Under `strict=False`, every one of the above becomes a logged warning instead of a
raised exception, and the build continues with that kernel/program simply absent —
and getting it raises `AttributeError: no 'cs_go', as module 'demo' failed to build`.

## A GL error left pending by code outside tlang

PyOpenGL raises on whatever `glGetError()` holds after each call, so an error left behind by
an earlier moderngl call (e.g. `ctx.screen.read(components=3)` setting
`GL_INVALID_OPERATION`) would otherwise surface from tlang's next raw call, as
`OpenGL.error.GLError(err=1282, ... baseOperation=glGetProgramiv)` out of
`kernel.dispatch_for(...)`. tlang clears it and logs a warning (once per error code;
repeats go to DEBUG), and its own call proceeds:
```
WARNING tlang.runtime.gl_raw: Cleared GL error(s) GL_INVALID_OPERATION left pending by an earlier GL call outside tlang, so they are not blamed on tlang's glGetIntegerv. They are not tlang's: check the GL calls made before this one (e.g. with ctx.error after each).
```
The warning points at a real bug in the calling code — check `ctx.error` after the GL calls
made before tlang's to find it.

## BufferPool errors

**Use of a `TempHandle` after it was freed:**
```
Use of buffer handle after free: 'read' accessed on a freed temp buffer
```

**Freeing the same handle twice:**
```
Buffer handle already freed (double free)
```
