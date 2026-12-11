---
name: tlang
description: Write, debug, and build .tlang shader files — a GLSL preprocessor for Python/ModernGL that keeps every pipeline stage in one file using [shader(...)] attributes, struct-declared varyings/uniforms/buffers matched across stages by name, cross-file [include]/[export], and {{ CONSTANT }} templating. Use this whenever you encounter a .tlang file, the tlang package, ShaderManager/Shader/Kernel/Pipeline/BufferPool, or are asked to write, fix, or compile GLSL compute/vertex/fragment/geometry/tessellation shaders in a project that has tlang as a dependency — including when the user just says "the shader" or "the compute kernel" and the repo contains .tlang files.
---

# tlang

tlang is a GLSL preprocessor, not a new language. A `.tlang` file is ordinary GLSL
plus attributes in `[...]`. One file holds every stage of a pipeline; tlang compiles
it into ModernGL `Program`/`ComputeShader` objects at runtime, in-process. **No CLI,
no file output** — everything happens through `ShaderManager`.

Each `[shader(...)]` function becomes its own GLSL translation unit: tlang emits the
shared module code, then that function renamed to `main`. Other stages' functions are
excluded, so stages never collide.

## Build a project

```python
import moderngl as mgl
from tlang import ShaderManager

ctx = mgl.create_context(require=460, standalone=True)   # a GL context must exist first

sm = ShaderManager(
    ctx=ctx,                  # NOTE: param is `ctx`, not `context`
    version='460 core',
    dir='shaders',            # resolves against the CALLING FILE's dir, not cwd
    constants={'BLOCK_SIZE': 256},
    strict=True,              # default: build everything, then raise once naming
                              # every module that failed
)

shader   = sm.get_shader('demo')           # -> Shader | None (None if it didn't compile)
kernel   = shader.get_kernel('cs_go')      # -> Kernel        (KeyError if absent)
pipeline = shader.get_pipeline('default')  # -> Pipeline      (prefer over get_program)
```

**Bind by name, dispatch by element count.** Point the tree at a buffer source once, and
every kernel resolves what it declared:

```python
pool = BufferPool(ctx)
pool.persistent_buffer('Particles', size=n * 16)
sm.buffer_source = pool                    # or any Mapping[str, Buffer]

kernel.bind()                              # binds exactly what this kernel declares
kernel.dispatch_for(n)                     # work-group count derived from numthreads
```

`bind(**extra)` overrides or supplements the source for one call; a required block the
source can't answer raises, naming it.

Module names are the file's path relative to `dir`, dotted, no extension:
`shaders/fx/blur.tlang` -> `'fx.blur'`. That's what `[include(...)]` and `get_shader()` take.
`dir` may also be a list of folders. Names stay relative to each one's own folder, and a
name found in two folders raises.

## Complete example (vertex + fragment, structured interfaces)

Verified to build. This is the pattern to reach for by default — declare each
resource once as a struct, reference it by name from each stage:

```glsl
// Vertex attributes from the vertex buffer. No measurable location span issue
// here since every member is a plain vec3 — locations=false is NOT needed.
[varyings]
struct MeshVertex { vec3 position; vec3 normal; };

// Varyings passed vertex -> fragment. Declared once; both [uses(...)] below
// reference it, so layout(location=N) matches by construction.
[varyings]
struct VertexOut { vec3 color; vec2 uv; };

// Loose uniforms (default form). Set with pipeline.set_uniforms(time=...).
[uniforms]
struct Frame { float time; };

[program('default', vert='vs_main', frag='fs_main')]   // required to link a raster stage

[shader('vertex')]
[uses(MeshVertex, dir='in')]     // vertex attributes in
[uses(VertexOut,  dir='out')]    // varyings out
void vs_main() {
    color = normal * 0.5 + 0.5;
    uv = position.xy;
    gl_Position = vec4(position + vec3(0.0, 0.0, sin(time)), 1.0);
}

[shader('fragment')]
[uses(VertexOut, dir='in')]      // SAME declaration -> matches by construction
[glsl(                  // escape hatch for anything structs can't express
    out vec4 fragColor;
)]
void fs_main() {
    fragColor = vec4(color, uv.x);
}
```

A compute kernel needs no `[program(...)]` — it's dispatched directly:

```glsl
layout(std430) buffer Data { uint data[]; };   // binding auto-assigned

[shader('compute'), numthreads(256, 1, 1)]
void cs_go() {
    uint gid = gl_GlobalInvocationID.x;
    data[gid] = data[gid] + 1u;
}
```

```python
kernel = shader.get_kernel('cs_go')
kernel.bind(Data=buf, Unused=other)           # bind BY NAME; extras are ignored
kernel.dispatch_for(n)                        # covers n invocations -- derives group count
                                               # from the LINKED kernel's local_size, not a
                                               # Python-side redeclaration of [numthreads(...)]
```

## Rules that prevent the frequent mistakes

- **No type system.** Whether two stages' interfaces "match" is a text comparison
  (member order, qualifiers, type name, array suffix) — never describe or reason about
  it as type checking.
- **Locations come from member order.** `mat4` consumes 4 locations, `vec3` consumes 1.
  Reordering or inserting a member shifts every location after it. Use
  `member_locations(decl)` (importable from `tlang`) instead of computing by hand.
- **`[uses(name, dir=...)]`** only names a `[varyings]` declaration — never
  `[uniforms]`/`[buffer]` — and takes exactly one `dir='in'` and one `dir='out'` per
  stage function. A second `dir='out'` on the same function is a build error.
- **The declaration follows its attribute directly** — on the same line or the next,
  with nothing between: `[varyings] struct VertexOut { vec3 color; };` and the two-line
  form are equivalent.
- **`[buffer] vec2 ptcPositions[];` declares a one-member SSBO block**, and you bind by
  the name you wrote (`kernel.bind(ptcPositions=buf)`). GLSL forbids a block sharing its
  member's name, so tlang synthesises the block name and hides it — like a binding index.
  Multi-member blocks use the struct form, where you name the block yourself and that name
  is the handle. `[buffer(name='X')]` pins a handle when something outside tlang needs one.
- **`[varyings(locations=false)]`** is required, not optional, for a member with no
  measurable location span: an unsized array, or an array sized by `{{ CONSTANT }}`
  rather than an integer literal. Leaving it out is a build-time error naming the
  member.
- **Geometry/tess stages array their per-vertex `in` (and tess-control `out`)
  interfaces automatically** — `[uses(..., dir='in')]` emits `in vec3 color[];`, you
  index `color[i]`. Do not add your own `[]`.
- **`[glsl(...)]` still works and is not deprecated** — it's the escape hatch
  for interface blocks, mixed-direction resources, and anything the struct form can't
  express. Don't "migrate" existing `[glsl(...)]` usage unasked.
- **Raw GLSL declarations (`layout(std430) buffer X {...};`, plain `in`/`out`) still
  work exactly as before.** The struct form is an alternative, never required — mix
  freely, migrate one stage at a time or never.
- **Blocks are stripped per artifact, by reachability from `main()`.** Functions the
  entry point can't reach are removed first, then blocks nothing surviving references.
  So `kernel.bindings` is "what this kernel's code actually touches" — an `[export()]`ed
  helper's buffers don't leak into kernels that never call it.
- **Prefer `kernel.bind(**resources)` over the per-kind methods.** Pass the whole superset
  you own — buffers, textures, images, atomic counters and uniform values in one dict; the
  kernel (or pipeline) takes what its artifact uses and ignores the rest (another kernel's
  texture, a uniform the compiler optimized out), so no per-kernel name list has to be
  kept in sync with the GLSL. A *required* block missing from what you pass raises at
  `bind()`; a required texture/image never bound raises at dispatch. `bind_ssbo(s)`,
  `bind_texture(s)`, `bind_image(s)`, `set_uniform(s)` stay the explicit form and still
  raise on a name the artifact doesn't use (that's a typo). `bind()` type-checks every value
  it routes (a buffer for a block, a texture for a sampler, no GL object for a uniform) and
  raises on a mismatch; `sm.name_conflicts` (also a build warning) lists names that
  different artifacts use with different kinds or GLSL types.
- **Don't pass `barrier_bits` just for images.** A bare `dispatch()` already adds the
  image-access/texture-fetch/texture-update/framebuffer barrier bits when the kernel uses
  an image (and the atomic-counter bit when it uses a counter); see
  `kernel.default_barrier_bits`.
- **Binds are recorded on the kernel and applied at dispatch, not immediately.**
  `dispatch`/`dispatch_for`/`dispatch_indirect`/`dispatch_timed` re-assert that kernel's
  whole set first, so binding through one kernel and dispatching another can no longer
  cross-wire them. Dispatching with a required block never bound raises
  `TlangBindingError`; pass `allow_unbound={'Name'}` to opt out.
- **Prefer `kernel.dispatch_for(n)` over hand-rolled ceiling division.** It reads the
  linked kernel's actual work-group size off the driver (`kernel.local_size`) and derives
  the group count itself — `[numthreads(...)]`'s argument can be a GLSL macro name, not a
  Python integer, so a Python-side redeclaration of the block size can silently drift
  from the shader's. `dispatch(groups)` (raw group counts) is still there as the explicit
  form.
- **A module-scope helper needs `[export()]`** (module-wide) or `[link('name')]` on the
  entry point (that one kernel). This is deliberate — it's what keeps artifacts small.
  Calling a helper that has neither is now a tlang error naming the helper and the
  attribute it needs, not a raw GLSL "undefined variable". Several `[link]`s may be listed
  in any order (callees are emitted first), but `[link]` is not transitive: a linked
  helper's own callees need a `[link]` (or `[export()]`) too.
- **`[glsl(...)]` text is raw GLSL**, never parsed as attribute arguments, so
  `layout(rgba16f, binding=0) uniform writeonly image2D img;` is fine inside it, and the
  explicit binding is honoured.
- **Two `[include]`d modules declaring the same top-level symbol is a tlang error**
  naming both modules and lines, not a driver redefinition at a generated line number.
  Real GLSL overloads (same name, different parameter types) are fine and don't fire it.
- **Prefer `[extern] int BLOCK_SIZE;` over `#define X {{ X }}`** for a host-supplied
  constant. The shader declares what it needs, so a missing one is a tlang error naming
  it and what to add to `constants=`, and a wrong type is caught before the driver sees
  it. Emits `const int BLOCK_SIZE = 256;`, which GLSL accepts everywhere a `#define`
  works — including `[numthreads(BLOCK_SIZE, 1, 1)]` and array sizes. A default
  (`[extern] int WARP = 32;`) makes it optional. `{{ }}` still works and is still the
  only option when substituting into arbitrary text rather than a value.
- **`[extern(precompile=[false, true])] bool stabilizing;` compiles one artifact per
  value**, picked with `shader.get_kernel('solve', stabilizing=True)`. Specialising a
  uniform branch measured 1.57x on a real dispatch, because the compiler can fold the
  select and drop a buffer load. A module declaring an axis has NO generic build — every
  `get_kernel` in it must supply a value, and a value outside the list raises. Cost is
  artifacts: one 2-value axis doubles that module's builds, and multiple axes build the
  **cross product** of every kernel in the module, so keep specialised constants in small
  modules.
- **`{{ }}` collides with GLSL brace initializers** (`mat2({{1.0,0.0},{0.0,1.0}})`)
  — add a space or use constructor form.
- **A raster stage function with no `[program(...)]` reference is compiled and
  discarded with a warning** — usually a typo. Compute entry points never go in
  `[program(...)]`.

## Debugging: printf from inside a shader

```glsl
layout(std430) buffer Depths { float depths[]; };

[shader('compute'), numthreads(64, 1, 1)]
void solve() {
    uint gid = gl_GlobalInvocationID.x;
    float depth = depths[gid];
    if (gid == 0u) printf("ptc %d depth %f
", gid, depth);   // guard it — see below
}
```
```python
sm = ShaderManager(ctx=ctx, version='460 core', dir='shaders', debug=True)
sm.stdout.stream(sink=print)      # live, from a thread that makes no GL calls
...
sm.stdout.stop()
lines = sm.stdout.drain()         # or pull on demand instead of streaming
sm.stdout.dropped                 # records lost to a full ring — always check this
```

- Supports `%d`, `%u`, `%f`, `%x`, `%%`. The format string never reaches GLSL — tlang
  lifts it out at build time, so a mismatch between specifier and argument count fails
  the **build**, not the decode.
- Output leads with the call site: `physics/dynamics.tlang:42  ptc 3 depth 0.5`.
- **`debug=False` (the default) is completely inert** — no buffer, no binding slot, no
  cost. Leave `printf` calls in permanently.
- **Guard your calls.** One unguarded `printf` in a 1M-invocation dispatch is 1M records.
  The host decodes ~10k records per frame before it blows a frame budget, so treat this
  as closer to an assert than a log: `if (gid == 0u)`, or a condition that should never
  fire. Drops are counted, never silent.

## References

| Question | Read |
|---|---|
| Every attribute, its args, valid stages | `references/attributes.md` (generated — do not hand-edit) |
| Declaring varyings/uniforms/buffers as structs, locations, `[uses]`, `[glsl]`, reflection | `references/resources.md` |
| `ShaderManager`, `Shader`, `Kernel`, `Pipeline`, `Graph`, `BufferPool`, dispatch, binding by name | `references/runtime.md` |
| An exact error message and what to do about it | `references/errors.md` |
| Full working shaders to copy: compute kernel, vert+frag with structured varyings, cross-module include/export, geometry stage | `references/patterns.md` |

Requires `moderngl>=5.12` and `numpy`. A GL context must exist before any tlang call. There is no
CLI — verify a change by building it: `sm = ShaderManager(...)`; a successful
construction with `strict=True` (the default) means the whole pipeline compiled and
linked. Prefer this over reading GLSL and reasoning about whether it should work.
