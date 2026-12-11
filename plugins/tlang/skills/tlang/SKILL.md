---
name: tlang
description: Write, debug, and build .tlang shader files — a GLSL preprocessor for Python/ModernGL that keeps every pipeline stage in one file using [vertex], [fragment] and [compute(...)] attributes, struct-declared varyings/uniforms/buffers matched across stages by name, cross-file [include], and {{ CONSTANT }} templating. Use this whenever you encounter a .tlang file, the tlang package, ShaderManager/Shader/Kernel/Pipeline/BufferPool, or are asked to write, fix, or compile GLSL compute/vertex/fragment/geometry/tessellation shaders in a project that has tlang as a dependency — including when the user just says "the shader" or "the compute kernel" and the repo contains .tlang files.
---

# tlang

tlang is a GLSL preprocessor, not a new language. A `.tlang` file is ordinary GLSL
plus attributes in `[...]`. One file holds every stage of a pipeline; tlang compiles
it into ModernGL `Program`/`ComputeShader` objects at runtime, in-process. **No CLI,
no file output** — everything happens through `ShaderManager`.

Each stage function (`[compute(...)]`, `[vertex]`, `[fragment]`, `[geometry(...)]`,
`[tess_control(...)]`, `[tess_eval(...)]`) becomes its own GLSL translation unit: tlang emits the
shared module code, then that function renamed to `main`. Other stages' functions are
excluded, so stages never collide.

## Build a project

```python
import moderngl as mgl
from tlang import ShaderManager

ctx = mgl.create_context(require=460, standalone=True)   # a GL context must exist first

shaders = ShaderManager('shaders', {'BLOCK_SIZE': 256})  # the folder (relative to THIS file, not the
                                                         # cwd), and the values of [extern]s

kernel = shaders.demo.cs_go        # the kernel cs_go in shaders/demo.tlang
pipeline = shaders.demo.default    # the pipeline of [program('default', ...)]

kernel.dispatch_for(width, height, Particles=buf, _scene=texture, time=t)   # binds by name, and runs
pipeline.rasterize(3, to=tlang.screen, _scene=texture)
```

A module's name is its path under the folder: `shaders/fx/blur.tlang` is `fx.blur` in `[include(fx.blur)]`,
and its kernels are `shaders.fx.blur.name`. If anything fails to build, `ShaderManager` raises with the
file and line.

## Complete example (vertex + fragment, structured interfaces)

Verified to build. This is the pattern to reach for by default — declare each
interface once as a struct, reference it by name from each stage:

```glsl
// Vertex attributes from the vertex buffer. No measurable location span issue
// here since every member is a plain vec3 — locations=false is NOT needed.
[varyings]
struct MeshVertex { vec3 position; vec3 normal; };

// Varyings passed vertex -> fragment. Declared once; both stages below
// reference it, so layout(location=N) matches by construction.
[varyings]
struct VertexOut { vec3 color; vec2 uv; };

// Plain GLSL. Set with pipeline.bind(time=...).
uniform float time;

[program('default', vertex='vs_main', fragment='fs_main')]   // required to link a raster stage

[vertex]
[in(MeshVertex)]     // vertex attributes in
[out(VertexOut)]    // varyings out
void vs_main() {
    color = normal * 0.5 + 0.5;
    uv = position.xy;
    gl_Position = vec4(position + vec3(0.0, 0.0, sin(time)), 1.0);
}

[fragment]
[in(VertexOut)]      // SAME declaration -> matches by construction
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

[compute(256)]
void cs_go() {
    uint gid = gl_GlobalInvocationID.x;
    data[gid] = data[gid] + 1u;
}
```

```python
shaders.demo.cs_go.dispatch_for(n, Data=buf)   # n threads. tlang works out the work groups
```

## Rules that prevent the frequent mistakes

- **No type system.** Whether two stages' interfaces "match" is a text comparison
  (member order, qualifiers, type name, array suffix) — never describe or reason about
  it as type checking.
- **Locations come from member order.** `mat4` consumes 4 locations, `vec3` consumes 1.
  Reordering or inserting a member shifts every location after it. Use
  `member_locations(decl)` (importable from `tlang`) instead of computing by hand.
- **`[in(Name)]` and `[out(Name)]`** only name a `[varyings]` declaration — never
  `[buffer]` — and a stage function takes one of each at most.
- **The declaration follows its attribute directly** — on the same line or the next,
  with nothing between: `[varyings] struct VertexOut { vec3 color; };` and the two-line
  form are equivalent.
- **Uniforms, samplers, images and shared memory are plain GLSL at module scope**: `uniform int _jump;`,
  `shared uint total;`. Group them by blank lines and comments. A stage gets the ones it uses.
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
  interfaces automatically** — `[in(...)]` emits `in vec3 color[];`, you
  index `color[i]`. Do not add your own `[]`.
- **`[glsl(...)]` still works and is not deprecated** — it's the escape hatch
  for interface blocks, mixed-direction resources, and anything the struct form can't
  express. Don't "migrate" existing `[glsl(...)]` usage unasked.
- **Raw GLSL declarations (`layout(std430) buffer X {...};`, plain `in`/`out`) still
  work exactly as before.** The struct form is an alternative, never required — mix
  freely, migrate one stage at a time or never.
- **Blocks are stripped per artifact, by reachability from `main()`.** An entry point
  gets only the functions it reaches, then blocks that none of them names are removed.
  So `kernel.bindings` is "what this kernel's code actually touches".
- **A texture has one name, and its texels are read and written by index.** For `uniform sampler2D _field;`,
  `_field[q]` is `texelFetch(_field, q, 0)`, and `_field[q] = v;` writes a texel, for a `v` of 1 to 4 channels. An
  array of samplers takes its own index first, `_maps[i][q]`, and can't be written. No `+=`, and no writing one
  channel (`_field[q].r = 1.0`).
- **Declare an image only where a sampler can't do it**: for atomics, another mip level, or the texels in
  another format. One that is only written needs no format, `uniform writeonly image2D _out;`.
- **Bind everything by name**, with `kernel.bind(**resources)` or in the dispatch. What is bound stays
  bound to that kernel. Names that only other shaders use are ignored, so pass one dict to many kernels. A
  name that no shader mentions is an error, and so is running a kernel without something it needs.
- **Size buffers with `shaders.layout('name')`**: `.size(n)` in bytes, `.offset('member')` and a numpy `.dtype`.
  Don't count bytes by hand.
- **A dispatch already has the right barrier** for buffers, images and atomic counters. Pass `barrier=` only
  for another (indirect dispatches need `COMMAND_BARRIER_BIT`), or `False` for none.
- **Prefer `kernel.dispatch_for(n)`** to `dispatch(groups)`. It counts threads, so nothing has to know the
  kernel's `[compute(...)]`.
- **Draw with `pipeline.rasterize(3, to=texture)`**, and set blending in `[program(..., blend='add')]`. With vertex
  attributes, `pipeline.render(vao)`, not `vao.render()`, which draws with whatever is bound.
- **Make textures with `tlang.Texture(size, 'rgba16f')`** and buffers with `tlang.Buffer(size)`.
- **For a frame of many passes, use a `Graph`**: no barriers to place, and little CPU time. See
  `references/runtime.md`.
- **A helper function needs no attribute.** Its file and every file that `[include]`s it can call it, and an
  entry point gets only those it reaches.
- **`[glsl(...)]` text is raw GLSL**, never parsed as attribute arguments, so
  `layout(rgba16f, binding=0) uniform writeonly image2D img;` is fine inside it, and the
  explicit binding is honoured.
- **Two `[include]`d modules declaring the same top-level symbol is a tlang error**
  naming both modules and lines, not a driver redefinition at a generated line number.
  Two functions clash only if one entry point calls both.
- **Prefer `[extern] int BLOCK_SIZE;` over `#define X {{ X }}`** for a host-supplied
  constant. The shader declares what it needs, so a missing one is a tlang error naming
  it and what to add to `constants=`, and a wrong type is caught before the driver sees
  it. Emits `const int BLOCK_SIZE = 256;`, which GLSL accepts everywhere a `#define`
  works — including `[compute(BLOCK_SIZE)]` and array sizes. A default
  (`[extern] int WARP = 32;`) makes it optional. `{{ }}` still works and is still the
  only option when substituting into arbitrary text rather than a value.
- **`[extern(precompile=[false, true])] bool stabilizing;` compiles one artifact per
  value**, picked with `shaders.solver[True].solve`. Specialising a
  uniform branch measured 1.57x on a real dispatch, because the compiler can fold the
  select and drop a buffer load. A module declaring an axis has NO generic build — every
  kernel of it needs a value, and a value outside the list raises. Cost is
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

[compute(64)]
void solve() {
    uint gid = gl_GlobalInvocationID.x;
    float depth = depths[gid];
    if (gid == 0u) printf("ptc %d depth %f
", gid, depth);   // guard it — see below
}
```
```python
shaders = ShaderManager('shaders', debug=True)
...
for line in shaders.stdout.drain(): print(line)
shaders.stdout.dropped            # lines lost: only ~125 a dispatch get through. always check this
```

- Supports `%d`, `%u`, `%f`, `%x`, `%%`. The format string never reaches GLSL — tlang
  lifts it out at build time, so a mismatch between specifier and argument count fails
  the **build**, not the decode.
- Output leads with the call site: `physics/dynamics.tlang:42  ptc 3 depth 0.5`.
- **`debug=False` (the default) is completely inert** — no buffer, no binding slot, no
  cost. Leave `printf` calls in permanently.
- **Guard your calls**: `if (gid == 0u)`, or a condition that should never be true.

## References

| Question | Read |
|---|---|
| Every attribute, its args, valid stages | `references/attributes.md` (generated — do not hand-edit) |
| Declaring varyings/uniforms/buffers as structs, locations, `[in]`, `[out]`, `[glsl]`, reflection | `references/resources.md` |
| `ShaderManager`, `Kernel`, `Pipeline`, `Graph`, `BufferPool`, `printf`: building, binding, running | `references/runtime.md` |
| An exact error message and what to do about it | `references/errors.md` |
| Full working shaders to copy: compute kernel, vert+frag with structured varyings, cross-module include, geometry stage | `references/patterns.md` |

Requires Python 3.13+ and `moderngl>=5.12`. A GL context must exist before any tlang call. There is no
CLI — verify a change by building it: `ShaderManager(...)`; a successful
construction with `strict=True` (the default) means the whole pipeline compiled and
linked. Prefer this over reading GLSL and reasoning about whether it should work.
