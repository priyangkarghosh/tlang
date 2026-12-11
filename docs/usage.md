# Using tlang

A practical guide to building and running shaders with tlang. For the exhaustive
attribute list see [attribute-reference.md](attribute-reference.md); for how the
compiler works internally see [architecture.md](architecture.md).

## Contents

- [Setting up](#setting-up)
- [Writing a .tlang file](#writing-a-tlang-file)
- [Modules](#modules)
- [Programs and kernels](#programs-and-kernels)
- [Buffers and bindings](#buffers-and-bindings)
- [Texels](#texels)
- [Declaring resources as structs](#declaring-resources-as-structs)
- [Dispatching compute](#dispatching-compute)
- [Textures and buffers](#textures-and-buffers)
- [Rasterizing](#rasterizing)
- [Laying out a frame](#laying-out-a-frame)
- [Templating with constants](#templating-with-constants)
- [Transient buffers](#transient-buffers)
- [Errors and debugging](#errors-and-debugging)
- [Known limitations](#known-limitations)

## Setting up

tlang needs a live ModernGL context before anything else — it compiles and links
through the driver at build time.

```python
import moderngl as mgl
from tlang import ShaderManager

ctx = mgl.create_context(require=460, standalone=True)   # or your window's context

shaders = ShaderManager('shaders', {'BLOCK_SIZE': 256})  # the folder, and the [extern]s' values
```

**Path resolution.** A relative `dir` resolves against **the directory of the file that
constructed the `ShaderManager`**, not the process working directory. This lets a
library ship shaders next to its own source and keep working regardless of where the
application was launched from. Absolute paths are used as-is. A missing directory, or
one containing no `.tlang` files, raises `TlangDependencyError` rather than silently
building nothing.

**Several folders.** `dir` may be a list of folders, each resolved as above:
`dir=[engine_shaders, 'shaders']`. Their modules form one tree, so `[include(...)]` reaches
across folders. There is no overriding: a module name found in two folders raises
`TlangDependencyError` naming both files.

**Module names** are the file's path relative to its own folder in `dir`, dotted, without the extension:

| File | Module name |
|---|---|
| `shaders/demo.tlang` | `demo` |
| `shaders/fx/blur.tlang` | `fx.blur` |

That dotted name is what `[include(...)]` takes. Two files that map to
the same module name (`a/b.tlang` and `a.b.tlang`, or the same path in two folders) are rejected.

**`strict`.** With `strict=True` (the default) any compile, link, attribute or pipeline
error raises. `strict=False` downgrades them to log messages and continues with a
partial build — useful when iterating, risky in production, since a missing kernel then
raises only when it is first used.

## Writing a .tlang file

A `.tlang` file is GLSL. Attributes in square brackets add structure on top:

```glsl
[compute(256)]
void cs_accumulate() {
    uint gid = gl_GlobalInvocationID.x;
    totals[gid] += 1u;
}
```

Attributes are **positional**: a global-scope attribute attaches to the *next* function
in the file. Blank lines and comments between them are fine; another function in between
is not.

Several attributes can share one bracket, with commas between, or sit on their own lines.

Each entry point becomes its own GLSL translation unit: tlang emits the shared module
code, then that one function renamed to `main`. Functions belonging to other stages are
excluded, so stages don't collide.

## Modules

`[include(module)]` takes in another file: its functions, buffers, constants and `#define`s.

```glsl
// shaders/math.tlang
uint add(uint x, uint y) { return x + y; }
```

```glsl
// shaders/demo.tlang
[include(math)]

[compute(64)]
void cs_go() { data[0] = add(1u, 2u); }
```

Includes are **transitive**. If `a` includes `b` and `b` includes `c`, then `a` has what is in `c`,
its `[extend(...)]` extensions among it. Circular includes raise `TlangDependencyError`.

Each entry point gets only the functions it calls, and those that these call, in whatever order
they are written. A call takes the function of its own file before an include's. Two functions of
different files that one entry point calls can't have the same name and parameter types. A function named like
one of GLSL's own, such as `mix`, replaces it and gives a warning.

## Programs and kernels

Two different things come out of a build:

**Kernels** are compute entry points. They need no declaration beyond
`[compute]` — they are dispatched directly.

**Programs** are raster pipelines and must be declared:

```glsl
[program('default', vertex='vs_main', fragment='fs_main')]
```

The stages are named as their attributes are: `vertex`, `fragment`, `geometry`, `tess_control` and
`tess_eval`. Programs are checked at build time: an unknown stage, a missing entry point, a compute
function named as a raster stage, or `tess_control` without `tess_eval` are all reported with
the specific problem rather than an opaque driver error. All problems across all
programs in a file are reported together.

A raster stage function that no `[program(...)]` references is compiled and discarded,
with a warning — usually a typo or a stale entry point.

```python
kernel = shaders.demo.cs_go        # the kernel cs_go in shaders/demo.tlang
pipeline = shaders.demo.default    # the pipeline of [program('default', ...)]
```

A kernel is dispatched and a pipeline is drawn with `pipeline.rasterize(3, to=texture)`. Both bind by name.

## Buffers and bindings

Declare an SSBO normally; tlang assigns the binding point:

```glsl
layout(std430) buffer Particles { vec4 pos[]; };             // auto-assigned
layout(binding = 3, std430) buffer Fixed { uint counts[]; };  // pinned by you
```

Bindings are allocated **per compiled artifact** — each compute kernel, and each
`[program(...)]` as a unit across its stages — from only the blocks that artifact
actually references. Explicit pins are reserved first and never moved.

Bind by name, buffers and everything else:

```python
kernel.bind(Particles=buf, Fixed=(buf2, 0, 1024), _scene=texture, time=t)   # (buffer, offset, size)
kernel.bound                                                                # what is bound, by name
```

Names that only other shaders use are ignored, so one dict can serve many kernels. One that no shader
mentions is an error. So is running a kernel without something it needs.

Binding numbers can change between builds, so don't use them.

**Unused blocks are removed.** tlang strips buffer blocks an entry point does not
reference. This is not an optimisation but a necessity: the per-stage block limit is far
lower than the binding-index limit. On a typical card
`GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS` is 96 while
`GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS` is **16**, and exceeding the latter is a hard link
failure. Include-heavy projects depend on this stripping to fit.

Exceeding the per-stage limit raises a `TlangBindingError` naming the artifact and its blocks.

### Sizing and filling buffers

```glsl
struct Particle { vec3 position; float mass; };
[buffer] Particle particles[];
```

```python
layout = shaders.layout('particles')
buf = tlang.Buffer(layout.size(n))         # the bytes that n items take

data = np.zeros(n, layout.dtype)             # a numpy dtype, with the fields of Particle
data['position'] = positions
buf.write(data)
```

tlang gets the layout from the driver, so don't count bytes, or write a dtype, by hand.

- `layout.size()` takes no count if the buffer doesn't end in an array without a size.
- `layout.offset('member')` is where a member starts, such as an indirect dispatch's counts.
- `layout.dtype` is that of one item if the buffer ends in such an array, else of the whole buffer.
  A buffer of a header and items is read as `np.frombuffer(buf.read(), layout.dtype, offset=layout.size(0))`.
- A `vec3` in an array has 4 components, as in memory.

## Texels

A sampler or an image is read and written like an array:

```glsl
uniform sampler2D _scene, _screen, _maps[4];
uniform usampler2D _mask;

[compute(8, 8)]
void shade() {
    ivec2 q = ivec2(gl_GlobalInvocationID.xy);
    vec3 color = _scene[q].rgb;     // texelFetch(_scene, q, 0).rgb
    float depth = _maps[i][q].r;    // an array of samplers: its own index first
    _screen[q] = color * depth;     // imageStore(..., q, vec4(color * depth, 0.0))
    _mask[q] = 1u;
}
```

A texel may be given a scalar, which fills every channel, or a vector of any size, whose other channels become 0.
A function's sampler parameters can be read like this, and its image parameters written too. For another mip
level, write `texelFetch`.

A texture has one name, as a sampler, whether it is read or written: tlang makes the image that GLSL writes it
through. Declare an image yourself for atomics, another mip level, or the texels in another format.

Only `=` writes a texel. `_screen[q] += x` is an error: another thread could write the texel between the
read and the write, which is what `imageAtomicAdd` is for.

## Declaring resources as structs

Varyings and SSBOs can be declared once, as a struct, and referenced by name
instead of hand-written and duplicated across stages:

```glsl
[varyings]
struct VertexOut { vec3 color; vec2 uv; };

[vertex]
[out(VertexOut)]
void vs_main() {
    color = vec3(1.0, 0.0, 0.0);
    uv = vec2(0.0, 0.0);
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}

[fragment]
[in(VertexOut)]
[glsl(out vec4 fragColor;)]
void fs_main() {
    fragColor = vec4(color, 1.0);
}

[program('default', vertex='vs_main', fragment='fs_main')]
```

Both stages reference the same declaration, so `layout(location = N)` is assigned once
and matches on both sides by construction — a name mismatch is a build-time error
instead of a driver link failure (see below).

This is an alternative syntax, not a replacement. Raw GLSL declarations keep working
exactly as before, and the two can be mixed freely — migrate one stage at a time, or
never.

**The declaration attributes:**

| Attribute | Declares | Emits |
|---|---|---|
| `[varyings]` | a stage-to-stage interface | nothing at module scope — only through `[in(...)]` or `[out(...)]`, per stage (see below) |
| `[buffer(std430)]` (or `std140`) | an SSBO block | `layout(std430) buffer Name { ... };` |

Uniforms are plain GLSL, at module scope: `uniform int count;`, or
`layout(std140) uniform Name { ... };` for a block. So is a compute kernel's shared memory,
`shared uint total;`. A stage gets only what it uses of them.

`[buffer(...)]` desugars to ordinary module-scope GLSL as soon as the attribute is
attached — everything downstream (binding assignment, dead-block stripping, `#line`
accounting) sees exactly the text it would have seen had you written the raw form. An
unreferenced one is simply stripped, the same as an unreferenced raw `buffer`/`uniform`
block.

`[varyings]` is different: it has no single correct module-scope form (the same
declaration is `out` in the vertex stage and `in` in the fragment stage), so it emits
nothing until a stage brings it in with `[in(...)]` or `[out(...)]`.

**`[in(Name)]` and `[out(Name)]`** tie one stage function to one declared `[varyings]`
interface, in one direction:

```glsl
[vertex]
[in(MeshVertex)]     // vertex attributes
[out(VertexOut)]    // varyings out
void vs_main() { ... }
```

A stage may reference at most one interface per direction — a second `[out(...)]`
on the same function is a build error naming both interfaces and both lines. `[in(...)]` or `[out(...)]`
only accepts a `[varyings]` declaration; naming a `[buffer]` struct is
rejected, naming the kind it actually is. Compute stages have no stage in/out to attach
to, so `[in(...)]` or `[out(...)]` on a `[compute]` function is also an error.

**Locations come from member order, not an allocator.** The first member gets location
0; each subsequent member's location is the previous one plus how many location slots
the previous member's type consumes. A `vec3` or `mat2` each take a different number of
slots, so inserting or reordering a member shifts every location after it:

```glsl
[varyings]
struct Shifted { mat4 xform; vec3 color; };   // mat4 -> 4 locations
```

```
>>> member_locations(shaders['demo'].interfaces['Shifted'])
{'xform': 0, 'color': 4}
```

`shaders['demo'].interfaces['Shifted']` returns the `InterfaceDecl`; `member_locations(decl)`
(also importable from `tlang`) reports the assignment tlang actually used, rather than
requiring you to work it out by hand. It returns `{}` when the interface can't be
located (see next).

**`[varyings(locations=false)]`** opts a declaration out of `layout(location = N)`
entirely, emitting plain `out`/`in` members that GL matches by name instead. This is
required, not optional, when a member's type has no measurable location span — an
unsized array, or a member whose array size is a `{{ CONSTANT }}` rather than a literal
digit at parse time:

```glsl
[varyings(locations=false)]
struct Batch { vec4 items[{{ N }}]; };
```

Leaving `locations=true` (the default) on a declaration like this is a build-time error
naming the offending member and its line, and pointing at `[varyings(locations=false)]`
as the fix.

**Geometry and tessellation stages array their per-vertex interfaces automatically.**
GLSL requires `in vec3 color[];` (not `in vec3 color;`) for a per-vertex input on these
stages — `[in(...)]` emits the arrayed form for you:

| stage | `in` arrayed? | `out` arrayed? |
|---|---|---|
| vertex | no | no |
| fragment | no | no |
| geometry | yes | no |
| tess control | yes | yes |
| tess evaluation | yes | no |

```glsl
[geometry(in='triangles', out='triangle_strip', max_verts=3)]
[in(VOut)]
void gs_main() {
    for (int i = 0; i < 3; i++) {
        gColor = color[i];              // `color` is `in vec3 color[];` here
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
}
```

Arraying does not add a location — a per-vertex array of `vec3` still occupies one
location, the array dimension is separate from the location count.

**`[glsl(...)]` still works, unchanged.** It stays the escape hatch for
anything the struct form doesn't cover — an interface block, a resource whose members
mix directions, or GLSL the struct syntax has no way to express:

```glsl
[fragment]
[glsl(out vec4 fragColor;)]
void fs_main() { fragColor = vec4(1.0); }
```

**Cross-stage validation.** Because both stages of a `[program(...)]` reference the
declaration by name, a typo or a divergent struct is caught before the driver ever sees
the GLSL. A one-character typo in one stage's `[in(...)]`:

```
demo:13: [in(VertexOu)]: no interface named 'VertexOu' is declared or included. Did you mean 'VertexOut'?
demo: program 'default': vertex stage 'vs_main' writes interface 'VertexOut' (declared demo:2) but fragment stage 'fs_main' reads 'VertexOu' (used at demo:13). Did you mean 'VertexOut'?
```

Two modules declaring the same interface name with different members is also caught,
at whichever point the conflicting declarations are merged into one file's dependency
set — naming both modules, both lines, and the first differing member:

```
demo: 'VertexOut' is declared differently in two modules: b:2 has 'vec4 color' but a:2 has 'vec3 color'
```

Either way, `strict=False` downgrades these to logged warnings, like every other tlang
diagnostic — the message names the fix either way.

**Uniform block bindings work like SSBO bindings, but are a separate pool** —
`GL_MAX_UNIFORM_BUFFER_BINDINGS` and the per-stage `GL_MAX_*_UNIFORM_BLOCKS` are
distinct from the SSBO limits described above. tlang allocates and strips dead UBO
blocks the same way it does SSBOs. Bind them by name, like buffers:

```python
kernel.bind(Params=ubo_buffer, Lights=(lights_buf, 0, 256))   # (buffer, offset, size)
```

A `std140` block needs its contents laid out to the std140 rules, which loose uniforms
don't.

**Reflection.** A module has its declared interfaces:

```python
shader = shaders['demo']
shader.interfaces               # Mapping[str, InterfaceDecl] -- this module + its includes
shader.interfaces['VertexOut']  # -> InterfaceDecl(name='VertexOut', kind=VARYINGS, members=(...), ...)
```

`InterfaceDecl`, `InterfaceKind`, `InterfaceMember`, `location_span` and
`member_locations` are all importable directly from `tlang`.

**tlang has no type system.** Whether two interfaces "match" is a comparison of
declared text (member order, qualifiers, type name, array suffix), not resolved GLSL
types — a `float` member and an `int` member of the same name are a mismatch by this
comparison the same as any other difference, and there is no coercion or aliasing
check beyond that.

## Dispatching compute

```python
kernel.dispatch_for(width, height)         # enough work groups for so many threads
kernel.dispatch(groups_x, groups_y)        # so many work groups
kernel.dispatch_indirect(buffer, offset)   # as many as the buffer says

kernel.dispatch_for(n, Particles=buf, time=t)   # binds these first
kernel.dispatch(8, barrier=False)               # no barrier after it
```

Use `dispatch_for` unless you are counting work groups: with `[compute(256)]`, `dispatch(n)` runs
256 × `n` threads.

A dispatch is followed by a barrier for what the kernel uses, `kernel.default_barrier_bits`: shader
storage, and images and atomic counters if it has them. `barrier=` takes other bits.

## Textures and buffers

```python
from tlang import Buffer, Texture

light = Texture((w, h), 'rgba16f', linear=True)     # zeros. GLSL's names for the formats
art = Texture((w, h), 'srgb8_alpha8', swizzle='BGRA')
pages = Texture((w, h), 'rgba8', layers=4)          # an array

art.upload(pixels)                                  # doesn't wait for the GPU
pages.upload(pixels, at=(x, y), size=(16, 16), layer=2)
art.copy_to(pages, layer=1)
light.clear(1)

items = Buffer(shaders.layout('items').size(n))     # so many bytes, of zeros
items = Buffer(array)                               # or what it holds
items.fit(bytes)                                    # grows it if it's smaller, losing what it held
late = items.read_late()                            # its bytes from 3 calls ago, or None. doesn't wait
```

They bind as moderngl's do, which also still work. `texture.gl` and `buffer.gl` are the moderngl objects.

- `repeat=True` makes a texture tile. `levels=` gives it mip levels, and `light.level(1)` binds one as an image.
- A `'depth'` texture is for a draw's depth test.
- `size` has three numbers for a 3D texture.
- A buffer that `fit()` grew needs no `bind()` again, nor a `Graph` any change.

## Rasterizing

```glsl
[program('sparks', vertex='corner', fragment='glow', shape='triangle_strip', blend='add')]
```

```python
k.sparks.rasterize(4, instances=n, to=light, clear=True, _time=t)     # n quads
k.sparks.rasterize_indirect(counts, 16, to=light)                     # with the counts at byte 16
k.opaque.rasterize(36, to=[colour, normal, depth])                    # several, and a depth texture
present.rasterize(3, to=tlang.screen, area=(x, y, w, h))              # part of the window
```

The vertices have no attributes: the shader makes them from `gl_VertexID`, or reads them from a buffer.

| Setting of `[program(...)]` | |
|---|---|
| `shape` | `triangles`, `triangle_strip`, `triangle_fan`, `lines`, `line_strip` or `points` |
| `blend` | `off`, `over` (colours multiplied by their alpha), `alpha` (those that aren't) or `add` |
| `depth` | `off`, `less`, `less_equal`, `greater` or `greater_equal` |

For vertex attributes, make a vertex array and draw with `pipeline.render(vao, vertices=3)`,
`render_indirect()` or `transform()`, which are its own with the pipeline's resources bound first. Don't call
`vao.render()`, which draws with whatever is bound.

## Laying out a frame

A `Graph` holds a frame's passes. Lay them out once, then launch them every frame:

```python
from tlang import Graph

graph = Graph()
graph.bind(_scene=scene, _blurred=blurred)               # for every pass that declares them
graph.dispatch_for(k.blur, w, h, _out=blurred)
graph.dispatch_for(k.tonemap, w, h, _out=screen)

graph.launch(exposure=e)                                  # every frame
```

A launch does what running the passes one after another would, but:

- **There are no barriers to write.** tlang knows what each kernel reads and writes, so it places
  them. Passes that touch nothing of each other's overlap on the GPU.
- **It costs little CPU time.** The GL calls are worked out once and replayed. Only uniforms given to
  `launch()` are looked at again.

`dispatch`, `dispatch_for` and `dispatch_indirect` are the kernel's own, with the kernel as their
first argument. A kernel takes each resource from its dispatch, then from `graph.bind()`, then from its
`buffer_source`. What it was bound to before is no part of the graph.

| To | Use |
|---|---|
| set a uniform every frame | `graph.launch(time=t)` |
| replace a resource, such as after a resize | `graph.bind(_scene=new)`, or `graph.clear()` and lay it out again |
| keep last frame's of a texture or buffer | `graph.swap(double)` of a `Double`, whose `now` and `last` the passes use |
| rasterize between passes | `graph.rasterize(pipeline, 3, to=texture)` |
| copy or run other code between passes | `graph.call(function, reads=[...], writes=[...])` |
| bind the pipeline of a draw in `graph.call()` | `pipeline.bind(**graph.bindings)` |
| let passes that use different parts of one resource, reads included, overlap | `with graph.disjoint():` |
| see the order it found | `print(graph)` |
| time each pass on the GPU | `graph.profile()` |

The first launch, and the first after a change, finds the order. It takes some milliseconds, so
give what changes every frame to `launch()`.

`reads` and `writes` are the textures, buffers and framebuffers that the function uses. Without `reads`,
nothing overlaps it.

tlang can't see through a `glTextureView`. If passes write a texture and read a view of it, say so
once with `tlang.alias(texture, view)`, or they may overlap. Kernels with atomic counters or uniform
blocks can't be in a graph. Dispatch those in `graph.call()`.

## Templating with constants

`{{ NAME }}` placeholders are substituted from the `constants` dict at build time,
everywhere in the file — global scope, function bodies, and attribute arguments:

```glsl
#define TILE {{ BLOCK_SIZE }}

[compute({{ BLOCK_SIZE }})]
void cs_go() {
    uint n = {{ BLOCK_SIZE }}u;
}
```

A `{{ NAME }}` with no matching key raises `TlangDependencyError` naming the constant
and its location, rather than emitting a bogus identifier.

Substitution is Jinja-based, which has one sharp edge — see the limitation below.

## Transient buffers

`BufferPool` recycles scratch GPU buffers. Prefer the scope guards: they return the
buffer even when the body raises, which a manual `free_temp` cannot promise.

```python
from tlang import BufferPool

pool = BufferPool(ctx)

with pool.temp(size_bytes, zero=True) as scratch:
    kernel.dispatch(groups, Scratch=scratch)

with pool.frame():                  # everything allocated inside is reclaimed at exit
    a = pool.alloc_temp(1024)
    b = pool.alloc_temp(4096)

globals_buf = pool.persistent_buffer('globals', size=256)   # named, never recycled

print(pool.metrics())   # bytes pooled/checked out, high-water mark, hit/miss counts
pool.trim()             # release idle capacity
```

**Recycled memory is undefined by default.** Pass `zero=True` when your shader assumes
zeroed scratch, or you will silently read the previous pass's data — and it will appear
to work until pool occupancy changes. `BufferPool(ctx, debug_poison=True)` fills recycled
buffers with `0xCD` so stale reads fail loudly during development.

Buffers are pooled in power-of-two size classes, so a small request can never consume a
much larger pooled buffer. Using a handle after it is freed raises `TlangError` rather
than corrupting a buffer that now belongs to something else.

## Errors and debugging

Every exception derives from `TlangError` and carries a `module:line` location:

| Exception | Raised when |
|---|---|
| `TlangSyntaxError` | malformed attribute, unbalanced brackets, unterminated function body, malformed `[varyings]`/`[buffer]` struct |
| `TlangAttributeError` | unknown or misapplied attribute, bad arguments, invalid `[program(...)]`, an interface that isn't there or doesn't match |
| `TlangDependencyError` | missing module, circular `[include]`, duplicate module name, missing constant |
| `TlangBindingError` | binding conflict or exhaustion, unknown block name at runtime |
| `TlangCompileError` | a stage failed to compile — carries `.stage`, `.entry_point`, `.source` |
| `TlangLinkError` | a `[program(...)]` failed to link |

The generated GLSL is always reachable:

```python
from tlang import TlangCompileError

try:
    shaders = ShaderManager('shaders', keep_sources=True)
except TlangCompileError as e:
    print(e)          # demo:26: Failed to compile compute shader 'cs_go': ...
    print(e.source)   # the exact GLSL handed to the driver

print(shaders['demo'].sources['cs_go'])   # any stage, as it was built with keep_sources=True
```

Because tlang emits `#line` directives, driver messages reference your `.tlang` file and
line rather than generated output. When something is genuinely puzzling, dumping
`sources` is the fastest way through — it shows exactly what the driver saw,
including injected bindings and layout qualifiers.

tlang logs through the standard `logging` module under the `tlang.*` hierarchy:

```python
import logging
logging.getLogger('tlang').setLevel(logging.INFO)   # build timings, per-stage progress
```

## Known limitations

**`{{ }}` collides with GLSL brace initializers.** Templating is Jinja-based, so legal
GLSL can break the build:

```glsl
mat2 m = mat2({{1.0, 0.0}, {0.0, 1.0}});   // TemplateSyntaxError
```

Add a space (`{ {1.0, 0.0}, ... }`) or use constructor form. Nested brace initializers
are the only common construct affected. Moving to `${NAME}` delimiters — `$` is not a
valid GLSL character — is on the roadmap.

**Buffer liveness analysis is textual, not a GLSL parse.** It is deliberately biased
toward keeping blocks (a wrongly-kept block costs one binding slot; a wrongly-removed one
is a confusing compile error), but an unrelated identifier of the same name elsewhere in
the file will keep a block alive.

**A stage references one `[varyings]` interface per direction.** A vertex stage can
`[in(...)]` one interface and `[out(...)]` one interface, no
more — there's no way to compose two structs into one stage's inputs short of putting
every member in a single struct.

**No interface-block form for `[varyings]` yet.** `[varyings]` always desugars to flat,
individually-located members, never a GLSL interface block (`out Block { ... } name;`).
Flat covers all three directions with one mechanism and lets you migrate one stage at a
time; block emission is future work, not a current option.
`[buffer(...)]` does emit block form, since blocks are legal (and required) there.

**Only GLSL's builtin scalar/vector/matrix types can be auto-located.** `location_span`
is a fixed lookup table over `bool`/`float`/`int`/`uint`/`vec*`/`ivec*`/`uvec*`/`bvec*`/
`double`/`dvec*`/`mat*`/`dmat*` and their literal-sized arrays. A member of a user
struct type, or an array sized by anything other than an integer literal (including a
`{{ CONSTANT }}`), has no measurable span — declare that interface with
`[varyings(locations=false)]`, or it's a build-time error.
