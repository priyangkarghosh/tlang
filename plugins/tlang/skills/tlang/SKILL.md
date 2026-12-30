---
name: tlang
description: Write, debug, and build .tlang shader files — a GLSL preprocessor for Python/ModernGL that keeps every pipeline stage in one file using [vertex], [fragment] and [compute(...)] attributes, with [varyings] and [buffer] declarations, cross-file [include], [extern] constants, enums and structs that Python reads, and Texture, Buffer and Graph objects to run it all. Use this whenever you encounter a .tlang file, the tlang package, ShaderManager/Shader/Kernel/Pipeline/Graph, or are asked to write, fix, or compile GLSL compute/vertex/fragment/geometry/tessellation shaders in a project that has tlang as a dependency — including when the user just says "the shader" or "the compute kernel" and the repo contains .tlang files.
---

# tlang

A `.tlang` file is GLSL plus attributes in `[...]`. One file holds every stage of a pipeline. tlang builds it for
moderngl inside the Python program: there is no command line and no output file.

Each stage function (`[compute(...)]`, `[vertex]`, `[fragment]`, `[geometry(...)]`, `[tess_control(...)]`,
`[tess_eval(...)]`) becomes its own shader, of the file's declarations and the functions it calls.

## Build a project

```python
import moderngl as mgl
from tlang import ShaderManager

ctx = mgl.create_context(require=460, standalone=True)   # a GL context must exist first

shaders = ShaderManager('shaders', {'BLOCK_SIZE': 256})  # the folder, relative to this file, and the
                                                         # values of [extern]s

kernel = shaders.demo.cs_go        # the kernel cs_go in shaders/demo.tlang
pipeline = shaders.demo.default    # the pipeline of [program('default', ...)]

kernel.dispatch_for(width, height, particles=buf, _scene=texture, time=t)   # binds by name, and runs
pipeline.rasterize(3, to=tlang.screen, _scene=texture)
```

A module's name is its path under the folder: `shaders/fx/blur.tlang` is `fx.blur` in `[include(fx.blur)]`, and
its kernels are `shaders.fx.blur.name`. If anything fails to build, `ShaderManager` raises with the file and line.

## A compute kernel

```glsl
// shaders/blur.tlang
[extern] int RADIUS;

uniform sampler2D _scene;
uniform sampler2D _blurred;
uniform float strength = 1.0;

[compute(8, 8)]
void blur() {
    ivec2 q = ivec2(gl_GlobalInvocationID.xy);
    vec4 sum = vec4(0.0);
    for (int x = -RADIUS; x <= RADIUS; x++) sum += _scene[q + ivec2(x, 0)];
    _blurred[q] = mix(_scene[q], sum / float(2 * RADIUS + 1), strength);
}
```

```python
from tlang import ShaderManager, Texture

shaders = ShaderManager('shaders', {'RADIUS': 4})
scene, blurred = Texture((w, h), 'rgba16f'), Texture((w, h), 'rgba16f')
shaders.blur.blur.dispatch_for(w, h, _scene=scene, _blurred=blurred)   # one thread a texel
```

## A pipeline

```glsl
// shaders/glow.tlang
uniform vec4 tint;
[buffer] vec4 sparks[];

[varyings]
struct Corner { vec2 uv; };

[program('glow', vertex='corner', fragment='shine', shape='triangle_strip', blend='add')]

[vertex] [out(Corner)]
void corner() {
    uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    gl_Position = vec4(sparks[gl_InstanceID].xy + (uv * 2.0 - 1.0) * 0.1, 0.0, 1.0);
}

[fragment] [in(Corner)] [glsl(out vec4 colour;)]
void shine() {
    colour = tint * max(0.0, 1.0 - 2.0 * distance(uv, vec2(0.5)));
}
```

```python
shaders.glow.glow.rasterize(4, instances=n, to=texture, clear=True, sparks=buf, tint=(1, 0.8, 0.4, 1))
```

## Reading declarations from Python

```glsl
// shaders/grid.tlang
[extern] enum Held { SPANS, MEDIUM };
[extern] float SCALE = 0.5;

[extern]
struct Cell { int interior; uint start; Held held; };
```

```python
Held = shaders.enum('Held')                    # an IntEnum: Held.MEDIUM == 1
shaders.constant('SCALE')                      # 0.5, or the value ShaderManager was given
cells = np.zeros(n, shaders.struct('Cell'))    # a numpy dtype, laid out as an item of a buffer
cells['held'] = Held.MEDIUM

cell = shaders.packer('Cell')                  # writes one item from its members, by name
cell.pack_into(data, i * cell.size, interior=-1, start=0, held=Held.SPANS)
```

Python reads only what the shader marks `[extern]`, so declare it once, there, and not again in Python. Kernels and
pipelines need no mark. The rules are in `references/resources.md`.

## Rules that prevent the frequent mistakes

**Declaring**

- **Uniforms, samplers, images and shared memory are plain GLSL at module scope**: `uniform int _jump;`,
  `shared uint total;`. Group them by blank lines and comments. A stage gets the ones it uses.
- **`[buffer] vec2 positions[];`** declares a buffer that Python binds as `positions`. One of several members is
  `[buffer] struct Counts { uint a; uint b; };`, bound as `Counts`, whose members the shader names alone: `a`.
- **`[list] Light lights[];`** is a buffer whose size a frame works out: shaders write `lights[i]` and
  `lights.count`, and Python makes it with `List(shaders.layout('lights'), capacity=n)`. A `Graph` grows it to a recent
  count, so don't read a count back to size a buffer by hand.
- **`[extern] int SIZE;`** is a constant that Python gives, usable anywhere, as in `[compute(SIZE)]`. Prefer it to
  `#define SIZE {{ SIZE }}`.
- **Python reads only what is `[extern]`**: `[extern] enum Held { ... };`, `[extern] struct S { ... };` and
  `[extern] int SIZE;` are `shaders.enum('Held')`, `shaders.struct('S')` and `shaders.constant('SIZE')`. Mark what
  Python needs rather than copy it there. An enum's values must be plain numbers, and a struct's arrays need sizes.
- **`enum Profile { AIR, RADIAL };`** at module scope gives `Profile.AIR`, always with the enum's name, and the type
  `Profile`, an `int` (or a `uint`, as `enum Tile : uint { ... }`) in structs, buffers and functions.
- **A struct's constructor takes names**, as Python's calls do: `CellHeader(interior, shapeCount=n, shapeStart=s)`.
  A member may have a default, `uint _pad0 = 0u;`, which a call leaves out. It's a constructor's only: it fills no
  buffer and no `CellHeader h;`.
- **`SUBGROUP_SIZE`** is a constant in every shader, the card's, so it may be an array's size or a work group's, as in
  `[compute(SUBGROUP_SIZE)]`. A shader that uses it fails to build where the driver has no subgroups.
- **`[varyings]`** is for `[in(Name)]` and `[out(Name)]`, of which a stage takes one each. A fragment stage's output is
  `[glsl(out vec4 colour;)]`.
- **Geometry and tessellation stages array their inputs by themselves**: index `color[i]`, and declare no `[]`.
- **A helper function needs no attribute.** Its file and every file that `[include]`s it can call it.
- **`[abstract] vec4 shown(vec4 before);`** declares a function that each file which includes this one defines, so that
  several share a stage or a helper that calls it. See `references/patterns.md`.
- **`[glsl(...)]` is the way out** to raw GLSL above one stage. Don't rewrite existing ones unasked.

**Texels**

- **A texture has one name, and its texels are read and written by index.** For `uniform sampler2D _field;`,
  `_field[q]` is `texelFetch(_field, q, 0)`, and `_field[q] = v;` writes a texel, for a `v` of 1 to 4 channels. An
  array of samplers takes its own index first, `_maps[i][q]`, and can't be written. No `+=`, and no writing one
  channel (`_field[q].r = 1.0`).
- **Declare an image only where a sampler can't do it**: for atomics, another mip level, or the texels in another
  format. One that is only written needs no format, `uniform writeonly image2D _out;`.

**Running**

- **Bind everything by name**, with `kernel.bind(**resources)` or in the dispatch. It stays bound to that kernel.
  Names that only other shaders use are ignored, so one dict can serve many kernels. A name that no shader mentions is
  an error, and so is running a kernel without something it needs.
- **Prefer `kernel.dispatch_for(n)`** to `dispatch(groups)`. It counts threads, so Python needn't know the kernel's
  `[compute(...)]`.
- **A dispatch or a draw already has the right barrier** for the buffers, images and atomic counters that it writes,
  and an indirect one for its counts. Pass `barrier=` only for a buffer that is next read as a uniform block, vertices
  or indices, or `False` for none.
- **Size buffers with `shaders.layout('name')`**: `.size(n)` in bytes, `.offset('member')` and a numpy `.dtype`.
  An `[extern] struct`'s is `shaders.struct('Name')`. Don't count bytes by hand.
- **Write items one at a time with `shaders.packer('Name').pack_into(data, offset, member=...)`**, not a
  `struct.Struct` of your own: it takes the members by name, a vector's or array's as a sequence of scalars, and is
  as fast. Don't keep the members' order in Python.
- **Make textures with `tlang.Texture(size, 'rgba16f')`** and buffers with `tlang.Buffer(size)`.
- `packed.view('rgb9_e5', linear=True)` samples the bits of a 2D `r32ui` texture as RGB. Compatible
  colour views share all mip levels. Graphs track them automatically. Write a mip with `packed.level(i)`.
  Releasing the source releases its views.
- **Draw with `pipeline.rasterize(3, to=texture)`**. With vertex attributes it's
  `pipeline.render(vao, to=texture)`. Without `to=` that ignores the program's `shape`, `blend` and `depth`, and
  `vao.render()` draws with whatever is bound.
- **What is drawn many times a frame is prepared once**: `draw = pipeline.prepare(to=texture, items=buf)`, then
  `draw.rasterize(4, instances=n, first_instance=i, tint=t)` within `with tlang.batch():`.
- **`viewport=(x, y, w, h)` fits the whole picture into part of the target, and `scissor=` crops it.** Set
  `tlang.screen.size` when the window is resized, or draws keep covering its first size.
- **For a frame of many passes, use a `Graph`**: no barriers to place, and little CPU time.

## Debugging: printf from inside a shader

```glsl
[buffer] float depths[];

[compute(64)]
void solve() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid == 0u) printf("depth %f\n", depths[gid]);   // from few threads
}
```

```python
shaders = ShaderManager('shaders', debug=True)
shaders.demo.solve.dispatch_for(n, depths=buf)
for line in shaders.stdout.drain(): print(line)   # demo:6  depth 0.5
shaders.stdout.dropped                            # lines lost: about 125 a dispatch get through
```

It takes `%d`, `%u`, `%f`, `%x` and `%%`. Without `debug=True` it costs nothing, so it may stay in.

## References

| Question | Read |
|---|---|
| Every attribute, its arguments and defaults | `references/attributes.md` (generated: don't edit) |
| Declaring buffers, varyings, constants and enums, and what Python reads of them | `references/resources.md` |
| `ShaderManager`, binding, `Texture`, `Buffer`, `enum()`, `struct()`, `rasterize`, `Graph`, `printf` | `references/runtime.md` |
| What an error means | `references/errors.md` |
| Whole shaders to copy | `references/patterns.md` |

Needs Python 3.13+ and moderngl 5.12+. Check a change by building it: if `ShaderManager(...)` raises nothing,
everything compiled and linked.
