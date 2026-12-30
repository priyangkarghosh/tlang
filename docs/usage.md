# Using tlang

How to write, build and run shaders with tlang. Every attribute is in
[attribute-reference.md](attribute-reference.md), and how tlang works in [architecture.md](architecture.md).

## Contents

- [Setting up](#setting-up)
- [Writing a .tlang file](#writing-a-tlang-file)
- [Modules](#modules)
- [Programs and kernels](#programs-and-kernels)
- [Buffers and bindings](#buffers-and-bindings)
- [Texels](#texels)
- [Varyings](#varyings)
- [Uniforms and shared memory](#uniforms-and-shared-memory)
- [Constants](#constants)
- [Enums](#enums)
- [Constructing structs](#constructing-structs)
- [Reading shaders from Python](#reading-shaders-from-python)
- [Dispatching compute](#dispatching-compute)
- [Textures and buffers](#textures-and-buffers)
- [Rasterizing](#rasterizing)
- [Laying out a frame](#laying-out-a-frame)
- [Transient buffers](#transient-buffers)
- [Errors and debugging](#errors-and-debugging)
- [Known limitations](#known-limitations)

## Setting up

tlang builds shaders with the driver, so it needs a moderngl context first:

```python
import moderngl as mgl
from tlang import ShaderManager

ctx = mgl.create_context(require=460, standalone=True)   # or your window's context

shaders = ShaderManager('shaders', {'BLOCK_SIZE': 256})  # the folder, and the [extern]s' values
```

A relative folder is relative to the file that makes the `ShaderManager`. One that is missing, or has no
`.tlang` files, raises `TlangDependencyError`.

There may be several, as in `ShaderManager([engine_shaders, 'shaders'])`. Their modules form one tree, so
`[include(...)]` reaches across them. To keep their names apart, give a folder a namespace, as in
`ShaderManager({'engine': engine_shaders, '': 'shaders'})`. Its `fx/blur.tlang` is then `engine.fx.blur` everywhere, in
its own files too, and the folder under `''` has none.

A file is a module, named by its path in its folder:

| File | Module name |
|---|---|
| `shaders/demo.tlang` | `demo` |
| `shaders/fx/blur.tlang` | `fx.blur` |

That name is what `[include(...)]` takes. Two files with the same one, in two folders say, are an error.

Python reaches files, kernels and programs as attributes, so they can't have the name of one that tlang has there,
such as `layout`, `struct` or `bind`. That fails the build. One that starts with an underscore isn't an attribute:
`shaders['_util'].group` is the group of `_util.tlang`, as `shaders.demo` is that of `demo.tlang`. It works for any
file.

A uniform or buffer may have the name of an argument, such as `clear` or `barrier`. Set it with `bind()`, as in a draw
or a dispatch it is the argument. tlang warns of it.

A shader that fails raises, once the rest are built. With `strict=False` it is logged instead, and raises when it is
first used. `shaders.failures` has the errors.

## Writing a .tlang file

A `.tlang` file is GLSL. Attributes in square brackets add structure on top:

```glsl
[compute(256)]
void cs_accumulate() {
    uint gid = gl_GlobalInvocationID.x;
    totals[gid] += 1u;
}
```

An attribute belongs to the next function, or to the declaration after it. Blank lines and comments may come
between. Several may share one bracket, with commas between, or be on lines of their own.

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

If `a` includes `b` and `b` includes `c`, then `a` has what is in `c` too.

Each entry point gets only the functions it calls, and those that these call, in whatever order
they are written. A call takes the function of its own file before an include's. Two functions of
different files that one entry point calls can't have the same name and parameter types. A function named like
one of GLSL's own, such as `mix`, replaces it and gives a warning.

### Functions that the including file defines

`[abstract]` declares a function without a body. Each file that includes the declaration defines its own:

```glsl
// shaders/effect.tlang
[abstract] vec4 shown(vec4 before);

[vertex]
void box() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }

[fragment] [glsl(out vec4 light;)]
void paint() { light = shown(vec4(0.25)); }
```

```glsl
// shaders/dust.tlang
[include(effect)]
uniform float amount = 0.5;
[program('surface', vertex='box', fragment='paint')]

vec4 shown(vec4 before) { return before * amount; }
```

- The stages that `dust` takes from `effect`, and the functions of `effect` that `dust` calls, use the `shown` of `dust`
  and what that needs: its uniforms, buffers, functions and includes.
- The definition has the declaration's return type and parameter types. The names of its parameters may differ.
- It may also be in another file that `dust` includes, or further down: if `scene` includes `dust`, it has its `shown`,
  or may define another for the stages it takes from `effect`. A stage of `dust` keeps the one that `dust` sees.
- `effect` builds by itself as long as none of its own programs or kernels needs `shown`. No file takes a kernel from
  one it includes, so put what kernels share in a function of `effect`, and each kernel beside its `shown`.

## Programs and kernels

A `[compute]` function is a **kernel**. Vertex and fragment functions, and the rest, are made into a **pipeline** by
naming them in a `[program(...)]`:

```glsl
[program('default', vertex='vs_main', fragment='fs_main')]
```

The stages are named as their attributes are: `vertex`, `fragment`, `geometry`, `tess_control` and `tess_eval`. A stage
may be in an included file, so that several programs share it. The file's own comes first. A stage that no
`[program(...)]` names gives a warning.

```python
kernel = shaders.demo.cs_go        # the kernel cs_go in shaders/demo.tlang
pipeline = shaders.demo.default    # the pipeline of [program('default', ...)]
```

A kernel is dispatched and a pipeline is drawn with `pipeline.rasterize(3, to=texture)`. Both bind by name.
`pipeline.stages` has the function of each stage, here `{'vertex': 'vs_main', 'fragment': 'fs_main'}`.

## Buffers and bindings

```glsl
[buffer] vec4 positions[];              // one member, that Python binds as `positions`
[buffer(std430)]
struct Particles { uint count; vec4 pos[]; };   // several, that Python binds as `Particles`
```

`[buffer(std140)]` is the other layout, and `[buffer(name='...')]` gives Python another name. Plain GLSL works too,
and tlang chooses its binding unless you do:

```glsl
layout(std430) buffer Cells { uint cells[]; };
layout(std430, binding = 3) buffer Fixed { uint counts[]; };
```

Bind everything by name:

```python
kernel.bind(Particles=buf, Fixed=(buf2, 0, 1024), _scene=texture, time=t)   # (buffer, offset, size)
kernel.bound                                                                # what is bound, by name
```

Names that only other shaders use are ignored, so one dict can serve many kernels. One that no shader
mentions is an error. So is running a kernel without something it needs.

A stage gets only the buffers and textures that it uses, so a module may declare any number. The driver has a limit for
one stage, of 16 buffers on many cards, and going past it raises `TlangBindingError`.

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

### Lists that grow

A list holds as many items as the shaders count, which they may not know until they run, such as what a pass finds.

```glsl
[list] Light lights[];

[compute(64)]
void find() {
    ...
    uint at = atomicAdd(lights.count, 1u);
    if (at < uint(lights.length())) lights[at] = light;
}
```

```python
lights = tlang.List(shaders.layout('lights'), capacity=256)
graph.bind(lights=lights)
```

- `lights[i]` and `lights.length()` are its items and how many fit, as an array's are. In Python that is
  `lights.capacity`.
- `lights.count` is how many items the shaders wanted, which may be more than fit. Set it, or add to it as items are
  appended. Reset it each frame, before the first pass that adds to it.
- A `Graph` whose passes write a list copies its count after them, as does one whose `graph.call()` names it in
  `writes=`. When a graph that holds the list launches later, once the GPU has made that copy, it grows the list to
  the largest such count. So a frame that wants more than fits loses the rest for a frame or two. Growing never waits
  for the GPU, and keeps what the list held, with its count lowered to the items that fitted.
- A graph takes only a `List` for a `[list]`. Outside a graph, call `lights.grow()` once a frame, after the dispatches
  that write it.
- A list doesn't shrink. `layout.offset('count')` is 0, `layout.dtype` is an item's, and `layout.size(n)` the bytes
  of the count and `n` items.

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

## Varyings

What one stage hands the next is declared once, as a struct:

```glsl
[varyings]
struct VertexOut { vec3 color; vec2 uv; };

[vertex] [out(VertexOut)]
void vs_main() {
    color = vec3(1.0, 0.0, 0.0);
    uv = vec2(0.0, 0.0);
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}

[fragment] [in(VertexOut)] [glsl(out vec4 fragColor;)]
void fs_main() {
    fragColor = vec4(color, 1.0);
}

[program('default', vertex='vs_main', fragment='fs_main')]
```

A stage takes at most one struct for each of `[in(...)]` and `[out(...)]`. A vertex stage's `[in(...)]` is its vertex
attributes. `[glsl(...)]` is for anything else, as `fragColor` here.

The members have locations in order, from 0, and `tlang.member_locations(shaders['demo'].interfaces['VertexOut'])` gives
them. A type whose size tlang can't tell, such as a struct or an array whose size isn't a number, needs
`[varyings(locations=false)]`: GL then matches the members by name.

`shaders['demo'].uniforms` has the name, type and default of each uniform that the module declares or includes, outside
blocks. Those that nothing reads are in it too, with a default of None, though the driver drops them.

Where GLSL wants an array, an input of a geometry or a tessellation stage or an output of `[tess_control]`, it is one:

```glsl
[geometry(in='triangles', out='triangle_strip', max_verts=3)] [in(VertexOut)]
void gs_main() {
    for (int i = 0; i < 3; i++) {
        gColor = color[i];
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
}
```

## Uniforms and shared memory

They are plain GLSL, at module scope, and a stage gets those it uses:

```glsl
uniform float exposure = 1.0;                       // the 1.0 is if Python sets no value
layout(std140) uniform Frame { mat4 view; vec4 eye; };  // a uniform block, bound like a buffer
shared uint total;                                  // a work group's
```

## Constants

An `[extern]` is a constant that Python gives: an `int`, `uint`, `float` or `bool`, or a struct of them.

```glsl
[extern] int TILE;
[extern] float SCALE = 1.0;     // with a default

[compute(TILE, TILE)]
void cs_go() { ... }
```

```python
shaders = ShaderManager('shaders', {'TILE': 16})
```

`SUBGROUP_SIZE` is a constant in every shader, the card's threads per subgroup: in Python it's `shaders.subgroup_size`.
Where the driver has no subgroups that is None, and a shader that uses the constant fails to build.

A struct is declared above its `[extern]`, and given as a mapping of its members, or as an object with an attribute of
each, such as a dataclass. What else it has is ignored.

With `[extern(precompile=[...])]` the module is built once for each value, and Python picks one:

```glsl
[extern(precompile=[false, true])] bool fancy;
```

```python
shaders.demo[True].cs_go.dispatch()
```

A file that includes such a module has none of its values, so it may use only what doesn't need the constant. To build
the other file for each value, move the `[extern(...)]` line there, or pass the constant to a function as an argument.

`{{ TILE }}` is replaced by the constant's value anywhere in a file, attributes included. It's Jinja, so GLSL with two
braces in a row, such as `mat2({{1.0, 0.0}, {0.0, 1.0}})`, needs a space between them.

## Enums

```glsl
enum Profile { AIR, UNIFORM, RADIAL, LINEAR };
enum Tile : uint { EMPTY, EDGELESS = 4, EDGES };     // EDGES is 5

struct Shape { Profile kind; float ior; };
[buffer] Shape shapes[];

[compute(64)]
void cs_trace() {
    Profile kind = shapes[gl_GlobalInvocationID.x].kind;
    if (kind == Profile.AIR) return;
    switch (kind) { case Profile.RADIAL: break; default: break; }
}
```

- A value is named through its enum, as `Profile.RADIAL`, so two enums may each have a `NONE`. `RADIAL` alone isn't
  one.
- The values count up from 0, each one more than the last. `= ` gives one a value: a number, or any constant that GLSL
  can work out, such as an `[extern]`, a `{{ N }}`, another enum's value or an earlier one of its own, as `B = A + 1`.
- The enum's name is a type, which is `int`, or `uint` after `: uint`. It goes wherever a type does: in a struct, a
  buffer, a function's parameters, an array and a cast, as `Profile(i)`. A buffer lays it out as that type, so Python
  reads it as one: its field of `shaders.layout('shapes').dtype` is an `int32`.
- An enum is declared at module scope. A module sees the enums of those it includes, as it sees their structs, and two
  that it sees can't have one name, nor the name of a struct, a function or a macro. That, and a value that isn't
  there, raise `TlangAttributeError` at the line.
- In the GLSL, each value is a constant, as `const int tlang_Profile_RADIAL = 2;`. A driver's message names that.
- `[glsl(...)]` and `[compute(...)]` are GLSL, and may name a value. Other attributes take none, and nor does an `#if`.
- `[extern] enum Profile { ... };` lets Python read it: see [Reading shaders from Python](#reading-shaders-from-python).

## Constructing structs

```glsl
struct CellHeader { int interiorShape; uint shapeStart; uint shapeCount; uint _pad0 = 0u; uint _pad1 = 0u; };

CellHeader a = CellHeader(interior, start, written);                        // _pad0 and _pad1 are 0u
CellHeader b = CellHeader(interior, shapeCount=written, shapeStart=start);  // the rest by name, in any order
```

- A struct's constructor takes its arguments as Python's calls do: those by position first, in the members' order,
  then those by name, `member=value`, in any. A member is given once, and each that has no default is given.
- A member's default is written in the struct, `uint _pad0 = 0u;`. One with a default may come before one without, as
  the members' order is the layout's: then it's left out only by naming those after it.
- Each call becomes GLSL's, with every member in order: `CellHeader(interior, start, written, 0u, 0u)`. A call that
  names no member and leaves none out is left as it is written.
- A default is GLSL written into each call that leaves its member out, so it's worked out there: make it a constant, a
  number or an enum's value. It can't name another member. It's only the constructor's: it doesn't fill a buffer, and
  `CellHeader h;` is as GLSL leaves it.
- A default doesn't change the struct's layout. `shaders.layout(...)` is the same as without it.
- A member that is an array is given whole, by position or by name, and its default is a constructor of an array of
  its type. tlang makes no zero of its own.
- A module may construct the structs of those it includes. A struct that ends in a runtime-sized array has no
  constructor, and the members of a `[buffer]` or `[varyings]` struct, or of a struct in a function, have no defaults.

## Reading shaders from Python

Python reads what a shader marks `[extern]`, so it needn't declare it again:

```glsl
[extern] enum Held { SPANS, MEDIUM };
[extern] int CELL_PAD = 2;

[extern]
struct CellHeader { int interiorShape; uint shapeStart; Held held; uint _pad0 = 0u; };
```

```python
Held = shaders.enum('Held')                           # an IntEnum: Held.MEDIUM == 1
pad = shaders.constant('CELL_PAD')                    # the value ShaderManager was given, else the default
cells = np.zeros(n, shaders.struct('CellHeader'))     # a numpy dtype

cell = shaders.packer('CellHeader')                   # writes one item, by its members' names
cell.pack_into(data, i * cell.size, interiorShape=-1, shapeStart=0, held=Held.SPANS, _pad0=0)
```

- `enum(name)` is an `IntEnum`. Python reads each value's number, so a value is a number or an earlier one of its own,
  as `C = A`.
- `constant(name)` is an `[extern]` constant's value. A struct's is a dict of its members. A precompiled one is read
  from a variant, as `shaders.demo[True].constant('fancy')`.
- `struct(name)` is the dtype of the struct as an item of a buffer (std430): the dtype that `shaders.layout(...)` gives
  a `[buffer] CellHeader cells[];`. Its arrays are sized by numbers, `{{ N }}`s or consts that are numbers. Its
  members may be other structs, which needn't be `[extern]`.
- `packer(name)` writes an item of the struct as `struct(name)` lays it out, into a `bytearray` or anything else
  `struct.pack_into` takes, at a byte offset. Each member is given by name, so a struct whose members move needs no
  change in Python. A vector, matrix or array of them is a sequence of its scalars, a matrix's column by column. A
  struct is a mapping of its members, and an array of structs a sequence of them. It's as fast as a `struct.Struct`,
  for a loop that writes thousands of items.
- A missing or unknown member raises `TypeError`, as any call does. A value that doesn't fit raises `TlangError`
  naming it, as in `CellHeader.pack_into: 'held' (int): required argument is not an integer`.
- Only what is `[extern]` is read. Asking for another enum, struct or const raises `TlangAttributeError` at its line.
- `shaders` reads every module, those with no kernels too, and a group reads the modules under it. A module has what it
  declares, not what it includes. If two modules declare a name differently, it raises `KeyError` naming them, and
  `shaders.toaster.grid.enum('Held')` reads one.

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

A dispatch is followed by a barrier for what the kernel uses, `kernel.default_barrier_bits`: shader storage, and images
and atomic counters if it has them. A draw is followed by one if it writes any of these. So what runs next may read them
as buffers, images or textures, and `dispatch_indirect()` and `rasterize_indirect()` may read their counts.

It doesn't cover a buffer that is next read as a uniform block, as vertices or as indices. Give those bits yourself,
as in `barrier=moderngl.UNIFORM_BARRIER_BIT`, or `VERTEX_ATTRIB_ARRAY_BARRIER_BIT` or `ELEMENT_ARRAY_BARRIER_BIT`.
They replace the default. `barrier=False` puts none. A `Graph` places its own.

## Textures and buffers

```python
from tlang import Buffer, Texture

light = Texture((w, h), 'rgba16f', linear=True)     # zeros. GLSL's names for the formats
art = Texture((w, h), 'srgb8_alpha8', swizzle='BGRA')
pages = Texture((w, h), 'rgba8', layers=4)          # an array

art.upload(pixels)                                  # doesn't wait for the GPU
pages.upload(pixels, at=(x, y), size=(16, 16), layer=2)
art.copy_to(pages, layer=1)
light.clear((0.1, 0.1, 0.2, 1))                     # or one number for every channel
light.build_levels()                                # of a texture with levels=, from its first
late = light.read_late(size=(1, 1))                 # its pixels from 2 calls ago, or None. doesn't wait

items = Buffer(shaders.layout('items').size(n))     # so many bytes, of zeros
items = Buffer(array)                               # or what it holds
items.fit(bytes)                                    # grows it if it's smaller, losing what it held
late = items.read_late()                            # its bytes from 2 calls ago, or None. doesn't wait
```

They bind as moderngl's do, which also still work. `texture.gl` and `buffer.gl` are the moderngl objects.

- `repeat=True` makes a texture tile. `levels=` gives it mip levels, and `light.level(1)` is one of them, to bind as an
  image or to draw to: `rasterize(3, to=light.level(1))`.
- Only `build_levels()` fills the further levels from the first. Call it after changing a texture that is drawn smaller,
  or it turns black there. GL doesn't average integers, so an integer texture's are written one by one.
- `upload()` and `read()` take a `level=`, a `layer=`, and an area as `at=` and `size=`. `copy_to()` takes `corner=`,
  `from_layer=` and `from_level=` of the texture it copies, and `at=`, `layer=` and `level=` of the one it copies to.
- `clear()` takes a number for every channel, or a tuple of one for each. It clears every level.
- A `'depth'` texture is for a draw's depth test.
- `Texture(size, 'depth', compare='less_equal')` is for a `sampler2DShadow`. `texture(_shadow, vec3(uv, depth))` is 1
  where `depth` is less than or equal to the texture's, and with `linear=True` the average of four such answers. Leave
  `compare` out to read the depths with a `sampler2D`. The wrong one of the two raises.
- `size` has three numbers for a 3D texture.
- A plain 2D colour texture can share all its levels with views of compatible formats. For example,
  `packed = Texture((w, h), 'r32ui', levels=4)` and `rgb = packed.view('rgb9_e5', linear=True)` let a shader
  write packed bits to `packed.level(1)` and sample them as RGB through `rgb`. Creating a view preserves the bits.
  Each view has its own `linear` and `repeat` settings. Integer textures use nearest filtering.
  Releasing a texture releases its views. Releasing a view leaves its source intact.
- `read_late(size, offset)` is for one call a frame of each part, and each part comes back on its own. A buffer keeps
  the copies of the last 32 parts read.
- A buffer that `fit()` grew needs no `bind()` again, nor a `Graph` any change.

### Releasing them

`release()` frees a texture, a buffer, or the programs of a `ShaderManager`. Python doesn't when it collects one. An
`Arena` frees all that were made inside it:

```python
from tlang import Arena

arena = Arena()
with arena:
    shaders = ShaderManager('shaders')
    light = Texture((w, h), 'rgba16f')

arena.release()
```

- An error inside the `with` frees what was made. A `ShaderManager` that fails to build frees its programs itself.
- If something fails to release, the rest are released first, and then its error is raised.
- A kernel or pipeline raises if it is used after its `ShaderManager` was released, and so does a graph that has one.
- An arena made inside another belongs to it, whenever it is entered. So a part of a program that remakes its textures
  can keep an arena of its own, and still go with the rest.

## Rasterizing

```glsl
[program('sparks', vertex='corner', fragment='glow', shape='triangle_strip', blend='add')]
```

```python
k.sparks.rasterize(4, instances=n, to=light, clear=True, _time=t)     # n quads
k.sparks.rasterize_indirect(counts, 16, to=light)                     # with the counts at byte 16
k.opaque.rasterize(36, to=[colour, normal, depth])                    # several, and a depth texture
present.rasterize(3, to=tlang.screen, viewport=(x, y, w, h))          # the whole picture, in part of the window
present.rasterize(3, to=tlang.screen, scissor=(x, y, w, h))           # that part of the picture alone
```

The vertices have no attributes: the shader makes them from `gl_VertexID`, or reads them from a buffer.

`viewport` and `scissor` are (x, y, width, height) in pixels, from the bottom left. A viewport fits the whole picture
into the rectangle, for a split screen, a minimap or a letterbox. A scissor leaves the picture as it is, and crops it.
A draw may take both. `clear` empties all of the target, whatever they are.

`tlang.screen` starts at the size that the window had when the context was made, as GL doesn't say when it is resized.
Tell it in the window's resize callback. Setting `ctx.screen.viewport` does the same:

```python
tlang.screen.size = width, height        # in pixels, not in the window's own units
```

| Setting of `[program(...)]` | |
|---|---|
| `shape` | `triangles`, `triangle_strip`, `triangle_fan`, `lines`, `line_strip` or `points` |
| `blend` | `off`, `over` (colours multiplied by their alpha), `alpha` (those that aren't) or `add` |
| `depth` | `off`, `less`, `less_equal`, `greater` or `greater_equal` |

`rasterize()` uses these whatever GL was set to. After it, blending and the depth test are off.

A program with a depth test needs a depth to test against, or the draw raises: one `'depth'` texture in `to=`, or a
window made with a depth buffer. `clear=` empties the depth too. It gives a texture of integers the colour's numbers as
integers.

### With a vertex array

For vertex attributes, make a vertex array of `pipeline.mglo` and render it to a target:

```python
vao = ctx.vertex_array(k.lit.mglo, [(vbo, '3f 3f', 'position', 'normal')])
k.lit.render(vao, to=[colour, depth], clear=True, camera=camera)
k.lit.render_indirect(vao, commands, to=[colour, depth])   # five uints a draw, as moderngl reads them
```

With `to=` such a draw is as `rasterize()` is: it uses the program's `shape`, `blend` and `depth`, and takes `clear=`,
`viewport=` and `scissor=`. A `mode=` replaces the shape.

**Without `to=` it uses none of them.** `pipeline.render(vao)` binds the pipeline's resources, then draws to the
framebuffer in use with the vertex array's mode and whatever blending and depth test GL was left at. That is for a
program that sets GL itself. `pipeline.transform(vao, buffer)` is for transform feedback, which draws nothing.

Don't call `vao.render()`, which draws with whatever is bound.

### Many draws a frame

`rasterize()` looks up its target and everything it binds each time. For what is drawn many times a frame, do that once:

```python
spark = k.sparks.prepare(to=light, sparks=sparks, _noise=noise)     # binds these, and keeps all that is bound

with tlang.batch():
    for first, count, tint in groups:
        spark.rasterize(4, instances=count, first_instance=first, tint=tint)
```

- A prepared draw has its own target, resources and uniforms. Binding others to the pipeline doesn't change it, and
  several of one pipeline don't change each other. A uniform it is given stays until it is given another.
- Its textures and buffers are set when it is prepared. `fit()` and `write()` on them are fine. For others, prepare
  another draw.
- `first_instance=` is the shader's `gl_BaseInstance`, which `gl_InstanceID` doesn't include.
- `spark.bind(clear=0.5)` sets a uniform that shares its name with an argument.
- `tlang.batch()` keeps the target, blending and depth test of each draw for the next, and puts GL back at its end.
  Every draw inside gains from it, prepared or not. Dispatches and graphs work inside. Draw and clear only with tlang
  there, as moderngl's own would find GL as the last draw left it.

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
| rasterize between passes | `graph.rasterize(pipeline, 3, to=texture)`, or `graph.render(pipeline, vao, to=texture)` |
| clear a texture or buffer | `graph.clear_resource(light)`, or a texture to a value: `graph.clear_resource(light, 1.0)` |
| copy one to another, or a part of it | `graph.copy(light, history)`, with the arguments of `copy_to()`. For buffers, `offset=`, `to_offset=` and `size=` |
| upload data in every launch | `graph.upload(buffer, get_data)`, with the arguments of `upload()`, or `offset=` for a buffer |
| run other code between passes | `graph.call(function, reads=[...], writes=[...])` |
| bind the pipeline of a draw in `graph.call()` | `pipeline.bind(**graph.bindings)` |
| let passes that use different parts of one resource, reads included, overlap | `with graph.disjoint():` |
| see the order it found | `print(graph)` |
| see each epoch's barriers and blocking hazards | `print(graph.explain())` |
| time each pass on the GPU, every frame | `graph.launch_timed()` in place of `launch()`, then `graph.times` |
| time each pass alone, waiting for the GPU | `graph.profile()` |

The first launch, and the first after a change, finds the order. It takes some milliseconds, so
give what changes every frame to `launch()`.

`reads` and `writes` are the textures, buffers and framebuffers that the function uses. Without `reads`,
nothing overlaps it.

Graphs track `Texture.view()` automatically. For a view created outside tlang with `glTextureView`, say so
once with `tlang.alias(texture, view)`, or they may overlap.

`graph.upload()` takes an array or bytes, which it reads again in every launch, or a function that returns them.
Clearing a `Double` clears its `now`, and every pass takes turns with it, clears and copies too.

`graph.times` is a list of each pass's name and GPU milliseconds. Neither it nor `launch_timed()` waits for the GPU, so
they are of a launch some frames ago, and `[]` until the first is finished. Where passes overlap, each has the time from
when the one before it was done, so they add up to the whole launch. `profile()` runs each alone, so its times add up to
more.

## Errors and debugging

Every exception derives from `TlangError` and carries a `module:line` location:

| Exception | Raised when |
|---|---|
| `TlangSyntaxError` | a malformed attribute, struct or enum, unbalanced brackets, a function with no end |
| `TlangAttributeError` | an unknown or misplaced attribute, bad arguments, varyings that don't match, a missing constant |
| `TlangDependencyError` | missing module, circular `[include]`, duplicate module name, missing `{{ CONSTANT }}` |
| `TlangBindingError` | a resource or uniform that is missing, unknown or of the wrong kind, or too many of them |
| `TlangCompileError` | a stage failed to compile. It has `.stage`, `.entry_point` and `.source` |
| `TlangLinkError` | a `[program(...)]` failed to link |
| `TlangBuildError` | several modules failed. It has `.failures`, each one's errors |

The GLSL that the driver got is there to read:

```python
from tlang import TlangCompileError

try:
    shaders = ShaderManager('shaders', keep_sources=True)
except TlangCompileError as e:
    print(e)          # demo:26: Failed to compile compute shader 'cs_go': ...
    print(e.source)   # the exact GLSL handed to the driver

print(shaders['demo'].sources['cs_go'])   # any stage, as it was built with keep_sources=True
```

The driver's messages point at your `.tlang` file and line.

tlang logs through the standard `logging` module under the `tlang.*` hierarchy:

```python
import logging
logging.getLogger('tlang').setLevel(logging.INFO)   # build timings, per-stage progress
```

## Known limitations

- `{{ }}` collides with GLSL's nested brace initializers: see [Constants](#constants).
- An enum is its type in the GLSL, so `f(Profile)` and `f(int)` are one function, and GLSL doesn't check that a value
  is of the right enum. A variable can't have the name of an enum that its module sees, though a struct's member can.
  An `[extern]` constant can't have an enum's type: make it an `int`, and compare it with the values.
- In a struct's constructor, `S(x = y)` names the member `x`, though GLSL reads it as an assignment to a variable `x`.
  If `S` has no member `x`, it's an error.
- An `[extern]` of a struct is given each member by Python, those with defaults too.
- What a shader uses is found by name, not by parsing the GLSL. So a buffer stays in a stage that has something else of
  its name, and counts towards the driver's limit.
