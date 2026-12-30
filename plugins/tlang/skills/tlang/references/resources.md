# Declaring buffers, varyings and constants

| Written | Is |
|---|---|
| `[buffer] vec2 positions[];` | a buffer, that Python binds as `positions` |
| `[buffer] struct Counts { uint a; uint b; };` | a buffer of several members, that Python binds as `Counts` |
| `[list] Light lights[];` | a buffer of `lights[]` and `lights.count`, that a `Graph` grows to the count |
| `[varyings] struct VertexOut { vec3 color; };` | what one stage hands the next |
| `[extern] int SIZE;` | a constant that Python gives, and can read |
| `enum Profile { AIR, RADIAL = 4 };` | named values, `Profile.AIR`, and a type, `Profile` |
| `[extern] enum Held { SPANS, MEDIUM };` | an enum that Python reads too, as an `IntEnum` |
| `[extern] struct Cell { int a; uint b; };` | a struct that Python reads too, as a numpy dtype |
| `uniform float time;`, `shared uint total;` | plain GLSL, at module scope |
| `layout(std140) uniform Lights { vec4 positions[16]; };` | a uniform block, plain GLSL too. Python binds it as a buffer |

The declaration is on its attribute's line or the next one with code. A stage gets only what it uses, so a file may
declare any number.

## Buffers

```glsl
[buffer] vec2 positions[];                         // bound as positions
[buffer] readonly coherent float pressure[];       // GLSL's memory qualifiers go before the type
[buffer(std140)] vec4 colours[16];                 // std430 unless it says so
[buffer(name='ElementCount')] uint count;          // bound as ElementCount, and `count` in the shader

[buffer]
struct Contacts { uint pairs; uint overflow; uvec2 found[]; };
```

- The members of the struct form are named alone in the shader, as GLSL's are: `found[pairs]`. It takes no name after
  the `}`.
- One `[buffer]` declares one buffer: `vec2 a[], b[];` is an error.
- Raw GLSL works too, `layout(std430) buffer Data { uint data[]; };`, and a `binding = N` in it is kept.
- The buffers of one entry point have a limit, of 16 on many cards. tlang counts only those it uses.

## Lists

```glsl
[list] Light lights[];                             // lights[] and lights.length(), and lights.count

uint at = atomicAdd(lights.count, 1u);             // append
if (at < uint(lights.length())) lights[at] = light;
```

- `count` is how many the shaders wanted, which may pass `length()`: read `min(count, length())` items. A shader
  sets it, or adds to it, and resets it each frame.
- Python makes it with `tlang.List(shaders.layout('lights'), capacity=n)`, and a graph takes nothing else for it.
  A `Graph` that launches with it grows it to a recent count, a frame or two late, keeping what it held, without
  waiting for the GPU. It never shrinks.
- `graph.call(f, writes=[lights])` grows it too, for a list that a function's own dispatches write.
- `[list]` takes `Type name[];` and memory qualifiers, which go on both members. No struct form, no layout.

## Varyings

```glsl
[varyings] struct MeshVertex { vec3 position; vec3 normal; };
[varyings] struct VertexOut { vec3 color; flat uint id; };

[vertex] [in(MeshVertex)] [out(VertexOut)]
void vs_main() {
    color = normal * 0.5 + 0.5;
    id = uint(gl_InstanceID);
    gl_Position = vec4(position, 1.0);
}

[fragment] [in(VertexOut)] [glsl(out vec4 fragColor;)]
void fs_main() { fragColor = vec4(color, 1.0); }

[program('mesh', vertex='vs_main', fragment='fs_main')]
```

- A stage takes one `[in(...)]` and one `[out(...)]`, of `[varyings]` only. A compute kernel takes neither.
- A vertex stage's `[in(...)]` is its vertex attributes.
- Members have locations in order from 0, and a big type takes several: `mat4` takes 4. Ask for them with
  `tlang.member_locations(shaders['demo'].interfaces['MeshVertex'])`.
- A struct with a member whose size tlang can't tell, such as one sized by `{{ N }}`, needs
  `[varyings(locations=false)]`.
- GLSL wants arrays for the inputs of geometry, `tess_control` and `tess_eval` stages and the outputs of
  `tess_control`. tlang makes them so: write `color[i]` in the shader, and no `[]` in the struct.
- The two stages of a program are compared by the text of their structs. If they differ, it's an error.

## Constants from Python

```glsl
[extern] int SIZE;               // ShaderManager('shaders', {'SIZE': 64}), or the build fails
[extern] float SCALE = 1.0;      // with a default

[compute(SIZE, SIZE)]
void go() { ... }
```

They are `int`, `uint`, `float` or `bool`, at module scope, one to an attribute, and each becomes a GLSL `const`. In
`[compute(...)]` one needs GLSL 4.40.

**A struct of them** is given as a mapping, or as an object with an attribute of each member, such as a dataclass:

```glsl
struct Trace { int steps; float relax; };
struct Optics { uint directions; Trace trace; };
[extern] Optics optics;

shared vec3 found[optics.directions];
```

```python
ShaderManager('shaders', {'optics': {'directions': 64, 'trace': {'steps': 256, 'relax': 1.6}}})
ShaderManager('shaders', {'optics': Optics(directions=64, trace=Trace(steps=256, relax=1.6))})   # dataclasses
```

Other keys and attributes are ignored, and a member that is missing raises. It takes no arrays and no defaults.
`shaders.constant('optics')` gives it back as a dict.

**Variants:** `precompile=[...]` builds the file once for each value, for a branch that the driver can then remove.

```glsl
[extern(precompile=[false, true])] bool fancy;
```

```python
shaders.demo[True].solve.dispatch_for(n)     # `shaders.demo.solve` is an error: it needs a value
shaders.demo[1, True].solve                  # two such constants, in the order they are declared
```

Two of them build every pair of values, so keep them in small files.

**`{{ SIZE }}`** is replaced by the value anywhere in a file. It's for what a constant can't do, such as a type's name.
As it is Jinja, GLSL's `{{1.0, 0.0}, ...}` needs a space between the braces.

## Enums

```glsl
enum Profile { AIR, UNIFORM, RADIAL, LINEAR };       // 0, 1, 2, 3
enum Tile : uint { EMPTY, EDGELESS = 4, EDGES, };    // 0u, 4u, 5u

struct Shape { Profile kind; float ior; };
[buffer] Shape shapes[];

Profile next(Profile p) { return p == Profile.LINEAR ? Profile.AIR : Profile(p + 1); }
```

- A value is always `Profile.AIR`, so two enums may each have a `NONE`. Inside its own declaration an earlier value
  may be named alone: `B = A + 1`.
- `Profile` is an `int`, or a `uint` after `: uint`, wherever a type goes. A buffer lays it out as one, and Python reads
  it as one.
- A file sees the enums of those it `[include]`s. Each value is a GLSL `const int tlang_Profile_AIR`, which is the name
  a driver's message gives.
- An `#if` can't see a value, and an attribute takes none but `[compute(...)]` and `[glsl(...)]`. An `[extern]` constant
  can't have an enum's type: make it an `int`.
- `[extern] enum Held { ... };` is one that Python reads too. See below.

## Constructing structs

```glsl
struct CellHeader { int interiorShape; uint shapeStart; uint shapeCount; uint _pad0 = 0u; uint _pad1 = 0u; };

CellHeader a = CellHeader(interior, start, written);                        // the pads take their defaults
CellHeader b = CellHeader(interior, shapeCount=written, shapeStart=start);  // positional first, then by name
```

- As Python's calls: those by position first, then `member=value` in any order. Each member is given once, and each
  without a default is given. A default may come before a member without one: then it's left out by naming the rest.
- The call becomes GLSL's, with every member in order. A complete call with no names is left as it is.
- A default is GLSL written into the call, so make it a constant: a number, an enum's value, or for an array member a
  constructor of the array. It can't name another member, and doesn't change the layout or fill a buffer.
- Inside such a call `S(x = y)` names the member `x`, never assigns to a variable `x`.
- A `[buffer]` or `[varyings]` struct's members have no defaults, nor does a struct that ends in `T items[];`.

## Raw GLSL above a stage

```glsl
[compute(16, 16)]
[glsl(
    layout(rgba16f, binding = 0) uniform writeonly image2D _out;   // stays at image unit 0
    layout(r32ui) uniform uimage2D _count;                         // tlang picks one
)]
void cs_go() { ... }
```

Its text goes to the driver as it is. `layout(...) in;` lines in it are checked against the stage's own.

## Extensions

`[extend(GL_NV_gpu_shader5)]` enables one. `[extend(int64)]` enables all that 64-bit integers and their atomics need.
Subgroup functions need none: tlang sees them.

## Asking what a module declares

```python
shader = shaders['fx.blur']
shader.interfaces['VertexOut'].members
shader.uniforms['strength'].default   # and .type_name. None if nothing reads it, or for a texture
shader.externs['SIZE'].value
kernel.bindings, kernel.uniform_blocks     # the buffers and uniform blocks a kernel uses, by name
```

## What Python reads: `[extern]`

Python reads an enum, a struct or a constant only if the shader marks it `[extern]`, so declare it once, in the shader,
and not again in Python. Kernels and pipelines need no mark. Asking for one that isn't `[extern]` raises at its line.

**An enum**, as an `IntEnum`:

```glsl
[extern] enum Held { SPANS, MEDIUM, FLAT = 4, LEVEL };   // 0, 1, 4, 5
```

```python
Held = shaders.enum('Held')
Held.MEDIUM                                             # <Held.MEDIUM: 1>
```

Its values must be plain: left out, a number (`-1`, `0x3`, `2u`), or an earlier value named alone (`B = A`). Python
can't tell `B = A + 1` or `1 << 2`: write the number.

**A constant**: the value given, else its default.

```glsl
[extern] int CELLS;
[extern] float SCALE = 0.5;
[extern(precompile=[1, 2])] int mode;
```

```python
shaders = ShaderManager('shaders', {'CELLS': 64})
shaders.constant('CELLS'), shaders.constant('SCALE')    # 64, 0.5
shaders.grid[2].constant('mode')                        # a precompiled one, from its variant
```

A struct's is a dict of its members. A plain `const int LANES = 4;` isn't read: make it `[extern] int LANES = 4;`.

**A struct**, as the numpy dtype of an item of a buffer (std430), which is what `layout('cells').dtype` gives for a
`[buffer] Cell cells[];`:

```glsl
const int LANES = 4;

[extern]
struct Cell { int interior; uint start; Held held; float weights[LANES]; };
```

```python
cells = np.zeros(n, shaders.struct('Cell'))
cells['held'] = Held.MEDIUM
buffer = tlang.Buffer(cells)
```

- An array's size is a number, a `{{ N }}`, an `[extern] int`, or a `const int` that is a number. Not `w[]`, nor
  `w[N * 2]`. An array without a size belongs to the buffer: `[buffer] Cell cells[];`.
- Its members are scalars, vectors, matrices, enums (an `int`, or a `uint`) and structs, which need no `[extern]` of
  their own. A `bool` is read as a `uint`. No samplers or images.

To write one item at a time, as a renderer does thousands of times a frame, use its packer. It's as fast as a
`struct.Struct`, and takes every member by name, so Python keeps no copy of their order:

```python
cell = shaders.packer('Cell')
cell.pack_into(data, i * cell.size, interior=-1, start=0, held=Held.SPANS, weights=(1, 0, 0, 0))
```

- A vector, matrix or array of them is a sequence of its scalars, a matrix's column by column. A struct is a mapping
  of its members, and an array of structs a sequence of them.
- A member that is missing or unknown raises `TypeError`, and one that doesn't fit raises `TlangError` naming it.

**Where they're read from.** `shaders.enum('Held')` looks in every module, and `shaders.toaster.grid.enum('Held')` only
under `toaster.grid`. A module of declarations alone, with no kernels, counts too. Two modules that declare one name
differently make it raise: read it from one of them.
