# Runtime: the Python side

## ShaderManager

```python
from tlang import ShaderManager

shaders = ShaderManager('shaders')                            # every .tlang file under it
shaders = ShaderManager('shaders', {'BLOCK_SIZE': 256})       # with the values of [extern]s
shaders = ShaderManager([engine_shaders, 'shaders'])          # several folders, as one tree
shaders = ShaderManager({'engine': engine_shaders, '': 'shaders'})   # the first's modules are engine.blur, ...
```

It builds everything at once, for the current moderngl context. A relative folder is relative to the
file that makes the call. The rest are keywords:

| Option | Default | |
|---|---|---|
| `ctx` | the current context | |
| `version` | the newest the context has | GLSL's, such as `'460 core'` |
| `strict` | `True` | a shader that fails raises, once all have been tried. With `False`, see `shaders.failures` |
| `keep_sources` | `False` | keeps every stage's GLSL, in `shaders['fx.blur'].sources`. Those that fail are always kept |
| `debug` | `False` | `printf` prints |
| `cache` | `True` | keeps the build and its compiled programs on disk, for the next start to reuse. `TLANG_CACHE=0` turns it off too |

## Getting kernels and pipelines

They are attributes, after the folders and file they are in:

```python
shaders.fx.blur.horizontal     # the kernel `horizontal` in shaders/fx/blur.tlang
shaders.fx.horizontal          # so is this, if no other file under fx has one
shaders.screen.present         # the pipeline of [program('present', ...)] in screen.tlang

k = shaders.fx                 # a group: everything under it
k.bind(_scene=scene)           # binds to all of it
k.default_barrier_bits = bits  # for all its kernels
k.kernels, k.pipelines         # all of them, by name
```

A module with `[extern(precompile=[...])]` constants is indexed by their values, in the order they are
declared: `shaders.solver[True].solve`, or `shaders.solver[2, True].solve` for two.

`shaders['fx.blur']` is the module itself, to inspect: `kernels`, `pipelines`, `variants`, `interfaces`, `externs`,
`sources`, `failures`, `ok`. `pipeline.stages` has the function of each stage, as
`{'vertex': 'corner', 'fragment': 'shine'}`. Its `group` is what `shaders.fx.blur` gives, for a file whose name can't
be an attribute: `shaders['_util'].group.bind(...)`.

## Binding

```python
kernel.bind(Particles=buf, _scene=texture, threshold=0.5)
kernel.dispatch_for(n, Particles=buf)                 # or where it runs
```

Everything is bound by its name in the shader, at once or over several calls. It stays bound to that
kernel until it is replaced, whatever other kernels bind.

| Declared as | Takes |
|---|---|
| buffer or uniform block | a buffer, or `(buffer, offset, size)` |
| sampler | a texture. An array of samplers, or of images, takes a tuple with one per element |
| sampler that is also written | a texture, or a `Double` |
| image | a texture, or `(texture, read, write, level, format)` |
| atomic counter | a buffer, or `(buffer, offset)`, where its binding starts |
| uniform | the value. An array takes a sequence with one per element |

- **A name that only other shaders use is ignored**, so one dict can serve many kernels. One that no shader
  mentions is an error that suggests the right one.
- **What a kernel uses and doesn't have raises when it runs**, uniforms too, unless the GLSL gives them a
  default (`uniform float gain = 1.0;`). `allow_unbound={'Name'}` lets it run.
- A value of the wrong kind raises before anything is bound. `shaders.name_conflicts` has the names that
  kernels declare differently, which one dict can't serve.
- Don't use binding numbers: they change. `kernel.bound` has what is bound, by name.

`shaders.buffer_source = buffers` gives every kernel a dict to find the buffers it isn't given. It looks again each time the kernel runs.

tlang doesn't see what raw GL binds. Call `tlang.invalidate_bindings()` after it.

## Sizing and filling buffers

```glsl
struct Particle { vec3 position; float mass; };
[buffer] Particle particles[];
```

```python
layout = shaders.layout('particles')
buf = Buffer(layout.size(n))                # the bytes that n items take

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

## Enums, constants and structs

```python
Held = shaders.enum('Held')                    # an [extern] enum, as an IntEnum
shaders.constant('SCALE')                      # an [extern] constant: the value given, else its default
cells = np.zeros(n, shaders.struct('Cell'))    # an [extern] struct, laid out as an item of a buffer
shaders.packer('Cell').pack_into(data, offset, interior=-1, start=0, held=Held.SPANS)   # one item, by name
shaders.toaster.grid.enum('Held')              # only from the modules under toaster.grid
```

Python reads only what is `[extern]`, so declare it once, in the shader, and not again in Python. What each takes is
in `resources.md`.

- A name that two modules declare differently raises, so read it from one of them, as in the last line.
- A module of declarations alone, with no kernels, counts.
- A precompiled constant is read from a variant: `shaders.grid[2].constant('mode')`.

## Running a kernel

```python
kernel.dispatch_for(width, height)         # enough work groups for so many threads
kernel.dispatch(groups_x, groups_y)        # so many work groups
kernel.dispatch_indirect(buffer, offset)   # as many as the buffer says

kernel.dispatch(8, barrier=False)          # no barrier after it
kernel.dispatch(8, barrier=bits)           # this one
```

Sizes are given by position, and everything else by name. A dispatch is followed by a barrier for what
the kernel uses (`kernel.default_barrier_bits`): shader storage, and images and atomic counters if it
has them. A draw is followed by one if it writes any, and an indirect run has one before it for its
counts. Pass bits if a buffer is next read as a uniform block, vertices or indices:
`barrier=moderngl.UNIFORM_BARRIER_BIT`, which replaces the default.

`kernel.local_size` is the size of its work group.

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

lights = List(shaders.layout('lights'), capacity=256)   # a [list]'s buffer
lights.capacity                                     # the items it has room for, lights.length() in a shader
lights.grow()                                       # to a recent count. a Graph does it itself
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
- `read_late(size, offset)` is for one call a frame of each part, and each part comes back on its own. A buffer keeps
  the copies of the last 32 parts read.
- A buffer that `fit()` grew needs no `bind()` again, nor a `Graph` any change.
- A `Graph` grows each `List` it holds when it launches, so call `grow()` only for one dispatched outside a graph,
  once a frame after its dispatches.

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

## Graph

For a frame of many passes. It is laid out once, and launched every frame:

```python
from tlang import Graph

graph = Graph()
graph.bind(_scene=scene, _blurred=blurred)        # for every pass that declares them
graph.dispatch_for(k.blur, w, h, _out=blurred)    # the kernel, then as the kernel's own
graph.dispatch_for(k.tonemap, w, h, _out=screen)

graph.launch(exposure=e)                          # every frame
```

tlang knows what each kernel reads and writes, so it places the barriers and overlaps passes that don't
depend on each other. A launch replays GL calls that were worked out once, so it costs little CPU time.

- **What changes every frame goes to `launch()`**, and must be a uniform. Leaving out one that nothing else
  gives is an error. Changing anything else makes
  the next launch work everything out again, which takes some milliseconds.
- A pass's resources come from its dispatch, then `graph.bind()`, then `buffer_source`. What the kernel
  was bound to elsewhere doesn't count.
- A kernel may be in it several times. Each dispatch must give the same uniforms.
- `graph.swap(double)` swaps a `Double` before every launch, for this frame's and last's. See below.
- `graph.rasterize(pipeline, 3, to=texture)` and `graph.rasterize_indirect(pipeline, counts, to=texture)` add
  a pipeline's. `graph.render(pipeline, vao, to=texture)` and `graph.render_indirect(pipeline, vao, commands,
  to=texture)` add one with a vertex array, and wait for what writes its vertices.
- `graph.clear_resource(light)` clears a texture or buffer to zeros, or a texture to a value given second.
  `graph.copy(source, to)` copies one to another. It takes the arguments of `copy_to()`, or for buffers `offset=`,
  `to_offset=` and `size=`. `graph.upload(resource, data)` writes data in every launch. It takes the arguments of
  `upload()`, or `offset=` for a buffer, and `data` may be a function that returns it.
- `graph.call(function, reads=[...], writes=[...])` runs any other function. Without
  `reads`, nothing overlaps it. In it, `pipeline.bind(**graph.bindings)` binds what the graph has.
- `with graph.disjoint():` lets passes overlap that use different parts of one resource. tlang can't
  check that they do.
- `tlang.alias(texture, view)` says that `view` is a `glTextureView` of `texture`.
- `print(graph)` shows the order, a row per group of passes that overlap. `print(graph.explain())` adds each epoch's
  barrier bits and blocking hazards.
- `graph.launch_timed()` launches and times each pass, without waiting for the GPU. `graph.times` is then a list of
  `(name, ms)` from some frames ago, and `[]` at first. `graph.profile()` runs each pass alone and waits.
- It takes no temp buffers.

## Double

Two of a texture or buffer, which take turns: `now` is the newest, and `last` the one before it.

```python
from tlang import Double, Texture

light = Double(lambda: Texture(size, 'rgba16f'))     # makes both

# across frames: the graph swaps it before every launch
graph.swap(light)
graph.dispatch_for(k.blend, w, h, _lightLast=light.last, _outLight=light.now)

# over passes
for step in steps:
    seeds.swap()
    graph.dispatch_for(k.jump, w, h, _seeds=seeds.last, _outSeeds=seeds.now, _step=step)
```

- Where one name is both read and written, bind the `Double` itself: `_seeds=seeds` reads `last` and writes
  `now`.
- After a launch, `light.now` is what it wrote. Nothing in the graph needs laying out again.
- It may hold anything `make` returns, such as a tuple of textures. `for texture in light` is both of them.

## Arena

Owns the textures, buffers, pinned buffers and shaders made inside its `with`, and frees them with one `release()`.
Python doesn't free those that it collects.

```python
from tlang import Arena

arena = Arena()
with arena:
    shaders = ShaderManager('shaders')
    light = Texture(size, 'rgba16f')

arena.release()     # all of them. it may be entered again
```

- An error inside the `with` frees what was made. A `ShaderManager` that fails to build frees its programs itself.
- If something fails to release, the rest are released first, and then its error is raised.
- `shaders.release()` frees one manager's programs. Its kernels and pipelines raise if used after that.
- One made inside another belongs to it, whenever it is entered.

## printf

```glsl
if (gid == 0u) printf("depth %f after %d steps\n", depth, steps);
```

```python
shaders = ShaderManager('shaders', debug=True)
kernel.dispatch(n)
for line in shaders.stdout.drain(): print(line)   # physics.dynamics:42  depth 0.5 after 3 steps

shaders.stdout.stream(print)   # or as they come, from a background thread
shaders.stdout.stop()
shaders.stdout.dropped         # how many were lost
```

- **Print from few threads.** One dispatch gets about 125 lines through, as threads that print at the
  same moment compete for a place. `stdout.dropped` counts the rest.
- Takes `%d`, `%u`, `%f`, `%x` and `%%`, and at most 8 values. A wrong count fails the build.
- Without `debug` it does nothing and costs nothing.
- The log holds `debug_log_capacity` lines, 4096 unless given, until they are read. `clear()` empties it.
- An exception from `stream()`'s function is logged, and the next line still comes.
- Repeated lines are shown once with a count, and `stream()` shows at most 200 a second. See its
  `dedup` and `rate_limit`.

## Pinned buffers

Memory that the CPU and GPU share, so reading or writing it needs no copy.

```python
buf = tlang.PinnedBuffer(size)
kernel.dispatch(groups, Particles=buf)
buf.fence()              # after the GL work that uses it
data = buf.read()        # waits for that work
```

- `read()` and `write()` wait for the last `fence()`. With `sync=False` they don't, and neither does
  `buf.mapping`, the memory itself: the GPU may be using it.
- It can't be resized. `buf.release()` frees it, or the `Arena` it was made in does. Python doesn't when it collects
  one.
- It needs GL 4.4, or `GL_ARB_buffer_storage`: `tlang.buffer_storage_supported(ctx)` tells.

## Which tlang is running?

`tlang.build_info()` has the version and the folder it was imported from. An old copy may have the same
version, so go by the folder.

## Checking a change

Build it: `ShaderManager(...)` raises if anything fails to compile or link, with the file and line.
`logging.getLogger('tlang').setLevel(logging.INFO)` shows each step.
