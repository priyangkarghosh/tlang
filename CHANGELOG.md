# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

A version is the date of its release, year first, as in 26.12.28. So a later one always sorts above an earlier one, but
it doesn't say whether shaders or calls must change: that is under Changed and Removed. The versions 1.3.26 and
12.18.26 were dates with the month first.

## [Unreleased]

### Added
- `shader.uniforms`: the name, type and default of each uniform that a module declares or includes, also of those that
  nothing reads, which the driver drops. So a tool can offer a shader's settings.
- Plain 2D colour textures support compatible format views with `Texture.view()`, integer mip levels
  and the `rgb9_e5` format. Graphs track their shared storage automatically.
- `Graph`: a frame's dispatches, draws and other calls, added once and launched every frame. It finds which may
  overlap, places the barriers and replays the GL calls, so a frame costs far less CPU time. `graph.explain()` shows
  each epoch's barrier bits and the hazards that kept each pass from moving earlier. `alias()` tells it that one
  texture is a `glTextureView` of another.
- `graph.clear_resource()`, `graph.copy()` and `graph.upload()`: clears, copies and uploads as passes, whose reads and
  writes the graph knows. A `Graph` also takes kernels with uniform blocks and atomic counters.
- `graph.launch_timed()` and `graph.times`: the GPU time of each pass, some frames late, without waiting for the GPU.
  `graph.profile()` stops the frame for each pass.
- `Texture` and `Buffer`: zeros when made, by GLSL's names for the formats, with uploads, reads and clears that don't
  wait for the GPU. A `Buffer` may grow without being bound again.
- `Double`: two of a texture or buffer that take turns, such as this frame's and last's.
- `Arena`: owns the textures, buffers and shaders made inside its `with`, so that one `release()` frees them all. An
  error inside frees them too.
- `[list] Light lights[];` and `List`: a buffer of items and a count, `lights[i]` and `lights.count`, for what a
  frame finds. A `Graph` grows it to the count the shaders wrote, keeping what it held, without waiting for the GPU,
  and takes only a `List` for a `[list]`.
- `pipeline.rasterize()` and `rasterize_indirect()` draw to textures or `tlang.screen`, with no vertex array or
  framebuffer. The `shape`, `blend` and `depth` test are settings of `[program(...)]`, whatever GL is set to.
- The cache keeps the compiled programs too, so a start whose shaders didn't change compiles nothing. This was left to
  the driver's own cache, which all apps share: a start could take as long as the first one when that had dropped them.
- An edit compiles only the programs whose code it changes. A comment, or lines that only moved, compile nothing, even
  in a file that many include. The stages it didn't change aren't generated again either.
- `pipeline.prepare(to=...)`: a draw that looks up its target and resources once, for what is drawn many times a frame.
  Its `rasterize()` takes `first_instance=`. `with tlang.batch():` keeps GL's draw state from one draw to the next.
- `viewport=(x, y, w, h)` on a draw, which fits the whole picture into part of the target, for a split screen, a
  minimap or a letterbox.
- `pipeline.render()` and `render_indirect()` take `to=`, `clear=`, `viewport=` and `scissor=`. With `to=` they use the
  program's `shape`, `blend` and `depth`, which they ignored whatever the guide said. Without it they draw as before,
  with GL's own state. `graph.render()` and `graph.render_indirect()` add such a draw to a `Graph`.
- A draw that writes a buffer, an image or an atomic counter ends with a barrier, as a dispatch does, and takes the same
  `barrier=`. `dispatch_indirect()`, `rasterize_indirect()` and `render_indirect()` put one before they read their
  counts, so these needn't give `COMMAND_BARRIER_BIT` any more.
- `tlang.screen.size` can be set, so that draws cover the window after it is resized.
- `field[q]` reads a texel of a sampler or an image, and `field[q] = v;` writes one. A texture needs no image
  declared beside its sampler to be written, and has one name in Python.
- `SUBGROUP_SIZE` is a constant in every shader, the card's threads per subgroup, so it may size an array or a work
  group. In Python it's `shaders.subgroup_size`.
- `shaders.layout('name')`: a buffer's size, its members' offsets and its numpy dtype, as its shaders declare it.
- `kernel.bound` and `pipeline.bound`: what is bound to them, by name.
- `pipeline.stages`: the function of each stage, as its `[program(...)]` names them.
- `bind()` and the dispatches take uniform blocks.
- `pipeline.render()`, `render_indirect()` and `transform()` take bindings, as a dispatch does.
- `enum Profile { AIR, RADIAL = 4 };` and `enum Tile : uint { ... };`. A value is named `Profile.AIR`, so two enums
  may share a value's name, and `Profile` is a type: an `int`, or a `uint`, in a struct, a buffer or a function. A
  module sees the enums of those it includes.
- A folder of shaders may have a namespace, `ShaderManager({'engine': engine_folder, '': 'shaders'})`. Its modules are
  then `[include(engine.blur)]` and `shaders.engine.blur`, so they can't clash with those of another folder.
- A `[program(...)]` may use a stage of a module that its file includes, so that several share a vertex stage.
- `[abstract] vec4 shown(vec4 before);` declares a function that the files which include this one define, each its own.
  The stages that they take from it, and its helpers, call theirs. A missing definition, or one with other types, is
  an error when the tree builds.
- A struct's constructor takes arguments by name, as Python's calls do: `CellHeader(interior, shapeCount=n,
  shapeStart=s)`. A member may have a default, `uint _pad0 = 0u;`, which a call may leave out. Each call becomes
  GLSL's, with every member in order, and the default doesn't change the struct's layout. In such a constructor,
  `S(x = y)` names the member `x`, where GLSL would assign to a variable `x`.
- Python reads what a shader marks `[extern]`, so it needn't declare it again. `[extern] enum Held { ... };` is
  `shaders.enum('Held')`, an `IntEnum`. `[extern] struct CellHeader { ... };` is `shaders.struct('CellHeader')`, the
  numpy dtype of an item of a buffer of it, as `shaders.layout(...)` gives. `shaders.constant('TILE')` is an `[extern]`
  constant's value. A group reads the modules under it, those with no kernels too, and raises where two declare a
  name differently.
- An `[extern]` of a struct may be given as an object with an attribute of each member, such as a dataclass, as well
  as a mapping.
- `shaders.packer('Cell')` writes an item of an `[extern] struct` into a buffer, as `shaders.struct('Cell')` lays it
  out: `pack_into(data, offset, interior=-1, start=0, ...)`. It takes each member by name, so Python keeps no copy of
  their order, and is as fast as a `struct.Struct`.
- `shaders.fx.pipelines`: the pipelines under a group, by name, as `kernels` has its kernels.
- `texture.build_levels()` fills a texture's further mip levels from its first. They were black unless a kernel wrote
  each.
- `rasterize(3, to=texture.level(1))` draws to a mip level.
- `texture.upload()` and `read()` take a `level=`, and `read()` a `layer=` and an area, `at=` and `size=`. `copy_to()`
  takes `at=` and `level=` of the texture it copies to, and `from_layer=` and `from_level=` of its own.
- `texture.read_late()` gives what `read()` gave 2 calls ago, without waiting for the GPU.
- `texture.clear((r, g, b, a))` clears to a colour.
- `ShaderManager.release()` frees its programs. Its kernels, its pipelines and a graph that has one raise if used then.
- `Texture(size, 'depth', compare='less_equal')` works with a `sampler2DShadow`.

### Changed
- `Graph.launch()` takes less CPU time, as the arguments of its GL calls are converted once, when it is laid out. So do
  `bind()`, `rasterize()` and `dispatch()` when they are given what they were given before.
- A block that tlang names, as for `[buffer] vec2 name[];`, is `tlang_blkname` in the GLSL, where it was `name__blk`:
  GLSL reserves names with two underscores together. Python binds it by `name`, as before.
- A draw's `area=` is called `scissor=`, as it crops the picture. `area=` still works, with a `DeprecationWarning`.
- The value of an `[extern]` of a struct, in `shader.externs`, is a dict of its members, whatever it was given as.
- tlang needs Python 3.13, and no longer needs `bitarray`.
- A stage is an attribute of its own, with its settings: `[compute(16, 16)]`, `[vertex]`,
  `[fragment(early_tests=true)]`, `[geometry(in='points')]`, `[tess_control(vertices=3)]` and `[tess_eval]`.
  `[program(...)]` takes the same names. A size that `[compute]` isn't given is 1.
- Including a module makes its functions callable, with no `[export]` or `[link]`. An entry point gets only those it
  reaches, in whatever order they are written. A call takes the function of its own module first. Two that one entry
  point reaches with the same name and parameters are an error.
- Uniforms and shared memory are plain GLSL at module scope: `uniform int count;`, `shared uint total;`, or
  `layout(std140) uniform Frame { ... };` for a block.
- `[in(VertexOut)]` and `[out(VertexOut)]` are `[uses(VertexOut, dir='in')]` and `[uses(VertexOut, dir='out')]`.
- A kernel that calls subgroup functions needs no `[extend]` for them.
- `ShaderManager(dir, constants)` takes the folder first. The rest go by name, and `ctx` and `version` default to the
  current context and the newest GLSL it has.
- Kernels and pipelines are attributes of the `ShaderManager`: `shaders.blur`, or `shaders.fx.blur` where several
  have the name. `shaders['fx.blur']` is a module.
- `bind()` may be given some of what a kernel needs. What is missing raises when it runs, uniforms among it: one that
  was never set was silently zero. One with a default, `uniform float gain = 1.0;`, needs no value. A name that no
  shader mentions raises.
- A dispatch takes its sizes by position only, and `barrier=` takes the bits that `barrier_bits=` did.
- A pipeline binds its resources when it draws, so draw with `pipeline.render(vao)` and not `vao.render()`.
- `buffer_source` is looked in each time a kernel runs, with no need for a `bind()`.
- A cold build compiles every shader at once, on the driver's threads.
- What each kernel and pipeline writes is found when it is built, and kept in the cache. It was found when a pipeline
  first drew or a graph was first launched, which could hold up a frame by some 10 ms for each. So the warning about a
  local variable with a buffer member's name comes at the build.
- Changing a vector uniform costs about a third less. An array of samplers given the textures it has costs less too.
- `PinnedBuffer(size)` needs no context, and belongs to the `Arena` it is made in. Python no longer frees one when it
  collects it, as that may be on a thread with no context, so call `release()`.

### Removed
- `bind_ssbo`, `bind_texture`, `bind_image`, `bind_ubo`, `bind_counter`, `bind_atomic_counter`, `set_uniform`, their
  plurals, and uniforms set and read with `kernel['name']`. `bind()` takes everything.
- `BufferPool`, `TempHandle` and `clear_buffer()`. Use `Buffer`, and `PinnedBuffer` for memory the CPU and GPU share.
- `get_shader`, `get_kernel`, `get_pipeline`, `get_program` and `get_source`.
- `declared_blocks`, `Shader.programs`, `Shader.buffer_source`, `dispatch_timed`, `elems_per_thread`, and
  `bump_*_table_generation`, whose place `invalidate_bindings()` takes.
- `[shader(...)]`, `[numthreads(...)]`, `[link(...)]`, `[export]`, `[uses(...)]`, `[uniforms]` and `[shared(...)]`.
- The attributes that were one setting of a stage, such as `[triangles]`, `[max_verts(n)]`, `[cw]` and
  `[early_fragment_tests]`, and the stages' short names: `[geom(...)]`, `[tesc(...)]`, `[tese(...)]` and `[frag(...)]`.
- `[extend!(...)]` and `[require(...)]` for `[extend(...)]`, and its groups `subgroup` and `subgroup_all`.
- `[unroll]`, `[loop]`, `[branch]`, `[flatten]`, `[fastopt]` and `[noopt]`, which drivers ignore.
- `#name<args>` for an attribute, and `[resourceblock(...)]` for `[glsl(...)]`.
- `1`, `on` and `yes` for `true` in an attribute, and `0`, `off` and `no` for `false`.

### Fixed
- A graph cleared the same one of a swapped `Double` in every launch, when `graph.call()` was given the `clear` of a
  `Buffer`. So every other frame kept what the last one left.
- `texture.copy_to()` checks what it copies itself, and doesn't wait for the driver to say whether it could.
- More work groups than the driver runs are an error, in a `Graph` too. GL ignored the dispatch.
- A uniform block at an offset that isn't a multiple of the driver's step, or in a buffer that is too small for it, is
  an error. GL kept what was bound before, or read past the end.
- A program with a depth test raises when what it draws to has no depth. GL draws it untested.
- A second depth texture in `to=` raises, where it was ignored.
- A draw in a `ctx.scope(...)` puts the scope's framebuffer back when `ctx.fbo` is None or was released. It left the
  window's in use.
- `clear=` on a texture of integers gives it the numbers of the colour. What it held before was undefined.
- A constant given as an object, such as a pydantic model or a dataclass, counts in the build cache's key by its
  attributes' values. Its pickle counted, which may differ between processes, so every run rebuilt.
- Mistakes that passed silently are errors, in shaders and in Python: two stages of one name, an attribute that isn't
  just before its function, a struct member with no `;`, `#if` on an `[extern]`, a texture of the wrong kind, pixels of
  the wrong size or type, an offset that GL can't bind, anything released, and a size given by name.
- A driver's error names the .tlang line and none of the names that tlang makes, and old syntax says what to write now.
- What follows a `[buffer]`, `[varyings]` or `[extern]` declaration on its line is kept. It was dropped where the
  attribute has a line of its own.
- Two functions may share a line, and so may a function and the declaration after it, which was dropped with the
  function.
- A block that a macro declares is an error, where its kernel ran with nothing bound to it. The error for an array of
  blocks says what to do.
- A stage of a program that fails to compile raises `TlangCompileError` with its entry point and source, where it
  raised a `TlangLinkError` that named only the program. `TlangCompileError.stage` is the attribute's name, as
  `'compute'`, where it was `'ShaderStage.COMP'`.
- With `strict=False`, an entry point with a wrong `printf` no longer takes its module's other kernels with it.
- A compile error in `[glsl(...)]`, below a block declared over several lines, or with warnings before it, points at
  its own line.
- An `[include]` of a module that isn't there names its line and suggests a close name.
- An interface member may be `float[4] x` or `float x[2][2]`, and an `[extern]` default may be `16u` or `0xFF`. An
  infinite or NaN `[extern]` float is an error, where it made invalid GLSL.
- A block declared without a `layout`, a `binding` that is a named number, `uniform sampler2D a, b;` and a precision
  qualifier on a sampler work: such blocks shared binding 0, and the rest failed to link or to bind. Removing an
  unused `readonly layout(...) buffer` no longer leaves its `readonly` to the next declaration.
- A `const` or a block declared twice is reported wherever it is in its file, where one after the first function
  reached the driver. The alternatives of an `#if` are no longer duplicates of each other.
- `printf` works in a helper of an included module, which failed to build.
- Attributes work on the line their function starts on, above a function that returns an array, and with a comment
  between them; each was silently dropped. A missing `]`, an attribute with no function after it, an argument too many
  and an unknown shader stage are errors at their line.
- A .tlang file saved with a byte order mark keeps the attribute on its first line, one with a form feed keeps its
  attributes, and one that isn't UTF-8 is named.
- Two constants whose `repr` is the same but whose values differ, such as long numpy arrays, no longer share a cached
  build.
- A program that doesn't configure `logging` sees tlang's warnings and errors during a build. The build cache hid
  them, so with `strict=False` a failed kernel was silent.
- A module that fails while its interfaces or constants are resolved raises its own error, where a module that includes
  it made the build raise `KeyError`. A template error outside a function names its module and line, once, however many
  modules include it.
- A buffer, sampler or function that only a macro names is no longer stripped, which failed the build with an undefined
  variable. A macro that defines a function over several lines works, and an apostrophe in an `#error` no longer hides
  the rest of the file.
- A parameter or a local named like a struct constant is no longer read as that constant, and a local `const S s =
  S(...);` no longer replaces the members of every other `s`.
- `invalidate_bindings()` covers textures, images, counters and uniform blocks as well as buffers.
- A uniform given as a list, vector or array that was changed in place is sent again, and so is a sampler array's list
  of textures.
- A uniform value that doesn't fit raises every time, not only the first. So does a buffer that fails to bind, where
  the next dispatch ran without it.
- `dispatch_indirect()` takes a pinned buffer.
- `shaders.stdout`: `drain()`, `dropped` and `clear()` wait for the GPU, so `drain()` gives every line of the dispatches
  before it. `printf("100%%")` prints one percent sign, `drain()` and `stream()` don't give a line twice, and `stop()`
  says how many lines the rate limit withheld.
- `PinnedBuffer.write()` takes any array, such as a numpy one.
- An array of one sampler or uniform takes a tuple of one, as a longer array takes one per element. It took only the
  bare element, so an array sized by an `[extern]` needed another call where that is 1.
- Shaders compile where the driver takes no file name in a `#line`, as Mesa doesn't without
  `GL_ARB_shading_language_include`. tlang enables that extension, or else writes numbers and puts the names back in
  the driver's errors.
- A shader that uses `SUBGROUP_SIZE` where the driver has no subgroups is an error at its line.
- `shaders.layout('name')` raises where two modules declare a buffer differently in kernels of the same name. It gave
  the layout of one of them.
- `shaders.fx.kernels` raises a `KeyError` that names the modules which share a name. The error was about `kernels`.
- An array of atomic counters, `uniform atomic_uint hits[4];`, has the space of each, and all of it is bound. The next
  counter overlapped it, and only its first element counted.
- An array of images, `uniform writeonly image2D _out[3];`, has a unit for each and takes a tuple of textures, in a
  `Graph` too. Every element wrote to the first texture, or the tuple was refused.
- A `Graph` orders passes right on Mesa, which doesn't report every part of a buffer that a kernel uses. It put some
  side by side, with no barrier. On such a driver it counts whole buffers as used, so fewer passes overlap.
- A plain uniform is no array of one in errors and in `shaders.name_conflicts` on Mesa.
- `shaders.layout('name').dtype` raises a `TlangError` where the driver lists only part of a nested array of structs,
  not numpy's `ValueError`.
- `printf("done 50%\n")` fails the build and says to write `%%`. It built, and reading the line raised.
- `shaders.stdout` loses no other line to one that can't be formatted, and `stream()` goes on after its `sink` raises.
  It logs both. The thread ended, and nothing more was printed.
- A file of plain GLSL, with a `main` and no entry point, gets a warning that says to put `[compute(8)]` above it. It
  built with none, and had no kernel.
- Using the `[extern(precompile=[...])]` constant of an include raises an error that names both files and what to do.
  The driver said that the constant was undeclared.
- A module, kernel or program that Python can't reach by its name, as tlang has one of that name, fails the build and
  is named: a file `layout.tlang`, or a kernel `bind`. `shaders.layout` gave tlang's own, silently.
- A uniform or buffer with the name of an argument, such as `clear` or `barrier`, is warned of. Passed in the call, it
  is the argument.
- A name that starts with an underscore says how to reach it: `shaders['_util'].group`.
- A texel may be written after a comma, as in `_a[q] = x, _b[q] = y;`. It gave the driver's error.
- `_a[q] = _b[q] = v;` is an error that says to write two statements, as a write to a texel has no value.
- The hints about a wrong texel or index come with Mesa's messages too, not only with NVIDIA's.
- tlang works with PyOpenGL 4.0, where making a `Texture` raised `ctypes.ArgumentError`. It asks for a version of
  PyOpenGL that it was tested with, from 3.1.9 to 4.0.
- `Buffer.read_late()` keeps the parts of a buffer apart. Reads of different offsets in one frame gave each other's
  bytes, and reads of different sizes gave none.
- `texture.clear()` with a value that doesn't fit the format, such as a float for integers, raises a `TlangError`. It
  raised a `TypeError` of ctypes'.
- `Arena.release()` releases everything and then raises what went wrong. One failure left the rest unreleased.
- A `ShaderManager` that fails to build frees the programs it had linked, and a pipeline's vertex array is freed with
  its program.
- A `sampler2DShadow` given a texture that doesn't compare depths raises when it is bound. GL gave it anything.

## [1.3.26]

### Added
- Sampler arrays (`uniform sampler2D maps[4];`) get a texture unit per element, and take a tuple or list of
  that many textures in `bind()` and `bind_texture()`.
- `ShaderManager(dir=...)` takes a list of folders as well as one. Module names stay relative to their own
  folder, includes reach across folders, and a module name found in two folders raises.
- `Kernel.dispatch`, `dispatch_for` and `dispatch_indirect` take bindings as keyword arguments and pass
  them to `bind()` first, so a pass is one call: `kernel.dispatch_for(w, h, _input=tex)`.
- `[extern] S name;` for a plain struct `S` declared earlier in the module, filled from a mapping of
  its members (a config's `model_dump()`, a dataclass's `asdict()`), nested structs included.
  Member reads (`name.a.b`) are replaced by their literals at link time, so they size arrays.
- A `ShaderManager`'s modules are attributes: `shaders.optics` is a `ShaderGroup` of every module at and
  under that dotted prefix, with their kernels and pipelines as attributes (`shaders.optics.probe_find`),
  the next level as groups (`shaders.optics.probes`), `bind(**resources)` for all of them and a settable
  `default_barrier_bits` for all their kernels. A module with precompile axes is indexed by their values
  in declaration order: `shaders.cascade.reciprocal[3]` is that variant's group. `Shader.variants` is public.
- `Kernel.default_barrier_bits` is settable, for kernels whose later readers need more bits than the
  derived default.
- `[uniforms]` struct members may be images with their own `layout(...)` (format, binding) and memory
  qualifiers (`readonly`, `writeonly`, ...), emitted as loose uniforms; rejected in std140 blocks.
- `[shared(Type name)]` on a compute kernel declares work-group shared memory for that kernel only
  (a struct type reads as `name.member`), replacing raw `[glsl(shared ...)]`.
- A buffer can be declared from a plain struct that ends in a runtime-sized array: write
  `struct Segments { uint count; uvec4 items[]; };` with the other structs, then
  `[buffer] Segments segments;`. GLSL allows such an array only in a block, so at link time tlang
  drops the struct and emits `layout(std430) buffer segments__blk { uint count; uvec4 items[]; }
  segments;`. Code reads `segments.count`, Python binds `segments`, and one struct can back several
  buffers (`[buffer] Segments kept;`). Line numbers are kept.
- `Kernel.bind(**resources)` / `Pipeline.bind(**resources)` take textures, images, atomic
  counters and uniform values as well as buffers. Each name the artifact uses is routed to
  `bind_texture`/`bind_image`/`bind_counter`/`set_uniform`; names it doesn't use (a sibling
  kernel's texture, a uniform the compiler optimized out) are ignored, so one dict serves
  every kernel. The per-kind methods stay strict, a required SSBO missing still raises at
  `bind()`, and a required texture/image never bound still raises at dispatch/render.
  Every routed value (and every `buffer_source` value for a buffer block) is checked against
  the declared kind; a mismatch raises `TlangBindingError` naming the artifact, the name, its
  kind and GLSL type, and the value's type, before anything is bound.
- `Kernel.resource_declarations` / `Pipeline.resource_declarations`: name -> (kind, GLSL type)
  for everything `bind()` routes, limited to what the linked artifact keeps.
- `ShaderManager.name_conflicts`, plus one warning per name at build time: resource names that
  artifacts of one tree use with different kinds (buffer block, sampler, image, atomic counter,
  uniform) or GLSL types (`float` vs `vec2`, `sampler2D` vs `image2D`). Optimized-out
  declarations are not counted.
- `tlang.runtime.kernel.IMAGE_WRITE_BARRIER_BITS` and `tlang.compiler.binding_registry.context_limit`.
- `tlang.invalidate_bindings(ctx=None)`: tell tlang that code outside it wrote GL's SSBO
  binding table or resized a bound buffer, so every kernel rewrites its bindings.
- `BufferPool.persistent_names()` returns the persistent buffers' names in registration
  order, without pinned buffers or tagged temporaries.
- `printf(...)` from inside shader code, streaming to the shader's stdout. The format
  string never reaches GLSL — tlang lifts it out at build time, so a specifier/argument
  mismatch fails the *build*, and each argument is cast at the call site per its
  specifier rather than dispatched through overload resolution. Output leads with the
  call site (`physics/dynamics.tlang:42`). `sm.stdout.stream(sink=print)` polls a pinned
  buffer from a thread that makes no GL calls, so it never stalls the pipeline; drops are
  counted, never silent. `debug=False` (the default) is completely inert — no buffer, no
  binding slot — so calls can be left in permanently.
- `[extern] int BLOCK_SIZE;` declares a host-supplied constant, emitted as
  `const int BLOCK_SIZE = 256;`. Unlike `#define X {{ X }}`, a missing value is an error
  naming the constant and what to add to `constants=`, a wrong type is caught before the
  driver, and a module can be asked what it requires. `{{ }}` is unchanged.
- `[extern(precompile=[...])]` compiles one artifact per listed value, selected with
  `shader.get_kernel(name, const=value)`. Measured 1.57x on a real dispatch by letting
  the compiler fold a branch a uniform cannot. A module declaring an axis has no generic
  build; multiple axes build the cross product.
- `[buffer] vec2 ptcPositions[];` declares a single-member SSBO block and binds by the
  name written — GLSL forbids a block sharing its member's name, so tlang synthesises the
  block name and hides it. The struct form covers multi-member blocks; raw GLSL is
  unchanged.
- A `[buffer]` member (shorthand or struct form) now accepts GLSL memory qualifiers —
  `readonly`, `writeonly`, `coherent`, `volatile`, `restrict` — emitted on the member,
  handle unchanged. Placing one on a `[uniforms]`/`[varyings]` member, or an interpolation/
  auxiliary qualifier (`flat`, `smooth`, `noperspective`, `centroid`, `sample`, `patch`) on
  a `[buffer]` member, is now a build-time error naming the member, the qualifier and the
  source line, rather than a driver compile failure at a generated line.
- Texture units, image units and atomic counters are now allocated and bound by name, the
  way SSBO and UBO blocks already were. Without this every sampler in an artifact defaults
  to unit 0 and silently collides. `bind_texture`/`bind_image`/`bind_counter` mirror
  `bind_ssbo`.
- Pinned (persistently mapped) buffers via `BufferPool.alloc_pinned`, for CPU access
  without `glBufferSubData` — 9.8x on writes here. Fencing is the API's job, not the
  caller's.
- `Kernel.local_size` and `dispatch_for(n)` derive the work-group count from the linked
  program, so a Python-side block size cannot drift from the shader's.
- Tagged allocation in `BufferPool`, which is now a `Mapping[str, Buffer]`, plus a buffer
  source on `ShaderManager`/`Shader`/`Kernel` so `kernel.bind()` takes no arguments.
- Duplicate top-level declarations across a module's `[include]` closure are a located
  diagnostic naming both sites, instead of a driver redefinition error. Real GLSL
  overloads do not trigger it.
- `Shader.ok`/`.failures`, `ShaderManager.failures`, and `__version__`/`build_info()`.

### Changed
- `Kernel.default_barrier_bits` adds `SHADER_IMAGE_ACCESS | TEXTURE_FETCH | TEXTURE_UPDATE |
  FRAMEBUFFER` barrier bits when the artifact uses an image uniform, the way a used atomic
  counter adds `ATOMIC_COUNTER_BARRIER_BIT`. Image-writing dispatches no longer need an
  explicit `barrier_bits=0x28`; an explicit value still wins.
- `[link(...)]` helpers are emitted in dependency order (callees first, source order breaking
  ties) instead of the order the attributes were written in. `[link]` stays non-transitive: a
  linked helper calling an unlinked one is the "never emitted" diagnostic, which now names the
  linked helper making the call.
- `ShaderManager` isolates every build stage per module, not only compile/link: an error while
  a module is parsed, a missing/circular include, a missing `{{ CONSTANT }}`, and (under
  `strict=True`) a cross-module interface conflict or duplicate declaration fail only that
  module and the modules that `[include]` it, which fail with a `TlangDependencyError` naming
  the include. `strict=False` logs and collects them in `failures` and builds the rest;
  `strict=True` builds the rest and raises once, re-raising the sole cause unchanged when the
  other failures are only its dependents.
- GL limits missing from moderngl's `ctx.info` (`GL_MAX_IMAGE_UNITS`,
  `GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS`, some per-stage counts) are queried from GL directly;
  a limit the context genuinely lacks warns once per context instead of once per artifact. The
  build-cache key includes the resolved values, so existing cache entries are rebuilt once.
- SSBO binding indices are derived from a block name's usage rank, so one name sits on one
  index in every artifact (an explicit `binding = N` is still honoured). Dispatch writes only
  the indices GL does not already hold, and a buffer released through tlang invalidates the
  fast path.
- `[resourceblock(...)]` is now `[glsl(...)]` — it means "stop preprocessing, this is raw
  GLSL". `resourceblock` remains as an alias, so no shader needs editing.
- A declaration may share its attribute's line: `[varyings] struct VertexOut { ... };`.
- `kernel.bindings` now means "blocks reachable from this kernel's `main()`" rather than
  "blocks reachable from anything `[include]`d", because dead functions are eliminated
  before dead blocks. Artifacts shrank ~37% in a real consumer.
- Bindings are per-kernel state re-asserted at dispatch, making cross-wiring between
  kernels structurally impossible; dispatching with a required block unbound now raises.
- `ShaderManager` builds every module in isolation and raises once naming every failure,
  and `get_shader()` returns `None` for a module that did not fully compile.
- Generated GLSL is no longer retained after a successful build (`keep_sources=False` by
  default) — 294 KB to 0 on a 13-module tree. A failed entry point's source is always kept.
- `moderngl>=5.12` (writable `.binding` and sampler `.value`), and `numpy` is now required.
- `GL_NV_gpu_shader5` added to the `int64` extension group — it is what actually enables
  64-bit atomics on NVIDIA.

### Fixed
- Integer images (`uimage*`, `iimage*`) now get their own image unit. moderngl's `Uniform.value`
  setter doesn't handle their GL types and left them at unit 0, so a kernel writing an integer image
  alongside any other image wrote neither, with no GL error. tlang now sets their units with
  `glProgramUniform1i`, the call GL specifies for every opaque type.
- `[glsl(...)]`/`[resourceblock(...)]` text was split into attribute arguments, so legal GLSL
  such as `layout(rgba16f, binding=0) uniform writeonly image2D t;` failed with
  `unknown argument 'binding'`. The text is now raw; an explicit image/sampler `binding = N`
  in it is honoured and tlang allocates the other units around it.
- `ShaderManager(strict=False)` raised on a module whose attribute processing failed instead of
  collecting it in `failures` and building the rest.
- `[link('caller'), link('callee')]` emitted `caller` first, so the driver failed with
  "undefined variable" for `callee`.
- A GL error left pending by an earlier, unrelated call (e.g. `ctx.screen.read(components=3)`)
  made tlang's next raw PyOpenGL call raise it -- `Kernel.local_size`/`dispatch_for`,
  atomic-counter binds, pinned-buffer mapping/fences, program-interface queries. tlang now
  clears such errors (logging a warning once per error code) and raises only its own.
- `GL_MAX_IMAGE_UNITS not reported ... falling back to 8` and the same for
  `GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS` were logged once per module on contexts that do
  report both: the values were read only from moderngl's `ctx.info`, which lacks them.
- An error raised while parsing a `[varyings]`/`[uniforms]`/`[buffer]` struct or the
  `[buffer]` single-declarator shorthand, when the attribute and its declaration sit on
  separate physical lines, pointed at the wrong line — off by the declaration's offset
  into the file, since the parser works on a line-1-relative rejoin of the source and the
  error path (unlike the success path) never rebased it back.
- A `(` or `)` in an attribute's argument list — a comment containing prose, typically —
  could hang the preprocessor indefinitely. `ATTR_PATTERN`'s recursion was ambiguous, so a
  failed match enumerated an exponential space: 16 characters before a lone `(` took 5.3s,
  18 took over 10. Now linear, and every attribute scan is time-bounded.
- Calling a module-scope helper that was never emitted produced a raw GLSL "undefined
  variable" at a generated line number. It now names the helper, the caller, and the
  attribute needed — and detects a `[link]` attached to the helper instead of its caller.

## [0.x] Struct-based resource declarations

### Added
- Struct-based resource declarations: `[varyings]`, `[uniforms]`/`[uniforms(std140)]`,
  and `[buffer(std430|std140)]` declare a resource once, as a
  `struct Name { ... };`, instead of hand-written raw GLSL duplicated across stages.
  `[uses(Name, dir='in'|'out')]` ties a stage function to a declared `[varyings]`
  interface; because both stages reference the same declaration, `layout(location = N)`
  is derived from member order and matches on both sides by construction. `[buffer]`
  and `[uniforms]` desugar to ordinary module-scope GLSL at attach time, so DCE and
  binding allocation see exactly the text a raw declaration would have produced;
  `[varyings]` emits nothing until a `[uses(...)]` reference brings it into a stage.
  Geometry and tessellation stages array their per-vertex `[uses(dir='in')]` interface
  (and tess-control's `dir='out'`) automatically. `[varyings(locations=false)]` opts a
  declaration out of explicit locations, for member types `location_span` can't
  measure (a user struct, or an array sized by anything but an integer literal).
  `[glsl(...)]` (formerly `[resourceblock]`) remains the escape hatch for anything the
  struct form doesn't cover; raw GLSL declarations keep working without modification.
- `tlang.frontend.interface_registry`: GL-free struct parsing, GLSL emission, and
  location-span computation for the declarations above (`InterfaceDecl`,
  `InterfaceMember`, `InterfaceKind`, `InterfaceTable`, `location_span`,
  `member_locations`, `emit_glsl`), all importable from `tlang`.
- Cross-stage interface validation: an unresolved `[uses(...)]` name, a `[uses(...)]`
  naming a non-`varyings` interface, two `[uses(...)]` for the same direction on one
  function, a compute stage referencing an interface, a location-span that can't be
  measured, and two program stages whose interfaces differ by name or by declared
  members are all located, named diagnostics raised before the driver is asked to
  link — replacing an unlocated `GLSL Linker failed` for the mismatch case.
- `BindingRegistry` now allocates and tracks UBO bindings (`[uniforms(std140)]`) in a
  pool separate from SSBO bindings, respecting `GL_MAX_UNIFORM_BUFFER_BINDINGS` and the
  per-stage `GL_MAX_*_UNIFORM_BLOCKS` limit; dead UBO blocks are stripped by the same
  liveness pass as SSBOs. `kernel.bindings`/`pipeline.bindings` continue to report SSBO
  blocks only, unchanged.
- `Shader.interfaces` (`Mapping[str, InterfaceDecl]`): every `[varyings]`/`[uniforms]`/
  `[buffer]` interface visible to a module, keyed by name, for reflection.
- `Kernel`/`Pipeline` gain `bind_ubo`, `bind_ubos` and `uniform_blocks`, the
  uniform-block counterparts of `bind_ssbo`/`bind_ssbos`/`bindings`, so a
  `[uniforms(std140)]` block is bound by name rather than through moderngl's raw
  reflection. An unknown block name raises a located `TlangBindingError`.
- `src/tlang/py.typed` marker (PEP 561) so downstream type checkers pick up
  tlang's type annotations; verified it is included in a built wheel via
  `[tool.setuptools.package-data]`.
- `license`, `classifiers`, `keywords`, and `[project.urls]`
  (Homepage/Repository/Issues) in `pyproject.toml`.
- `[project.optional-dependencies]` `dev` extra (`pytest`, `build`, `twine`)
  for contributor tooling, separate from runtime dependencies.
- `[tool.pytest.ini_options]` with `testpaths = ["tests"]` and a registered
  `gl` marker for tests that require a live OpenGL context.
- `plugins/tlang/skills/tlang/`: the bundled agent skill, restructured into an entry point plus
  `references/` for resources, runtime, errors and complete worked patterns. Every
  shader snippet in it is built against a real GL context; every quoted diagnostic is
  a message actually produced by the compiler.
- Claude Code plugin packaging: `.claude-plugin/marketplace.json` at the repo root
  (the repo is its own marketplace) and the plugin itself under `plugins/tlang/`,
  matching the layout Anthropic's own marketplace uses. Install with
  `/plugin install tlang@priyangkarghosh/tlang`. Both manifests pass
  `claude plugin validate --strict`. Nothing plugin-related reaches the PyPI wheel,
  since package discovery is scoped to `src/`.
- `editors/vscode-tlang/`: a VS Code extension giving `.tlang` files real syntax
  highlighting — attributes and their arguments, `#name<...>` directives, `{{ ... }}`
  templating, and embedded GLSL types/builtins. The GLSL grammar is embedded rather
  than included from another extension, so highlighting cannot silently degrade to
  nothing when that extension is absent.

### Changed
- Normalized the package version from the PEP 440-invalid `1.03.26` (which
  silently normalizes to `1.3.26`, causing the declared version and the
  built artifact to disagree) to the explicit, valid `1.3.26`.
- Corrected `requires-python` from `>=3.9` to `>=3.10`: the source uses
  `match`/`case` statements (`shader.py`, `shader_processor.py`) and
  `@dataclass(slots=True)` (`attribute.py`, `shader_source_line.py`,
  `errors.py`), both introduced in Python 3.10.
- Rewrote `requirements.txt` from a full `pip freeze` of a dev environment
  (mixing runtime deps with publishing/build tooling such as twine,
  keyring, rich, docutils) into a thin, commented file that installs the
  package in editable mode with the `dev` extra; the actual runtime
  dependency list continues to live in `pyproject.toml`.
- `license` now declared via the repository's MIT `LICENSE` file instead
  of being unset.
- Split `src/tlang/` into subpackages: `frontend/` (.tlang text to IR), `compiler/`
  (IR to GLSL to linked GL objects) and `runtime/` (GL wrappers used at run time),
  with `errors`/`shader_stages`/`shader_source_line`/`shader_utils` remaining as
  shared leaves. Dependencies run one way, `compiler -> frontend -> leaves`, and
  `runtime` imports only `errors`. The public API is unchanged: everything is still
  re-exported from `tlang/__init__.py`, so `from tlang import ShaderManager` and every
  other documented import keeps working. Code importing private module paths directly
  (`tlang.binding_registry`) must now use `tlang.compiler.binding_registry`.

### Fixed
- A malformed `[attr(...)]` block (unbalanced parentheses, or text that is not
  `name`/`name(args)`) produced an empty attribute list silently, so a shader whose
  `[shader(...)]` was mistyped built "successfully" with no kernels even under
  `strict=True`. It now raises a located `TlangSyntaxError` naming the offending block,
  and honours `strict=False` by logging instead.
- `BindingRegistry._patch_bindings` scanned raw source while allocation scanned masked
  source, so a `layout(...) buffer|uniform` declaration inside a comment reached the
  patcher with no assigned binding and raised `KeyError`, surfacing as a misleading
  `TlangCompileError` naming a block that exists only in a comment. Such matches are now
  left untouched.
- `Diagnostics.fail` accepts the error type to raise, so a parse-level problem reports as
  `TlangSyntaxError` rather than `TlangAttributeError`.
- `BufferPool.temp`/`frame` annotate their `@contextmanager` return as `Generator`
  rather than the deprecated `Iterator` form.
- `parse_resourceblock` types its direction keys as `Direction` instead of `str`,
  matching what `StageConfig.set_layout` accepts.
- `requirements.txt` was UTF-16 encoded with a BOM, which broke or
  misparsed `pip install -r requirements.txt` on many setups; it is now
  plain UTF-8 with LF line endings.
- Shader directory resolution in `ShaderManager.__init__` now uses the
  path computed relative to the calling file instead of discarding it.
- Per-module SSBO binding reservations in `BindingRegistry.inject_bindings`
  are now preserved across modules, preventing binding collisions.

### Removed
- Deleted a runaway, self-nested `build/lib/build/lib/...` directory chain
  and the stale `src/tlang.egg-info/`, both untracked build artifacts left
  over from repeated local builds. `dist/` (published artifacts) was left
  untouched.

### Known Issues
- Interface matching compares declared text, not types — tlang has no type system.
  A member type outside GLSL's builtin set cannot be auto-located; use
  `[varyings(locations=false)]`.
- One interface per direction per stage. There is no GLSL interface-block emission
  form yet; declarations emit flat `in`/`out`.
- Dead-code elimination does not yet consult structured declarations; liveness is
  still a textual identifier scan.
