# Errors

Every error of tlang's is a `TlangError`, and says where it is: `demo:12: ...` is line 12 of `demo.tlang`. Most say what
to do, so read all of the message. This page has those that need more.

| Error | What went wrong |
|---|---|
| `TlangSyntaxError` | a malformed attribute or declaration |
| `TlangAttributeError` | an attribute, program, varyings struct or `[extern]` that doesn't fit |
| `TlangDependencyError` | a folder, an `[include]` or a `{{ CONSTANT }}` that isn't there |
| `TlangBindingError` | something bound that is missing, unknown or of the wrong kind, or too many of them |
| `TlangCompileError` | the driver refused a stage. It has `.stage`, `.entry_point` and `.source`, the GLSL it got |
| `TlangLinkError` | the stages of a program don't fit together |
| `TlangBuildError` | several modules failed. It has `.failures`, each one's errors |

With `ShaderManager(..., strict=False)` a module that fails is logged and left out: see `shaders.failures`.

## Building

| Message | Do |
|---|---|
| `Unknown attribute 'uniforms'`, or `'layout'` | write plain GLSL: `uniform int count;` |
| `[in(X)]: no interface named 'X' is declared or included` | check the name, or `[include]` the file that declares it |
| `interface 'X' member '...' has no measurable location span` | `[varyings(locations=false)]` |
| `function 'fs' has stage 'fragment' but is not referenced by any [program(...)]` | a warning. Name it in one, or delete it |
| `vertex='quad' is ambiguous, as there is one at a:2 and b:2` | two includes have a stage of that name. Rename one |
| `'f(float)' is defined twice: at a:2 and at b:2` | rename one: an entry point calls both |
| `'dust' includes 'effect' but doesn't define 'shown', which 'paint' needs` | define the `[abstract]` function in `dust`, as the message writes it |
| `'vec3 shown(vec4 v)' isn't the 'vec4 shown(vec4 before)' that effect:1 declares` | the same return type, parameter types and `out`s |
| `'paint' needs 'shown', which is [abstract]` | move the program or kernel to a file that includes this one and defines `shown` |
| `[abstract]: expected a function with no body` | end the declaration with a `;`. Its body goes in the files that include it |
| `'mix' is used instead of GLSL's own function` | a warning. Rename yours unless that's meant |
| `[extern] int SIZE is required but 'SIZE' was not supplied` | `ShaderManager('shaders', {'SIZE': 64})` |
| `[include(lib)] failed to build, so 'demo' cannot either` | fix `lib` |
| `[extern] enum 'E': Python can't tell the number of 'E.B'. Make it a number, or an earlier value of its own` | `B = A + 1` and `1 << 2` aren't read: write the number |
| `[extern] struct 'S': 'float w[N * 2]': Python can't tell the size [N * 2]` | a number, a `{{ N }}`, an `[extern] int` or `const int N = 4;`. `w[]` belongs to the buffer |
| `[extern] struct 'S': 'sampler2D t': numpy has no type for a 'sampler2D'` | leave it out of the struct |
| `[extern] enum E: only a constant takes precompile=[...]` | drop `precompile` |
| `[extern]: expected 'Type NAME;', 'enum Name { ... };' or 'struct Name { ... };' after it` | name the struct, on the attribute's line or the next |
| `[extern] Optics optics: 'optics.trace.relax' is missing: the Trace given has no attribute 'relax'` | give every member, by key or attribute |
| `'Profile.RADAIL': enum 'Profile' has no value 'RADAIL'. Its values are ...` | use one of them |
| `enum 'Profile' has the name of a struct at lib:1, so rename one` | an enum shares a name with what its file sees |
| `an #if can't see 'Profile.AIR', as an enum's values aren't macros` | use an `if`, or a `#define` of the number |
| `'S(q=...)': struct 'S' has no member 'q'. Its members are ...` | name one of them. `S(x = y)` names a member |
| `S(...): 'c' isn't given, and has no default` | give it, or a default in the struct: `int c = 0;` |
| `S(...): a positional argument can't follow a named one` | put those by position first |
| `'mode' has no value here: it is precompiled at lib:1` | an include's `[extern(precompile=...)]` has values in its own variants only. Move the line to the file that includes it, or pass the value to a function |
| `'main' is not an entry point, so this file has nothing to run` | a warning, for plain GLSL. `[compute(8)]` above `main` replaces `layout(local_size_x = 8) in;` |
| `module 'layout' can't be reached, as shaders.layout is tlang's own` | rename the file, folder, kernel or program |
| `shaders.failures is tlang's own, so get kernel 'failures' with shaders.demo.failures` | a warning. Do that |
| `'clear' of demo:draw is also an argument of rasterize()` | a warning. Set it with `bind(clear=...)`, or rename it |
| `takes '_tex' when a draw is prepared, not after` | a prepared draw keeps its textures and buffers: prepare another with that one |
| `can't prepare a draw with the Double '_tex'` | prepare one with its `now` and one with its `last` |
| `has a prepared draw with a resource that was released` | prepare another after making the new texture or buffer |
| `'_util' starts with an underscore: get it with shaders['_util'].group` | that |
| `Template syntax error while rendering 'demo'` | put a space in `{{` if it is GLSL's, as in `mat2({ {1, 0}, {0, 1} })` |
| `tlang didn't find block 'X'` | write the block out: a macro can't declare one |
| `compute stage references 17 SSBO blocks [...] but the driver allows only 16` | use fewer in one kernel: split it, or join buffers |
| `binding 10 on ... exceeds the driver's binding-index ceiling` | a lower `binding =`, or none |
| `unable to find compatible overloaded function "atomicCompSwap(uint64_t, u64vec2)"` | `[extend(int64)]` |
| `this driver has no subgroups, so there is no SUBGROUP_SIZE` | an `[extern] int` of your own |
| `undefined variable "x"` for a function's name | a function can't be called at the top of a file, as in `float x = f();` |

`AttributeError: no 'cs_go', as module 'demo' failed to build` is `strict=False` with an error in `demo`.

`AttributeError: 'demo' is precompiled for each value of its constants (mode in [1, 2]): pick one` wants
`shaders.demo[1].cs_go`.

## Reading from Python

What `shaders.enum()`, `constant()`, `struct()` and a packer raise. The first two are `TlangAttributeError`s at the
line of the declaration, and the next four `KeyError`s. A packer's are a `TypeError`, as any call's, and
`TlangError`s.

| Message | Do |
|---|---|
| `enum 'Shape' isn't an [extern], so Python can't read it: write '[extern] enum Shape { ... };'` | that |
| `constant 'LANES' isn't an [extern], so Python can't read it: declare it as one, such as '[extern] int LANES = 4;'` | that |
| `'a' and 'b' declare enum 'Held' differently: get it from one of them, as in shaders.a.enum('Held')` | that, or make them the same |
| `no [extern] enum 'Hld' under 'toaster'. Did you mean 'Held'?` | check the name, and the group it's asked of |
| `no [extern] struct 'Cell', as module 'grid' failed to build` | `strict=False` with an error in `grid`: fix it |
| `'mode' is precompiled for each of [1, 2]: pick one, as in shaders.grid[1].constant('mode')` | that |
| `Cell.pack_into() missing 1 required keyword-only argument: 'held'` | give every member, by its name in the shader |
| `Cell.pack_into: 'weights' (float[4]) takes 4 scalars, not 3` | give a vector, matrix or array as its scalars |
| `Cell.pack_into: 'many' has no item 1` | give an array of structs as a sequence of mappings, one per item |

## Texels

| Message | Do |
|---|---|
| `'_out' is an image, whose texels can't be changed in place` | read it, then write it with `=`, or use `imageAtomicAdd` |
| `a write to a texel of '_b' has no value for another to take` | not `_a[q] = _b[q] = v;` but a statement for each |
| `'_out' is an image, which takes a whole texel at a time` | build the `vec4`, then write it |
| `'tex' is a sampler2D parameter, which can't be written` | write the uniform by its own name |
| `'_maps' is a sampler2D array, which can't be written` | declare an `image2D` |

## Running

| Message | Do |
|---|---|
| `'blur' was given '_scnee', which no shader mentions` | check the name |
| `Kernel 'cs_go' dispatched with nothing bound for: B, gain` | bind them, or give `gain` a default in the GLSL |
| `runs at most 65535 work groups in x on this driver, not 100000` | larger groups, `[compute(64)]`, or a second axis |
| `can't bind 'Frame' at 16 of a buffer: a uniform block starts at a multiple of 256` | an offset of that multiple |
| `can't bind 16 bytes as 'Frame': the block has 32` | a larger buffer: `shaders.layout('Frame').size()` |
| `atomic counter 'hits' unbound` | `kernel.bind(hits=buffer)` |
| `bind() got Buffer for 'gain', which this artifact declares as a uniform (float)` | two shaders use one name for different things: rename one |
| `no texture format 'rgb8'` | GLSL's names: `rgba8`, `rg16f`, `r32ui` |
| `has a depth test, and what it draws to has no depth` | add a depth texture: `to=[colour, tlang.Texture(size, 'depth')]`. For the screen, make the window with a depth buffer |
| `a draw has one depth texture, and to= has 2` | leave one in `to=` |
| `was given another program's vertex array` | `ctx.vertex_array(pipeline.mglo, ...)`, one for each pipeline |
| `a pipeline draws to Textures or the screen` | `to=` a `tlang.Texture`, not moderngl's |
| `the graph's Doubles were swapped or filled since they were added` | `graph.swap(double)`, and don't swap it yourself |
| `kernel 'k' is in the graph 2 times, and not each gives the uniform 'x'` | give `x` in both dispatches |
| `bind() got a <Texture depth 8x8> for '_shadow', a sampler2DShadow` | make it with `compare='less_equal'` |
| `kernel 'blur' was released` | its `ShaderManager` or that one's `Arena` was: build another |
| `a graph can copy a tlang Buffer or Texture, not ...` | do it in `graph.call(function, reads=[...], writes=[...])` |
| `a graph can't copy ... to ...: both must be textures, or both buffers` | copy like to like |
| `can't be copied onto itself` | copy between parts that don't overlap, or by way of another buffer |
| `has several atomic counters at binding 0, and 'misses' was given another buffer or offset` | give all of them one buffer |
| `launch() takes uniforms, and '_scene' is a ...` | `graph.bind(_scene=...)` |

**`Cleared GL error(s) GL_INVALID_OPERATION left pending by an earlier GL call`** is a warning about a GL call that the
program made before tlang's. Look for it with `ctx.error` after each.

## printf

| Message | Do |
|---|---|
| `printf format '...' has 3 specifier(s) but 2 argument(s) were passed` | one value for each `%` |
| `requires a string literal as its first argument` | `printf("x %d", x)`: GLSL has no strings |
| `uses unsupported specifier '%s'` | `%d`, `%u`, `%f`, `%x` or `%%` |
| `has a '%' with no specifier after it` | `%%` prints a percent sign |
