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
| `'mix' is used instead of GLSL's own function` | a warning. Rename yours unless that's meant |
| `[extern] int SIZE is required but 'SIZE' was not supplied` | `ShaderManager('shaders', {'SIZE': 64})` |
| `[include(lib)] failed to build, so 'demo' cannot either` | fix `lib` |
| `enum 'Held' isn't an [extern], so Python can't read it` | write `[extern]` before it |
| `'a' and 'b' declare enum 'Held' differently` | read it from one module: `shaders.a.enum('Held')` |
| `[extern] enum 'E': Python can't tell the number of 'E.A'` | make the value a number |
| `[extern] struct 'S': 'float w[N]': Python can't tell the size [N]` | size it by a number, or a const that is one |
| `'Profile.RADAIL': enum 'Profile' has no value 'RADAIL'. Its values are ...` | use one of them |
| `enum 'Profile' has the name of a struct at lib:1, so rename one` | an enum shares a name with what its file sees |
| `an #if can't see 'Profile.AIR', as an enum's values aren't macros` | use an `if`, or a `#define` of the number |
| `'S(q=...)': struct 'S' has no member 'q'. Its members are ...` | name one of them. `S(x = y)` names a member |
| `S(...): 'c' isn't given, and has no default` | give it, or a default in the struct: `int c = 0;` |
| `S(...): a positional argument can't follow a named one` | put those by position first |
| `Template syntax error while rendering 'demo'` | put a space in `{{` if it is GLSL's, as in `mat2({ {1, 0}, {0, 1} })` |
| `tlang didn't find block 'X'` | write the block out: a macro can't declare one |
| `compute stage references 17 SSBO blocks [...] but the driver allows only 16` | use fewer in one kernel: split it, or join buffers |
| `binding 10 on ... exceeds the driver's binding-index ceiling` | a lower `binding =`, or none |
| `unable to find compatible overloaded function "atomicCompSwap(uint64_t, u64vec2)"` | `[extend(int64)]` |
| `undefined variable "x"` for a function's name | a function can't be called at the top of a file, as in `float x = f();` |

`AttributeError: no 'cs_go', as module 'demo' failed to build` is `strict=False` with an error in `demo`.

`AttributeError: 'demo' is precompiled for each value of its constants (mode in [1, 2]): pick one` wants
`shaders.demo[1].cs_go`.

## Texels

| Message | Do |
|---|---|
| `'_out' is an image, whose texels can't be changed in place` | read it, then write it with `=`, or use `imageAtomicAdd` |
| `'_out' is an image, which takes a whole texel at a time` | build the `vec4`, then write it |
| `'tex' is a sampler2D parameter, which can't be written` | write the uniform by its own name |
| `'_maps' is a sampler2D array, which can't be written` | declare an `image2D` |

## Running

| Message | Do |
|---|---|
| `'blur' was given '_scnee', which no shader mentions` | check the name |
| `Kernel 'cs_go' dispatched with nothing bound for: B, gain` | bind them, or give `gain` a default in the GLSL |
| `atomic counter 'hits' unbound` | `kernel.bind(hits=buffer)` |
| `bind() got Buffer for 'gain', which this artifact declares as a uniform (float)` | two shaders use one name for different things: rename one |
| `no texture format 'rgb8'` | GLSL's names: `rgba8`, `rg16f`, `r32ui` |
| `a pipeline draws to Textures or the screen` | `to=` a `tlang.Texture`, not moderngl's |
| `the graph's Doubles were swapped or filled since they were added` | `graph.swap(double)`, and don't swap it yourself |
| `kernel 'k' is in the graph 2 times, and not each gives the uniform 'x'` | give `x` in both dispatches |
| `launch() takes uniforms, and '_scene' is a ...` | `graph.bind(_scene=...)` |

**`Cleared GL error(s) GL_INVALID_OPERATION left pending by an earlier GL call`** is a warning about a GL call that the
program made before tlang's. Look for it with `ctx.error` after each.

## printf

| Message | Do |
|---|---|
| `printf format '...' has 3 specifier(s) but 2 argument(s) were passed` | one value for each `%` |
| `requires a string literal as its first argument` | `printf("x %d", x)`: GLSL has no strings |
| `uses unsupported specifier '%s'` | `%d`, `%u`, `%f`, `%x` or `%%` |
