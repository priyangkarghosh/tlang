# tlang

tlang is a GLSL preprocessor for Python and ModernGL. A `.tlang` file is GLSL plus attributes in
`[...]`, so one file holds every stage of a pipeline. tlang assigns the bindings, and you bind
everything by name.

```glsl
// shaders/post.tlang
[uniforms]
struct Frame {
    sampler2D _scene;
    layout(rgba16f) writeonly image2D _screen;
    float exposure;
};

[shader('compute'), numthreads(8, 8, 1)]
void tonemap() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    vec3 color = texelFetch(_scene, at, 0).rgb;
    imageStore(_screen, at, vec4(1.0 - exp(-color * exposure), 1.0));
}

[varyings]
struct Corner { vec2 uv; };

[program('present', vert='vs_present', frag='fs_present')]

[shader('vertex')]
[uses(Corner, dir='out')]
void vs_present() {
    uv = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}

[shader('fragment')]
[uses(Corner, dir='in')]
[glsl(out vec4 color;)]
void fs_present() {
    color = texture(_scene, uv);
}
```

```python
import moderngl as mgl
from tlang import ShaderManager

ctx = mgl.create_context(require=460, standalone=True)  # or your window's
shaders = ShaderManager(ctx=ctx, version='460 core', dir='shaders')

post = shaders.get_shader('post')
tonemap = post.get_kernel('tonemap')
present = post.get_pipeline('present')

scene = ctx.texture((1280, 720), 4, dtype='f2')
screen = ctx.texture((1280, 720), 4, dtype='f2')
triangle = ctx.vertex_array(present.mglo, [])

tonemap.dispatch_for(1280, 720, _scene=scene, _screen=screen, exposure=1.5)
present.bind(_scene=screen)
present.render(triangle, mgl.TRIANGLES, vertices=3)
```

For a frame of many passes, a `Graph` lays them out once. It places the barriers and runs the frame
with a fraction of the CPU time:

```python
from tlang import Graph

def draw():
    present.bind(_scene=screen)
    present.render(triangle, mgl.TRIANGLES, vertices=3)

frame = Graph(ctx)
frame.dispatch_for(tonemap, 1280, 720, _scene=scene, _screen=screen)
frame.call(draw, reads=[screen])

frame.launch(exposure=1.5)  # every frame
```

## Features

- **One file per pipeline.** Vertex, fragment, geometry, tessellation and compute stages share code
  and declarations. Each is compiled on its own.
- **Bind by name.** `bind()` takes buffers, textures, images and uniforms. Names a shader doesn't use
  are ignored, so one dict can serve them all.
- **No binding numbers.** Each kernel gets bindings for only what it uses. Pin one with
  `layout(binding = N)` if you need to.
- **Modules.** `[include(other)]` takes in another file, and what you call of it is all you get.
- **Constants from Python.** `[extern] int SIZE;` is set by `ShaderManager(constants=...)`.
  `[extern(precompile=[...])]` builds a variant for each value.
- **printf.** `printf("depth %f\n", d)` in a shader prints from Python when built with `debug=True`,
  and costs nothing otherwise.
- **Errors that point at your source.** The driver's messages name the line of your `.tlang` file.
- **Fast startup.** Builds are cached on disk.

## Install

```bash
pip install git+https://github.com/priyangkarghosh/tlang.git
```

tlang needs Python 3.13+, moderngl 5.12+ and OpenGL 4.3+. It builds shaders inside your program, so
it has no command line and writes no GLSL files.

## Documentation

| Document | Contents |
|---|---|
| [docs/usage.md](docs/usage.md) | The guide |
| [docs/attribute-reference.md](docs/attribute-reference.md) | Every attribute |
| [docs/architecture.md](docs/architecture.md) | How it works, for contributors |
| [plugins/tlang/skills/tlang/](plugins/tlang/skills/tlang/) | A skill that teaches coding agents tlang |
| [editors/vscode-tlang/](editors/vscode-tlang/) | Syntax highlighting for VS Code |

In Claude Code, install the skill with `/plugin install tlang@priyangkarghosh/tlang`.

## Development

```bash
pip install -e .[dev]
python -m pytest                # needs a GPU
python -m pytest -m "not gl"    # doesn't
python scripts/gen_attribute_docs.py  # after changing an attribute
```

## License

MIT. See [LICENSE](LICENSE).
