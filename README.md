# tlang

tlang is a GLSL preprocessor for Python and ModernGL. A `.tlang` file is GLSL plus attributes in
`[...]`, so one file holds every stage of a pipeline. tlang assigns the bindings, and you bind
everything by name.

```glsl
// shaders/post.tlang
uniform sampler2D _scene;
uniform sampler2D _screen;
uniform float exposure;

[compute(8, 8)]
void tonemap() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    vec3 color = _scene[at].rgb;
    _screen[at] = vec4(1.0 - exp(-color * exposure), 1.0);
}

[varyings]
struct Corner { vec2 uv; };

[program('present', vertex='vs_present', fragment='fs_present')]

[vertex]
[out(Corner)]
void vs_present() {
    uv = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}

[fragment]
[in(Corner)]
[glsl(out vec4 color;)]
void fs_present() {
    color = texture(_screen, uv);
}
```

```python
import moderngl as mgl
from tlang import ShaderManager, Texture

ctx = mgl.create_context(require=460, standalone=True)  # or your window's
shaders = ShaderManager('shaders')
tonemap, present = shaders.post.tonemap, shaders.post.present

scene = Texture((1280, 720), 'rgba16f')
screen = Texture((1280, 720), 'rgba16f')
window = Texture((1280, 720), 'rgba8')                  # or tlang.screen

tonemap.dispatch_for(1280, 720, _scene=scene, _screen=screen, exposure=1.5)
present.rasterize(3, to=window, _screen=screen)
```

For a frame of many passes, a `Graph` lays them out once. It places the barriers and runs the frame
with a fraction of the CPU time:

```python
from tlang import Graph

frame = Graph()
frame.dispatch_for(tonemap, 1280, 720, _scene=scene, _screen=screen)
frame.rasterize(present, 3, to=window, _screen=screen)

frame.launch(exposure=1.5)  # every frame
```

## Features

- **One file per pipeline.** Vertex, fragment, geometry, tessellation and compute stages share code
  and declarations. Each is compiled on its own.
- **Bind by name.** `bind()` takes buffers, textures, images and uniforms. Names that only
  other shaders use are ignored, so one dict can serve them all, and misspelt ones are errors.
- **No binding numbers.** Each kernel gets bindings for only what it uses. Pin one with
  `layout(binding = N)` if you need to.
- **Modules.** `[include(other)]` takes in another file, and what you call of it is all you get.
- **Constants from Python.** `[extern] int SIZE;` is set by `ShaderManager(constants=...)`.
  `[extern(precompile=[...])]` builds a variant for each value.
- **Declared once.** Python reads what a shader marks `[extern]`: `shaders.enum('Held')` is an
  `IntEnum`, `shaders.struct('Cell')` a numpy dtype, `shaders.packer('Cell')` writes one by its
  members' names, and `shaders.constant('SIZE')` is a value.
- **Textures and drawing.** `Texture(size, 'rgba16f')` is zeros until you fill it, and
  `pipeline.rasterize(3, to=texture)` draws to it, with the blending the shader asks for.
- **printf.** `printf("depth %f\n", d)` in a shader prints from Python when built with `debug=True`,
  and costs nothing otherwise.
- **Errors that point at your source.** The driver's messages name the line of your `.tlang` file.
- **Fast startup.** Builds and compiled programs are cached on disk, and an edit compiles only what it changed.

## Install

```bash
pip install git+https://github.com/priyangkarghosh/tlang.git
```

tlang needs Python 3.13+, moderngl 5.12+ and OpenGL 4.5+. It builds shaders inside your program, so
it has no command line and writes no GLSL files.

## Documentation

| Document | Contents |
|---|---|
| [docs/usage.md](docs/usage.md) | The guide |
| [docs/attribute-reference.md](docs/attribute-reference.md) | Every attribute |
| [docs/architecture.md](docs/architecture.md) | How it works, for contributors |
| [plugins/tlang/skills/tlang/](plugins/tlang/skills/tlang/) | A skill that teaches coding agents tlang |
| [editors/vscode-tlang/](editors/vscode-tlang/) | Syntax highlighting for VS Code |

In Claude Code, install the skill with `/plugin marketplace add priyangkarghosh/tlang`, then
`/plugin install tlang@tlang`.

## Development

```bash
pip install -e .[dev]
python -m pytest                # needs OpenGL 4.5
python -m pytest -m "not gl"    # doesn't
python scripts/gen_attribute_docs.py  # after changing an attribute
```

## License

MIT. See [LICENSE](LICENSE).
