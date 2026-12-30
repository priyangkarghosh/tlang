# Patterns

Whole shaders to copy. All of them build.

## Compute over a buffer

```glsl
// shaders/sums.tlang
[buffer] uint data[];

[compute(256)]
void add_one() {
    data[gl_GlobalInvocationID.x] += 1u;
}
```

```python
n = 64
buf = tlang.Buffer(np.arange(n, dtype=np.uint32))
shaders.sums.add_one.dispatch_for(n, data=buf)
out = np.frombuffer(buf.read(), np.uint32)      # 1, 2, 3 ...
```

`dispatch_for` rounds up to whole work groups, so a thread past `n` may run: it must write nothing that matters. Here
the buffer's end stops it.

## A mesh, from a vertex buffer

```glsl
// shaders/mesh.tlang
uniform mat4 camera;

[varyings]
struct MeshVertex { vec3 position; vec3 normal; };

[varyings]
struct VertexOut { vec3 color; };

[program('lit', vertex='vs_main', fragment='fs_main', depth='less')]

[vertex] [in(MeshVertex)] [out(VertexOut)]
void vs_main() {
    color = normal * 0.5 + 0.5;
    gl_Position = camera * vec4(position, 1.0);
}

[fragment] [in(VertexOut)] [glsl(out vec4 fragColor;)]
void fs_main() {
    fragColor = vec4(color, 1.0);
}
```

```python
pipeline = shaders.mesh.lit
vao = ctx.vertex_array(pipeline.mglo, [(vbo, '3f 3f', 'position', 'normal')])

colour, depth = tlang.Texture((w, h), 'rgba8'), tlang.Texture((w, h), 'depth')
pipeline.render(vao, to=[colour, depth], clear=True,
                camera=tuple(matrix.T.flat))           # of a numpy matrix: GLSL wants its columns
```

`to=` is what makes `depth='less'` count, and the depth texture is what it tests against. Without `to=`, a `render()`
draws with GL's own state.

## Another module's functions

```glsl
// shaders/maths.tlang
float square(float x) { return x * x; }

float cube(float x) { return x * square(x); }
```

```glsl
// shaders/user.tlang
[include(maths)]

[buffer] float results[];

[compute(64)]
void evaluate() {
    uint gid = gl_GlobalInvocationID.x;
    results[gid] = square(float(gid)) + cube(float(gid));
}
```

## A stage that calls what its includer defines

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

Another file may include `effect` with a `shown` of its own. The definition needs no attribute, and has the declared
return type and parameter types. A kernel isn't taken from an include: share a helper that calls `shown`, and write the
`[compute]` function in the file that defines it.

## A geometry stage

```glsl
// shaders/wire.tlang
[varyings]
struct Corner { vec3 color; };

[varyings]
struct Edge { vec3 edgeColor; };

[program('wire', vertex='vs_main', geometry='gs_main', fragment='fs_main')]

[vertex] [out(Corner)]
void vs_main() {
    color = vec3(1.0, 0.0, 0.0);
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}

[geometry(in='triangles', out='triangle_strip', max_verts=3)] [in(Corner)] [out(Edge)]
void gs_main() {
    for (int i = 0; i < 3; i++) {
        edgeColor = color[i];    // one for each vertex, with no [] in the struct
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
}

[fragment] [in(Edge)] [glsl(out vec4 fragColor;)]
void fs_main() {
    fragColor = vec4(edgeColor, 1.0);
}
```

## A uniform block

```glsl
// shaders/lights.tlang
layout(std140) uniform Lights { vec4 positions[16]; int count; };

[buffer] vec4 results[];

[compute(16)]
void sum() {
    vec4 total = vec4(0.0);
    for (int i = 0; i < count; i++) total += positions[i];
    results[gl_GlobalInvocationID.x] = total;
}
```

```python
layout = shaders.layout('Lights')
lights = np.zeros((), layout.dtype)
lights['positions'][:3], lights['count'] = (1, 2, 3, 4), 3
shaders.lights.sum.dispatch_for(16, Lights=tlang.Buffer(lights), results=out)
```

## A frame, with what the last one left

```glsl
// shaders/trail.tlang
uniform sampler2D _scene;
uniform sampler2D _trailLast;
uniform sampler2D _trail;
uniform float fade;

[compute(8, 8)]
void blend() {
    ivec2 q = ivec2(gl_GlobalInvocationID.xy);
    _trail[q] = max(_scene[q], _trailLast[q] * fade);
}
```

```python
trail = Double(lambda: Texture((w, h), 'rgba16f'))

graph = Graph()
graph.swap(trail)
graph.dispatch_for(shaders.trail.blend, w, h, _scene=scene, _trailLast=trail.last, _trail=trail.now)
graph.rasterize(present, 3, to=tlang.screen, _screen=trail.now)

graph.launch(fade=0.95)     # every frame
```
