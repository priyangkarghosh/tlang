# -------------------------------------------------------------
# @file          test_uniforms.py
# @description   What a module tells of its uniforms, also of those that the driver drops.
# @license       MIT
# -------------------------------------------------------------

import pytest

from tlang.compiler.declarations import list_uniforms


@pytest.mark.parametrize('declared, expected', [
    ('uniform float gain = 1.0;', {'gain': 'float'}),
    ('uniform highp vec2 a, b = vec2(1.0, 2.0);', {'a': 'vec2', 'b': 'vec2'}),
    ('uniform float a[4], b;\nuniform float[2] c;', {'a': 'float[4]', 'b': 'float', 'c': 'float[2]'}),
    ('uniform float a[2] = float[2](1.0, max(2.0, 3.0));', {'a': 'float[2]'}),
    ('uniform float a[2] = { 1.0, 2.0 }, b;', {'a': 'float[2]', 'b': 'float'}),
    ('layout(location = 3) uniform int a;', {'a': 'int'}),
    ('layout(r32f) uniform readonly image2D img;\nuniform sampler2D tex;', {'img': 'image2D', 'tex': 'sampler2D'}),
    ('// uniform float a;\n/* uniform float b; */', {}),
    ('uniform Frame { float a; vec2 b; };', {}),
    ('uniform Frame { float a; } frame;\nuniform float b;', {'b': 'float'}),
])
def test_every_way_to_declare_a_uniform_is_listed(declared, expected):
    assert list_uniforms(declared) == expected


SHARED = '''\
uniform float gain = 2.5;
uniform vec3 tint = vec3(1.0, 0.5, 0.25);
uniform int unread = 7;
uniform sampler2D _tex;
'''

BLUR = '''\
[include(shared)]

uniform vec2 offset;
uniform float weights[2] = float[2](0.25, 0.75);

[buffer] float result[];

[compute(1)]
void blur() {
    result[0] = gain * tint.x + offset.x + weights[1] + texelFetch(_tex, ivec2(0), 0).r;
}

[compute(1)]
void clear() { result[0] = 0.0; }
'''


@pytest.fixture
def shaders(make_shader_dir, build_manager):
    return build_manager(make_shader_dir({'shared.tlang': SHARED, 'blur.tlang': BLUR}))


@pytest.mark.gl
def test_a_module_tells_the_defaults_of_what_its_kernels_read(shaders):
    uniforms = shaders['blur'].uniforms
    assert uniforms['gain'].default == 2.5
    assert uniforms['tint'].default == (1.0, 0.5, 0.25)
    assert uniforms['offset'].default == (0.0, 0.0)
    assert list(uniforms['weights'].default) == [0.25, 0.75]


@pytest.mark.gl
def test_a_uniform_that_nothing_reads_is_listed_without_a_default(shaders):
    unread = shaders['blur'].uniforms['unread']
    assert (unread.type_name, unread.default) == ('int', None)
    assert shaders['blur'].uniforms['_tex'].default is None


@pytest.mark.gl
def test_a_default_stays_when_the_uniform_is_bound(shaders):
    shaders['blur'].kernels['blur'].bind(gain=9.0)
    assert shaders['blur'].uniforms['gain'].default == 2.5


@pytest.mark.gl
def test_a_build_from_the_cache_lists_the_same(shaders, make_shader_dir, build_manager):
    again = build_manager(make_shader_dir({'shared.tlang': SHARED, 'blur.tlang': BLUR}))
    assert again['blur'].uniforms == shaders['blur'].uniforms
