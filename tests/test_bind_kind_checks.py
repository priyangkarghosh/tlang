# -------------------------------------------------------------
# @file          test_bind_kind_checks.py
# @description   `bind(**resources)` checks each value against what the artifact declares the
#                name as (buffer block, sampler, image, atomic counter, plain uniform) and raises
#                on a mismatch before binding anything; names the artifact doesn't use are
#                ignored whatever their value. `ShaderManager.name_conflicts` reports names that
#                artifacts of one tree use with different kinds or GLSL types.
# -------------------------------------------------------------

import logging
import struct

import numpy as np
import pytest

from tlang import BufferPool
from tlang.errors import TlangBindingError

pytestmark = pytest.mark.gl

SRC = """\
layout(std430) buffer Out { float result; };
layout(rgba8) uniform writeonly image2D dst;
uniform sampler2D src;
uniform float gain;
uniform vec2 offset;
uniform atomic_uint hits;

[shader('compute'), numthreads(1, 1, 1)]
void cs_all() {
    atomicCounterIncrement(hits);
    result = texelFetch(src, ivec2(0, 0), 0).r * gain + offset.x;
    imageStore(dst, ivec2(0, 0), vec4(gain));
}
"""


@pytest.fixture
def kernel(build_manager, make_shader_dir):
    return build_manager(make_shader_dir({'k.tlang': SRC}))['k'].kernels['cs_all']


@pytest.fixture
def res(gl_ctx):
    made = dict(
        buf=gl_ctx.buffer(reserve=4), counter=gl_ctx.buffer(reserve=4),
        tex=gl_ctx.texture((1, 1), 4, data=bytes([255, 0, 0, 255])), img=gl_ctx.texture((1, 1), 4),
    )
    yield made
    for r in made.values(): r.release()


def _valid(res) -> dict:
    return dict(Out=res['buf'], src=res['tex'], dst=res['img'], hits=res['counter'], gain=0.5, offset=(0.25, 0.0))


def test_resource_declarations_name_kind_and_glsl_type(kernel):
    assert dict(kernel.resource_declarations) == {
        'Out': ('buffer block', 'buffer'), 'src': ('sampler', 'sampler2D'), 'dst': ('image', 'image2D'),
        'hits': ('atomic counter', 'atomic_uint'), 'gain': ('uniform', 'float'), 'offset': ('uniform', 'vec2'),
    }


def test_matching_values_bind_and_dispatch(kernel, res, gl_ctx):
    values = _valid(res) | {'offset': np.array([0.25, 0.0], dtype='f4')}
    kernel.bind(**values)
    kernel.dispatch(1)
    assert struct.unpack('f', res['buf'].read())[0] == pytest.approx(0.75)


@pytest.mark.parametrize('name, wrong, declared, got', [
    ('gain', 'buf', "a uniform (float)", 'moderngl.Buffer'),
    ('offset', 'tex', "a uniform (vec2)", 'moderngl.Texture'),
    ('Out', 'tex', "a buffer block (buffer)", 'moderngl.Texture'),
    ('src', 1, "a sampler (sampler2D)", 'int'),
    ('src', 'buf', "a sampler (sampler2D)", 'moderngl.Buffer'),
    ('dst', 'buf', "an image (image2D)", 'moderngl.Buffer'),
    ('hits', 'tex', "an atomic counter (atomic_uint)", 'moderngl.Texture'),
    ('hits', 3, "an atomic counter (atomic_uint)", 'int'),
])
def test_a_mismatched_value_raises_naming_artifact_name_kind_and_type(kernel, res, name, wrong, declared, got):
    values = _valid(res)
    values[name] = res[wrong] if isinstance(wrong, str) else wrong
    with pytest.raises(TlangBindingError) as exc_info:
        kernel.bind(**values)
    msg = str(exc_info.value)
    assert f"Kernel 'cs_all': bind() got {got}" in msg
    assert f"for '{name}', which this artifact declares as {declared}" in msg
    assert 'one meaning per name' in msg


def test_a_tuple_holding_a_gl_object_is_not_a_uniform_value(kernel, res):
    with pytest.raises(TlangBindingError, match=r"tuple \(moderngl.Buffer, int, int\)"):
        kernel.bind(**(_valid(res) | {'offset': (res['buf'], 0, 4)}))


def test_nothing_is_bound_when_any_value_mismatches(kernel, res):
    kernel.bind(gain=2.0)
    with pytest.raises(TlangBindingError):
        kernel.bind(**(_valid(res) | {'hits': res['tex']}))
    assert kernel.mglo['gain'].value == pytest.approx(2.0)  # gain=0.5 was not applied
    with pytest.raises(TlangBindingError, match='nothing bound for: Out'):
        kernel.dispatch(1)                                    # nor was the buffer


def test_a_buffer_source_value_is_checked_too(kernel, res):
    kernel.buffer_source = {'Out': res['tex']}
    with pytest.raises(TlangBindingError, match="got moderngl.Texture for 'Out'"):
        kernel.bind(src=res['tex'])


def test_pool_buffers_fit_buffer_blocks_and_counters(kernel, res, gl_ctx):
    pool = BufferPool(gl_ctx)
    with pool.temp(4, zero=True) as out:
        kernel.bind(**(_valid(res) | {'Out': out, 'hits': pool.alloc_pinned(4)}))
    pool.clear()


def test_unused_names_are_ignored_whatever_their_value(kernel, res, gl_ctx):
    fbo = gl_ctx.framebuffer(color_attachments=[gl_ctx.texture((1, 1), 4)])
    kernel._names = None  # whatever it is called
    kernel.bind(**_valid(res), other_buf=res['buf'], other_tex=res['tex'], fbo=fbo, n=3, s='x', none=None)
    fbo.release()


RASTER_SRC = '''\
[program('draw', vert='vs_main', frag='fs_main')]

[shader('vertex')]
[glsl( in vec2 vert; )]
void vs_main() { gl_Position = vec4(vert, 0.0, 1.0); }

[shader('fragment')]
[glsl(
    uniform sampler2D tex;
    uniform float scale;
    out vec4 fragColor;
)]
void fs_main() { fragColor = texture(tex, vec2(0.5)) * scale; }
'''


def test_pipeline_bind_is_type_checked(build_manager, make_shader_dir, res):
    pipeline = build_manager(make_shader_dir({'draw.tlang': RASTER_SRC}))['draw'].pipelines['draw']
    with pytest.raises(TlangBindingError, match=r"Pipeline 'draw': bind\(\) got moderngl.Buffer for 'scale'.*a uniform \(float\)"):
        pipeline.bind(tex=res['tex'], scale=res['buf'])
    with pytest.raises(TlangBindingError, match=r"got float for 'tex'.*a sampler \(sampler2D\)"):
        pipeline.bind(tex=1.0, scale=1.0)
    pipeline.bind(tex=res['tex'], scale=1.0, vert=res['buf'])


# ---------------------------------------------------------------------------
# ShaderManager.name_conflicts
# ---------------------------------------------------------------------------

def _uniform_kernel(entry: str, decl: str, use: str) -> str:
    return (f"layout(std430) buffer Out_{entry} {{ float r_{entry}; }};\n{decl}\n"
            f"[shader('compute'), numthreads(1, 1, 1)]\nvoid {entry}() {{ r_{entry} = {use}; }}\n")


def test_a_name_used_as_two_kinds_is_reported_once(build_manager, make_shader_dir, caplog):
    d = make_shader_dir({
        'a.tlang': _uniform_kernel('cs_a', 'uniform float gain;', 'gain'),
        'b.tlang': "[buffer] float gain[];\nlayout(std430) buffer OutB { float rb; };\n"
                   "[shader('compute'), numthreads(1, 1, 1)]\nvoid cs_b() { rb = gain[0]; }\n",
    })
    with caplog.at_level(logging.WARNING, logger='tlang'):
        sm = build_manager(d)
    assert sm.name_conflicts == {'gain': {'a:cs_a': 'uniform (float)', 'b:cs_b': 'buffer block (buffer)'}}
    warnings = [r.getMessage() for r in caplog.records if "Resource name 'gain'" in r.getMessage()]
    assert len(warnings) == 1
    assert 'a:cs_a as uniform (float)' in warnings[0] and 'b:cs_b as buffer block (buffer)' in warnings[0]


def test_same_kind_different_glsl_type_is_reported(build_manager, make_shader_dir):
    d = make_shader_dir({
        'a.tlang': _uniform_kernel('cs_a', 'uniform float gain;', 'gain'),
        'b.tlang': _uniform_kernel('cs_b', 'uniform vec2 gain;', 'gain.x'),
        'c.tlang': _uniform_kernel('cs_c', 'uniform sampler2D tex;', 'texelFetch(tex, ivec2(0), 0).r'),
        'd.tlang': _uniform_kernel('cs_d', 'layout(rgba8ui) uniform readonly uimage2D tex;',
                                  'float(imageLoad(tex, ivec2(0)).r)'),
        # one texture fits both
        'e.tlang': _uniform_kernel('cs_e', 'layout(rgba8) uniform readonly image2D both;', 'imageLoad(both, ivec2(0)).r'),
        'f.tlang': _uniform_kernel('cs_f', 'uniform sampler2D both;', 'texelFetch(both, ivec2(0), 0).r'),
    })
    conflicts = build_manager(d).name_conflicts
    assert conflicts['gain'] == {'a:cs_a': 'uniform (float)', 'b:cs_b': 'uniform (vec2)'}
    assert conflicts['tex'] == {'c:cs_c': 'sampler (sampler2D)', 'd:cs_d': 'image (uimage2D)'}
    assert 'both' not in conflicts


def test_an_optimized_out_declaration_is_not_a_conflict(build_manager, make_shader_dir, caplog):
    d = make_shader_dir({
        'a.tlang': _uniform_kernel('cs_a', 'uniform float gain;', 'gain'),
        'b.tlang': _uniform_kernel('cs_b', 'uniform vec2 gain;', '1.0'),  # declared, never read
        'c.tlang': _uniform_kernel('cs_c', 'uniform float gain;', 'gain * 2.0'),  # same meaning
    })
    with caplog.at_level(logging.WARNING, logger='tlang'):
        sm = build_manager(d)
    assert sm.name_conflicts == {}
    assert not [r for r in caplog.records if 'Resource name' in r.getMessage()]
