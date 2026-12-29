# -------------------------------------------------------------
# @file          test_shader_group.py
# @description   GL-marked tests for ShaderManager's module attributes: `shaders.optics` as a
#                ShaderGroup of the modules under that prefix, kernels as attributes, deeper groups,
#                bind() across the group, and the errors for missing or ambiguous names.
# -------------------------------------------------------------

import struct

import pytest

pytestmark = pytest.mark.gl


def kernel_src(*names: str) -> str:
    out = 'layout(std430) buffer Data { uint data[]; };\nuniform uint value;\n'
    for name in names:
        out += f"\n[compute]\nvoid {name}() {{ data[0] = value; }}\n"
    return out


@pytest.fixture
def shaders(gl_ctx, make_shader_dir):
    from tlang import ShaderManager
    d = make_shader_dir({
        'optics/field.tlang': kernel_src('seed', 'jump'),
        'optics/probes/find.tlang': kernel_src('probe_find'),
        'optics/probes/order.tlang': kernel_src('probe_order'),
        'render/present.tlang': kernel_src('present'),
    })
    return ShaderManager(ctx=gl_ctx, version='450 core', dir=str(d))


def test_group_holds_the_kernels_under_its_prefix(shaders):
    from tlang import Kernel, ShaderGroup
    optics = shaders.optics
    assert isinstance(optics, ShaderGroup)
    assert set(optics.kernels) == {'seed', 'jump', 'probe_find', 'probe_order'}
    assert isinstance(optics.probe_find, Kernel)
    assert optics.seed is shaders['optics.field'].kernels['seed']


def test_deeper_groups_and_single_modules(shaders):
    assert set(shaders.optics.probes.kernels) == {'probe_find', 'probe_order'}
    assert set(shaders.optics.field.kernels) == {'seed', 'jump'}
    assert shaders.optics.probes.find.probe_find is shaders.optics.probe_find


def test_groups_are_cached(shaders):
    assert shaders.optics is shaders.optics
    assert shaders.optics.probes is shaders.optics.probes


def test_manager_attributes_come_first(shaders):
    assert shaders.ctx is not None
    with pytest.raises(AttributeError, match='nothing'):
        shaders.nothing
    with pytest.raises(AttributeError, match='missing'):
        shaders.optics.missing


def test_bind_reaches_every_kernel(gl_ctx, shaders):
    bufs = {name: gl_ctx.buffer(data=bytes(4)) for name in shaders.optics.kernels}
    shaders.optics.bind(value=7, Data=gl_ctx.buffer(data=bytes(4)))
    for name, kernel in shaders.optics.kernels.items():
        kernel.dispatch(Data=bufs[name])
        assert struct.unpack('I', bufs[name].read(4))[0] == 7


def test_a_name_two_modules_share_raises(gl_ctx, make_shader_dir):
    from tlang import ShaderManager
    d = make_shader_dir({'a/one.tlang': kernel_src('same'), 'a/two.tlang': kernel_src('same')})
    sm = ShaderManager(ctx=gl_ctx, version='450 core', dir=str(d))
    with pytest.raises(AttributeError, match="'same' is in both"):
        sm.a.same
    assert sm.a.one.same is not sm.a.two.same


def test_kernels_and_pipelines_name_the_modules_that_share_a_name(build_manager, make_shader_dir):
    quad = '''
[program('{0}', vertex='corner_{0}')]
[vertex] void corner_{0}() {{ gl_Position = vec4(0); }}
'''
    sm = build_manager(make_shader_dir({
        'a/one.tlang': kernel_src('same'), 'a/two.tlang': kernel_src('same') + quad.format('draw'),
        'b/one.tlang': kernel_src('run') + quad.format('quad'), 'b/two.tlang': quad.format('quad'),
    }))
    with pytest.raises(KeyError, match="'same' is in both 'a.one' and 'a.two'"): sm.a.kernels
    assert set(sm.a.pipelines) == {'draw'}
    with pytest.raises(KeyError, match="'quad' is in both 'b.one' and 'b.two'"): sm.b.pipelines
    assert set(sm.b.kernels) == {'run'}


def test_barrier_bits_reach_every_kernel_of_the_group(shaders):
    import moderngl as mgl
    shaders.optics.probes.default_barrier_bits = mgl.ALL_BARRIER_BITS
    assert shaders.optics.probes.default_barrier_bits == mgl.ALL_BARRIER_BITS
    assert shaders.optics.probe_find.default_barrier_bits == mgl.ALL_BARRIER_BITS
    assert shaders.optics.seed.default_barrier_bits != mgl.ALL_BARRIER_BITS
    assert shaders.optics.default_barrier_bits is None


VARIANT_SRC = (
    '[extern(precompile=[0, 1, 2])] uint FRUSTUM;\n'
    '[extern(precompile=[false, true])] bool FLIP;\n'
    'layout(std430) buffer Data { uint data[]; };\n'
    "[compute(1)]\n"
    'void recip_pixel() { data[0] = FRUSTUM * 10u + uint(FLIP); }\n'
)


@pytest.fixture
def variant_shaders(gl_ctx, make_shader_dir):
    from tlang import ShaderManager
    d = make_shader_dir({'cascade/reciprocal.tlang': VARIANT_SRC, 'cascade/one.tlang': kernel_src('plain')})
    return ShaderManager(ctx=gl_ctx, version='450 core', dir=str(d))


def test_index_picks_a_variant_in_declaration_order(gl_ctx, variant_shaders):
    recip = variant_shaders.cascade.reciprocal
    kernel = recip[2, True].recip_pixel
    assert kernel is variant_shaders['cascade.reciprocal'].variants[('FLIP', True), ('FRUSTUM', 2)].kernels['recip_pixel']
    buf = gl_ctx.buffer(data=bytes(4))
    kernel.dispatch(Data=buf)
    assert struct.unpack('I', buf.read(4))[0] == 21
    assert recip[2, True] is recip[2, True]


def test_bad_variant_keys_raise(variant_shaders):
    recip = variant_shaders.cascade.reciprocal
    with pytest.raises(KeyError, match='not precompiled'):
        recip[5, True]
    with pytest.raises(KeyError, match='FRUSTUM, FLIP'):
        recip[1]
    with pytest.raises(KeyError, match='not a module'):
        variant_shaders.cascade[0]
    with pytest.raises(AttributeError, match=r'reciprocal\[0, False\]\.recip_pixel'):
        recip.recip_pixel


def test_group_bind_and_barrier_reach_variants(variant_shaders):
    import moderngl as mgl
    variant_shaders.cascade.default_barrier_bits = mgl.ALL_BARRIER_BITS
    assert variant_shaders.cascade.reciprocal[0, False].recip_pixel.default_barrier_bits == mgl.ALL_BARRIER_BITS


def test_a_module_wins_over_a_kernel_of_its_name(gl_ctx, make_shader_dir):
    from tlang import Kernel, ShaderGroup
    from tlang import ShaderManager
    d = make_shader_dir({'render/present.tlang': kernel_src('present')})
    sm = ShaderManager(ctx=gl_ctx, version='450 core', dir=str(d))
    assert isinstance(sm.render.present, ShaderGroup)
    assert isinstance(sm.render.present.present, Kernel)
