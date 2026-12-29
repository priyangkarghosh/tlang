"""Builds and runs examples/shaders, and checks what comes out: python examples/smoke.py"""
import sys

import moderngl as mgl
import numpy as np

from tlang import Buffer, Graph, ShaderManager, Texture, TlangBindingError

N, SIZE = 128, (16, 16)
checks = {}

mgl.create_context(require=460, standalone=True)
shaders = ShaderManager('shaders', {'BLOCK': 64})
compute, demo = shaders.compute, shaders.demo
checks['an [extern] sizes a work group'] = compute.tally.local_size == (64, 1, 1)
checks['a kernel has only what it uses'] = set(compute.tally.bindings) == {'counts'}
checks['and what its helpers use'] = set(compute.accumulate.bindings) == {'counts', 'Scratch'}

try: compute.tally.dispatch(1)
except TlangBindingError as e: checks['one that is missing is an error'] = 'counts' in str(e)

# buffers
counts, scratch = (Buffer(compute.layout(name).size(N)) for name in ('counts', 'Scratch'))
totals = Buffer(compute.layout('Totals').size())
compute.bind(counts=counts, Scratch=scratch, Totals=totals, elementCount=N)
compute.tally.dispatch_for(N)
compute.accumulate.dispatch_for(N)
compute.summarise.dispatch(1)


def uints(buffer): return np.frombuffer(buffer.read(), np.uint32)


checks['every element is counted'] = (uints(counts) == 2).all() and (uints(scratch) == 4).all()
checks['a buffer of two members'] = list(uints(totals)[:2]) == [1, 2]

# a frame of three passes
pattern, invert, picture = (Texture(SIZE, 'rgba16f') for _ in range(3))
frame = Graph()
frame.dispatch_for(demo.pattern, *SIZE, _pattern=pattern)
frame.dispatch_for(demo.invert, *SIZE, _pattern=pattern, _invert=invert)
frame.rasterize(demo.picture, 3, to=picture, _invert=invert)
frame.launch(tint=(1, 2, 3, 4))

pixels = np.frombuffer(picture.read(), np.float16).reshape(*SIZE, 4)
checks['a graph draws a picture'] = (pixels[0, 0] == [1, 2, 3, 4]).all() and not pixels[0, 1].any()

for name, passed in checks.items(): print('ok  ' if passed else 'FAIL', name)
sys.exit(not all(checks.values()))
