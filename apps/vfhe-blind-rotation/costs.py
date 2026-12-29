"""Gram-cost extrapolations for the scenarios in README.md. Not measurements.
All Gram inputs have 64 columns. Times in ms, no transfers or launches.
M2: linear scaling of one isolated 38-core Metal Gram, 3.26 ms by shader timestamp
for 640 * 2^22 bits (paper/sections/06_hardware.tex; 9.91 ms with buffer wrapping).
H100 and v6e: roofline models assuming 25% of memory bandwidth and 10% of peak INT8
throughput. No H100 or TPU run backs them.
"""
from math import ceil
from vfhe_cone_proto import M, K, TAU, LUT_M

def gram(g):
    padded = K*ceil(g/K)
    return (3.26*padded/(640*2**22),
            1e3*max(padded/(.25*3.35e12),128*padded/(.10*1979e12)),
            1e3*max(2*padded/(.25*1638e9),128*padded/(.10*918e12)))

def show(name,g):
    print(f'{name:22} {g:>16,}  ' + ' '.join(f'{t:10.5f}' for t in gram(g)))

s = 3*1024
br = s*(33+33+2+64+44)
ks = 128*4096*2*45
weights = 1277378*4
premult = (2*(14155-128)+128)*4096*3*(45+59)
gemm = 2*2*4096*128*(54+20)
print('case                           bits          M2        H100         v6e')
for name,g in [('calibration',640*2**22),('toy',M*K),('BR logical 34',34*br),
               ('BR padded 64',64*br),('BR padded 694',11*64*br),
               ('rescale only',ks),('range and model',2*ks+weights),
               ('PreMult only',premult),('C127 output',gemm),
               ('local 2^20',61*2**20),('LUT binary rows',10**6*(LUT_M+16))]:
    show(name,g)
for name,m in [('toy',M),('BR',br),('local',61*2**20//64),('CKKS ranges',ceil((2*ks+weights)/64))]:
    print(name,'fold int16 bytes',m*TAU*2,'14b packed',ceil(m*TAU*14/8),
          '17-column 14-bit reset / raw',14*TAU/K)
print('BSK bytes, states, digits',64*9*1024*8,64*s*8,64*s*33//8)
print('one 64-way direct CMUX MACs, projected MACs',64*s*s,TAU*64*s*s)
print('million local ops, 10 Gb/s packed Z ms',61*2**20//64*TAU*14/1e7)
# Linear scaling of prover/jax-tpu/t4_jax_results.json stage1_batches[0]
# (p1_int8_left_gemm_ms, p2_proj_gram_ms, p3_fold_ms) measured at 452,984,832 witness bits.
# The first is an unreduced INT8 GEMM of the pass-1 shape, not a commitment.
print('T4 linear kernel extrapolation BR, local (ms)')
for n in [64*br,61*2**20]:
    print([n*ms/452984832 for ms in (43.24895812500529,46.76158899999905,7.077268499998013)])
