"""Use the full-array XDNA image inside a Linux B4 prover.

An inherited socketpair moves the packed trace and the reduced Gram. No
filesystem IPC, network socket or detached worker is needed.
"""
import hashlib
import os
import socket
import subprocess
import sys
import time

import numpy as np
import aie.iron as iron
from iron.operators.gemm import GEMM, Precision

if not __debug__:
    raise SystemExit("run Python without -O to enable checks")
if len(sys.argv) != 2 or not (sys.argv[1] == "build" or
                             (sys.argv[1].isdigit() and 0 <= int(sys.argv[1]) <= 99)):
    raise SystemExit("usage: npu_prove.py build|TRIALS")
column_major = os.environ.get("COL_B") == "1"
D, N = int(os.environ.get("DEPTH", "4096")), 256
op = GEMM(M=N, K=D, N=N, tile_m=32, tile_k=64, tile_n=32, num_aie_columns=8, b_col_maj=column_major,
          input_dtype=np.int8, output_dtype=np.int32, precision=Precision.HIGHEST)
art = op.compile()
print("NPU image", art.image, hashlib.sha256(art.image.read_bytes()).hexdigest())
print(op)
if sys.argv[1] == "build":
    sys.exit(0)
x = iron.zeros((N,D), dtype=np.int8, device="npu")
y = iron.zeros((N,D) if column_major else (D,N), dtype=np.int8, device="npu")
z = iron.zeros((N,N), dtype=np.int32, device="npu")
print("backend", type(z))
assert "hrx" in str(type(z)).lower()

def gram(packed):
    total = np.zeros((N,N), dtype=np.int32)
    dispatch = 0
    begin = time.perf_counter_ns()
    for i in range(0,packed.shape[1],D//8):
        a = np.unpackbits(packed[:,i:i+D//8], axis=1, bitorder="little")
        with x.overwrite() as dst:
            np.copyto(dst,a,casting='unsafe')
        with y.overwrite() as dst:
            np.copyto(dst,a if column_major else a.T,casting='unsafe')
        t = time.perf_counter_ns()
        op(x,y,z)
        total += z.numpy().reshape(N,N)
        dispatch += time.perf_counter_ns()-t
    elapsed = time.perf_counter_ns()-begin
    assert np.array_equal(total,total.T)
    assert np.array_equal(total.diagonal(),np.bitwise_count(packed).sum(axis=1))
    print(f"GRAM_NPU,{work},{packed.shape[1]*8//D},{dispatch/1e6:.4f},{elapsed/1e6:.4f},"+
          hashlib.sha256(total.tobytes()).hexdigest())
    return total

trials = int(sys.argv[1])
for work, m in [('sha',1769472),('simon',2228224)]:
    host, child = socket.socketpair()
    args=['./cone-vk','npu',work,str(trials)]
    fd=child.fileno()
    proof=work+'.proof'
    if os.path.lexists(proof):
        raise FileExistsError(proof)
    try:
        with subprocess.Popen(args, pass_fds=(fd,), env=dict(os.environ,GRAM_FD=str(fd))) as proc:
            child.close()
            with host:
                for _ in range(trials+1):
                    buf=np.empty((N,m//8),dtype=np.uint8)
                    view=memoryview(buf).cast('B')
                    while view:
                        n=host.recv_into(view)
                        if not n:raise RuntimeError('premature EOF')
                        view=view[n:]
                    host.sendall(gram(buf).tobytes())
        if proc.returncode:raise RuntimeError(proc.returncode)
        with open("../wire.sha256") as f:
            lines=[line for line in f if "  "+work+"." in line]
        assert len(lines)==2
        subprocess.run(["sha256sum","-c","-"],input="".join(lines),text=True,check=True)
        subprocess.run(["./cone-vk","verify",work,"0"],check=True)
    finally:
        if os.path.isfile(proof):
            print('cleanup',proof,os.stat(proof).st_size,'bytes')
            os.remove(proof)
