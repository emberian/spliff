#!/usr/bin/env python3
"""Cross-mode and public statement tests. Run from a staged directory."""
from pathlib import Path
import subprocess
import sys
import tempfile

engine = sys.argv[1] if len(sys.argv)>1 else "./pm60"

def run(*args, accept=True):
    rc = subprocess.run(args, check=False).returncode
    if rc != (0 if accept else 1):
        raise RuntimeError(f"unexpected return code {rc}, {args}")

with tempfile.TemporaryDirectory(dir=".") as temp:
    prefix = temp + "/fixture"
    base = prefix+"-1"
    for name, n, k in [("rv64im", 1024,1024),("sha256",2048,256),
                       ("blake3",1024,256),("simon128",4096,1024)]:
        cone = "../cones/"+name+".cone"
        run(engine,cone,str(n),str(k),"1",prefix)
        run("./verifier",base+".pin",base+".proof")
        replay = ["./pm60",cone,str(n),str(k),"replay",base,"resident"]
        run(*replay)
        for suffix in (".public", ".audit", ".proof"):
            path = Path(base+suffix)
            data = path.read_bytes()
            path.write_bytes(data[:-1]+bytes([data[-1]^1]))
            run(*replay,accept=False)
            path.write_bytes(data)
    path = Path(temp)/"bad.cone"
    path.write_bytes(Path(cone).read_bytes()+b"trailing bytes")
    run(engine,str(path),str(n),str(k),"1",prefix,accept=False)
