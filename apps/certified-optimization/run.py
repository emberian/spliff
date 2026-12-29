#!/usr/bin/env python3
"""Run under ../../scripts/locked.py. Keep a failing case for diagnosis."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile

fd = int(os.environ['BENCH_LOCK_FD'])
assert os.path.samestat(os.fstat(fd), os.stat('../../.benchmark.lock'))
fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
runs = str(int(sys.argv[1]))
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
for kind in sys.argv[3:] or ('auction','flow','ilp'):
    folder = Path(tempfile.mkdtemp(dir='tmp', prefix=kind+'-'))
    print('Running',kind, folder, flush=True)
    base = folder / kind
    with (out / (kind+'.log')).open('w') as log:
        def run(args, expected=0, reason=None):
            p = subprocess.run(args, stdout=subprocess.PIPE, text=True, pass_fds=(fd,))
            print(p.stdout,end='',file=log,flush=True)
            if p.returncode != expected or (reason and reason not in p.stdout):
                raise RuntimeError((args,p.returncode,p.stdout[-1000:]))
            print(p.stdout.strip().splitlines()[-1], flush=True)
        run(['./bench',kind,runs,str(base)])
        cases = {'':None,'-one':'integer-rows','-all':'integer-rows',
                 '-regime':'integer-rows' if kind=='ilp' else 'transpose'}
        if kind!='ilp':
            cases['-rebind']='input-commitment'
        for suffix, reason in cases.items():
            prefix = str(base)+suffix
            paths = [Path(prefix+ext) for ext in ('.public','.proof')]
            run(['./verify',kind,*paths]+([] if reason else [runs]), int(bool(reason)),
                f'REJECT {kind} {reason}' if reason else f'ACCEPT {kind}')
            for path in paths:
                path.unlink()
    folder.rmdir()
