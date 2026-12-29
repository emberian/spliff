#!/usr/bin/env python3
"""Build-independent runner. A case owns its receipts until verification passes."""
import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MODES = ('delta', 'stream', 'seed', 'tape')
WORKLOADS = ('sha', 'simon')


def invoke(log, *args, accept=False, reject=None):
    cmd = [sys.executable, '-B', '../../scripts/locked.py', *map(str, args)]
    print('+', ' '.join(cmd), file=log, flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        output = ''
        for line in p.stdout:
            print(line, end='', file=log, flush=True)
            print(line, end='', flush=True)
            output += line
        status = p.wait()
    if reject:
        if status != 1 or 'REJECT' not in output or reject not in output:
            raise RuntimeError(f'expected rejection {reject!r}, got {status}')
    elif status:
        raise subprocess.CalledProcessError(status, cmd)
    elif accept and 'ACCEPT' not in output:
        raise RuntimeError('verifier did not accept')


def verify(base, work, log, blind=False):
    proof, pub = (Path(str(base) + ext) for ext in ('.proof', '.public'))
    invoke(log, './suite', 'verify', work, base, accept=True)
    if blind:
        expected = {name: digest for digest, name in
                    (l.split() for l in Path('../../prover/wire.sha256').read_text().splitlines())}
        with ExitStack() as cleanup:
            for f in (proof, pub):
                with f.open('rb') as src:
                    h = hashlib.file_digest(src, 'sha256').hexdigest()
                name = work + f.suffix
                if h != expected[name]:
                    raise ValueError('reference SHA-256 mismatch')
                print('PASS reference', name, h, file=log, flush=True)
                # The original verifier has fixed relative filenames.
                # Hard-link our receipt exclusively, never overwrite an existing file.
                os.link(f, name)
                cleanup.callback(os.unlink, name)
            invoke(log, '../../prover/apple-metal/bench', 'verify-' + work, 1, accept=True)
        proof.unlink()
        Path(str(base) + '.bad').rename(proof)
        invoke(log, './suite', 'verify', work, base, reject='sumcheck')
    proof.unlink()
    pub.unlink()


def case(mode, work, reps=3):
    folder = Path(tempfile.mkdtemp(dir='tmp', prefix=mode + '-')).resolve().relative_to(ROOT)
    base = folder / work
    with open(f'results/{mode}-{work}.log', 'w') as log:
        if mode == 'delta':
            invoke(log, './suite', mode, work, base, reps)
            for n in [256, 64, 16, 4, 1]:
                verify(str(base) + '-' + str(n), work, log)
        elif mode in ('seed', 'tape'):
            invoke(log, './suite', mode, work, base)
            verify(base, work, log, blind=True)
        elif mode == 'stream':
            invoke(log, './suite', mode, work, base)
            invoke(log, './suite', 'verify-stream', work, base, accept=True)
            invoke(log, './suite', 'verify-corrupt', work, base, reject='epoch=11 cause=checkpoint')
            invoke(log, './suite', 'verify-transplant', work, base, reject='epoch=11 cause=commitment')
            invoke(log, './suite', 'verify-round', work, base, reject='cause=sumcheck')
            for ext in ('.public', '.headers', '.receipt'):
                Path(str(base) + ext).unlink()
    folder.rmdir()


if __name__ == '__main__':
    os.chdir(ROOT)
    Path('results').mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', nargs='?', choices=MODES)
    parser.add_argument('work', nargs='?', choices=WORKLOADS)
    parser.add_argument('reps', nargs='?', type=int, default=3, help='warm pairs per delta fraction')
    options = parser.parse_args()
    if not 1 <= options.reps <= 99:
        parser.error('reps must be in 1..99')
    for mode in ([options.mode] if options.mode else MODES):
        for work in ([options.work] if options.work else WORKLOADS):
            case(mode, work, options.reps)
