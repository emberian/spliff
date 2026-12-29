#!/usr/bin/env python3
"""Cold receipts, independent replay, and wire controls for M2 Max."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
TMP = ROOT / 'tmp'
TMP.mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(TMP), CLANG_MODULE_CACHE_PATH=str(TMP / 'modules'),
                  XDG_CACHE_HOME=str(TMP / 'cache'), PYTHONDONTWRITEBYTECODE='1',
                  VECLIB_MAXIMUM_THREADS='12')
os.environ.pop('PROFILE', None)
MIB = 1 << 20
REFERENCE = {name: digest for digest, name in
             (line.split() for line in Path('../wire.sha256').read_text().splitlines())}
FIXTURES = [('sha', 16384), ('simon', 65536)]


def check(cond, why):
    if not cond:
        raise RuntimeError(why)


@contextlib.contextmanager
def exclusive():
    # Never truncate, rewrite or replace the shared inode. Both children in
    # a pipe test inherit the SAME open file description.
    with Path('../../.benchmark.lock').open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        os.environ['BENCH_LOCK_FD'] = str(lock.fileno())
        yield lock.fileno()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(MIB), b''):
            h.update(data)
    return h.hexdigest()


def decode(output):
    lines = output.splitlines()
    print(output, end='', flush=True)
    row = {}
    for name in ('OK', 'MEM', 'PROVE'):
        for line in lines:
            if line.startswith(name + ' '):
                for pair in line.split()[1:]:
                    key, value = pair.split('=')
                    if key not in ('mode', 'work', 'public', 'proof'):
                        value = float(value) if '.' in value else int(value)
                    row[key] = value
    check('rss' in row and 'proof' in row, 'missing counters')
    row['counter_sum'] = row['rss'] + row['footprint'] + row['metal']
    check(row['footprint'] > 0 and row['rss'] > 0, 'missing high water marks')
    if row['mode'] == 'verify':
        check(any(line.startswith('VERIFIED ') for line in lines), 'incomplete verifier')
        check(row['metal'] == 0 and row['rss'] < 48*MIB, 'verifier cap')
    else:
        check(row['metal'] > 0, 'missing unified allocation count')
        if row['mode'] == 'compact':
            check(row['trace_passes'] == 1 and row['cache'] == row['bits']//8, 'compact cache')
        else:
            check(row['cache'] == 0, 'unexpected witness cache')
    return row


def invoke(fd, args):
    start = time.perf_counter_ns()
    child = subprocess.run(['./stream', *args], text=True, stdout=subprocess.PIPE,
                           pass_fds=(fd,), check=True)
    ns = time.perf_counter_ns() - start
    row = decode(child.stdout)
    row['process_ns'] = ns
    row['process_rate'] = round(row['count'] * 1e9 / ns, 3)
    return row


def controls(fd, verify, pub, wire):
    # Modify only the fresh local fixture. Restore every changed byte,
    # even on failure, then check both hashes again.
    cases = [
        ('C', wire, 0),
        ('Y', wire, 2*MIB),
        ('G', wire, 2*MIB + 256*1024 + 4),
        ('W-prime', wire, 2*MIB + 512*1024 + 65535),
        ('round', wire, wire.stat().st_size - 48 - 72),
        ('terminal', wire, wire.stat().st_size - 1),
        ('public', pub, 7),
        ('trailing', wire, wire.stat().st_size),
        ('short', wire, -1),
    ]
    rejects = {}
    for name, path, pos in cases:
        with path.open('r+b', buffering=0) as f:
            size = os.fstat(f.fileno()).st_size
            offset = size-1 if pos == -1 else pos
            saved = os.pread(f.fileno(), 1, offset)
            try:
                if pos == -1:
                    f.truncate(size-1)
                else:
                    os.pwrite(f.fileno(), bytes([saved[0] ^ 1]) if saved else b'X', pos)
                result = subprocess.run(['./stream', *verify], pass_fds=(fd,), text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                check(result.returncode == 1 and result.stderr.startswith('REJECT '),
                      f'{name}: expected controlled rejection, got {result}')
                rejects[name] = result.stderr.strip()[7:]
            finally:
                if saved:
                    os.pwrite(f.fileno(), saved, offset)
                f.truncate(size)
    print('CONTROLS', rejects, flush=True)
    return rejects


def fixture(fd, work, count, mode, negative):
    base = Path('tmp') / uuid.uuid4().hex
    pub, wire = base.with_suffix('.public'), base.with_suffix('.proof')
    args = [work, str(count), str(pub), str(wire)]
    producer = invoke(fd, [mode, *args])
    verifier = invoke(fd, ['verify', *args])
    try:
        rejected = controls(fd, ['verify', *args], pub, wire) if negative else {}
        hashes = {'proof': digest(wire), 'public': digest(pub)}
        for kind, h in hashes.items():
            check(h == REFERENCE[work+'.'+kind] == producer[kind] == verifier[kind],
                  f'wire mismatch for {work}.{kind}')
        check(wire.stat().st_size == producer['bytes'] == verifier['bytes'], 'size mismatch')
        return dict(producer=producer, verifier=verifier, independent_sha256=hashes,
                    rejected=rejected)
    finally:
        wire.unlink()
        pub.unlink()


def replay(fd, work, count, mode='stream'):
    # Both byte streams go over one bounded pipe. Text output is tiny and
    # separate. The verifier has neither the witness nor a seed argument.
    r, w = os.pipe()
    args = [work, str(count), 'pipe', 'pipe']
    with os.fdopen(r, 'rb') as inp, os.fdopen(w, 'wb') as out:
        v = subprocess.Popen(['./stream', 'verify', *args], stdin=inp, text=True,
                             stdout=subprocess.PIPE, pass_fds=(fd,))
        inp.close()
        p = subprocess.Popen(['./stream', mode, *args], text=True, stdout=subprocess.PIPE,
                             pass_fds=(fd, w), env={**os.environ, 'REPLAY_FD': str(w)})
        out.close()
        ptext, _ = p.communicate()
        vtext, _ = v.communicate()
    check(p.returncode == v.returncode == 0, f'pipe exits {p.returncode} {v.returncode}')
    return {'sender': decode(ptext), 'verifier': decode(vtext)}


def same(rows):
    for key in ('public', 'proof', 'bytes', 'bits'):
        check(len({row[key] for row in rows}) == 1, f'disagreement on {key}')


def audit(results):
    """Check captured records, including the conservative sum of overlapping peaks."""
    fixtures = results['fixtures']
    check({(x['producer']['work'], x['producer']['count'], x['producer']['mode'])
           for x in fixtures} == {(w, n, m) for w, n in FIXTURES for m in ('stream', 'compact')},
          'missing reference workload or profile')
    rows = []
    for case in fixtures:
        p, v = case['producer'], case['verifier']
        same([p, v])
        for kind in ('public', 'proof'):
            check(REFERENCE[p['work']+'.'+kind] == case['independent_sha256'][kind] == p[kind],
                  'manifest mismatch')
        if p['mode'] == 'stream':
            check(len(case['rejected']) == 9, 'incomplete file controls')
        rows.extend((p, v))
    if 'pipe_control' in results:
        pipe = results['pipe_control']
        same([fixtures[0]['producer'], *pipe.values()])
        rows.extend(pipe.values())
    else:
        check([case['stream']['count'] for case in results['scale']] == [65536, 262144],
              'missing scale point')
        for case in results['scale']:
            check(set(case) == {'stream', 'compact', 'sender', 'verifier'}, 'missing scale check')
            same(list(case.values()))
            rows.extend(case.values())
    for row in rows:
        total = row['rss'] + row['footprint'] + row['metal']
        check(total == row['counter_sum'], 'counter sum')
        count = row['count']
        bits = count * (27648 if row['work'] == 'sha' else 8704)
        m = bits // 256
        check(bits == row['bits'] and row['bytes'] == 2621440 + 36*m + 72*(m-1).bit_length() + 48,
              'incorrect byte count')
        if row['mode'] == 'stream':
            cap = 64 if (row['work'], count) in FIXTURES else 96
            check(row['cache'] == 0 and total < cap*MIB, f'stream cap {count}: {total/MIB:.3f} MiB')
        elif row['mode'] == 'compact':
            check(row['cache'] == bits//8 and row['trace_passes'] == 1, 'compact cache')
        else:
            check(row['mode'] == 'verify' and row['rss'] < 48*MIB and row['metal'] == 0, 'verifier cap')
    print('PASS hashes, dimensions, file controls and memory limits for', len(rows), 'children')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', help='fixtures and small pipe control only')
    parser.add_argument('--output', default=None, help='new JSON file name under results/')
    parser.add_argument('--audit', type=Path, help='check an existing benchmark JSON without running timings')
    opts = parser.parse_args()
    if opts.audit:
        audit(json.loads(opts.audit.read_text()))
        return
    name = opts.output or time.strftime('replay-%Y%m%d-%H%M%S.json')
    check(name.endswith('.json') and '/' not in name, 'use a JSON filename')
    Path('results').mkdir(exist_ok=True)
    dest = Path('results') / name
    check(not dest.exists(), 'choose a fresh output filename')
    results = {'fixtures': [], 'scale': [], 'reference': REFERENCE}
    with exclusive() as fd:
        subprocess.run(['./stream', 'trace-test'], pass_fds=(fd,), check=True)
    for work, count in FIXTURES:
        with exclusive() as fd:
            for mode in ('stream', 'compact'):
                result = fixture(fd, work, count, mode, mode == 'stream')
                results['fixtures'].append(result)
    if opts.test:
        with exclusive() as fd:
            case = replay(fd, 'sha', 16384)
        same([results['fixtures'][0]['producer'], case['sender'], case['verifier']])
        results['pipe_control'] = case
    else:
        for count in (65536, 262144):
            case = {}
            for mode in ('stream', 'compact'):
                with exclusive() as fd:
                    case[mode] = invoke(fd, [mode, 'sha', str(count), 'null', 'null'])
            with exclusive() as fd:
                case.update(replay(fd, 'sha', count))
            same(list(case.values()))
            results['scale'].append(case)
    with dest.open('x') as f:
        json.dump(results, f, indent=2)
        f.write('\n')
    audit(results)
    print('PASS', dest, flush=True)


if __name__ == '__main__':
    main()
