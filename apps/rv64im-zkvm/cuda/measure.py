"""Measure a staged ELF sweep on one CPU, then join two validated captures."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

GUESTS = ('fibonacci', 'sha256_guest', 'chain50', 'ram_pointer_chase')
COUNTS = (1 << 20, 1 << 23, 1 << 24)
KEYS = ('bytes', 'retired', 'image', 'transcript', 'raw_bits', 'committed_bits', 'io', 'pc', 'a0', 'halt')
STAGES = ('execute', 'setup', 'pack', 'commit', 'projection_gram', 'logup', 'leaf', 'transpose', 'opening', 'finish')


def validate(ok, label):
    if not ok:
        raise ValueError(label)


def capture(path, trials):
    rows = {}
    current = None
    seen = set()
    data = path.read_bytes()
    encoding = 'utf-16' if data.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
    for line in data.decode(encoding).splitlines():
        if line.startswith('GUEST '):
            _, guest, n = line.split()
            current = guest, int(n)
            validate(current not in rows, current)
            rows[current] = []
        elif line.startswith('{'):
            p = json.loads(line)
            validate(current and p['job'] == 'cuda' and p['retired'] == current[1], current)
            validate(p['transcript'] not in seen and 1 <= p['attempts'] <= 65536, current)
            validate(0 < p['wall_ms'] < math.inf and
                     math.isclose(p['MHz'], p['retired']/(1000*p['wall_ms']), rel_tol=2e-6), current)
            if current[0] == 'chain50':
                validate(abs(2*p['m'] - p['retired']) <= 32, 'M instruction fraction')
            seen.add(p['transcript'])
            rows[current].append(p)
    expected = [(g, n) for n in COUNTS for g in GUESTS]
    validate(set(rows) == set(expected), 'incomplete sweep')
    for key in expected:
        validate(len(rows[key]) == trials + 1, key)
        yield key[0], key[1], rows[key]


def measure(args):
    validate(len(os.sched_getaffinity(0)) == 1, 'pin the reader to one logical CPU')
    os.environ['OMP_NUM_THREADS'] = os.environ['OMP_THREAD_LIMIT'] = '1'
    for guest, n, jobs in capture(args.log, args.trials):
        elf = Path(guest + '.elf')
        stem = f'{guest}-{n}'
        claim = None
        for i, p in enumerate(jobs):
            pub = Path(f'{stem}.claim-{i}')
            blob = Path(f'{stem}.proof-{i}')
            data = pub.read_bytes()
            if claim is None:
                claim = data
            validate(len(data) == 344 and data == claim and int.from_bytes(data[32:40], 'little') == n, pub)
            validate(data[:32].hex() == p['image'], 'claim image digest')
            validate(blob.stat().st_size == p['bytes'] and 0 < p['bytes'] < 4 << 20, blob)
            validate(int.from_bytes(blob.read_bytes()[:8], 'little') == 0x52473634494D000B, 'ELF v11')
            samples = []
            for _ in range(args.repeats):
                v = json.loads(subprocess.check_output(['./check', elf, pub, blob], timeout=30))
                validate(v['job'] == 'verify' and all(v[k] == p[k] for k in KEYS), blob)
                validate(0 < v['wall_ms'] < math.inf, blob)
                samples.append(v['wall_ms'])
            probes = 0
            if i == 1:
                cmd = [sys.executable, '-B', 'test_proof_tampering.py', '--samples', '8', '--multi', '4',
                       '--tamper-public', '--timeout', '10', '--public', pub, '--proof', blob,
                       '--', './check', elf]
                result = subprocess.check_output(cmd, text=True)
                validate('25/25' in result and '0 false accepts' in result, result)
                other = GUESTS[(GUESTS.index(guest)+1) % len(GUESTS)] + '.elf'
                wrong = subprocess.run(['./check', other, pub, blob], capture_output=True, timeout=10)
                validate(wrong.returncode == 1 and b'statement image' in wrong.stderr, 'wrong ELF')
                probes = 25
            print(json.dumps(dict(transcript=p['transcript'], guest=guest, retired=n, sample=i,
                                  proof_sha256=hashlib.sha256(blob.read_bytes()).hexdigest(),
                                  claim_sha256=hashlib.sha256(data).hexdigest(),
                                  elf_sha256=hashlib.sha256(elf.read_bytes()).hexdigest(),
                                  verify_ms=samples, probes=probes)), flush=True)


def summary(row, name, vals, unit=''):
    validate(vals and all(math.isfinite(x) and x >= 0 for x in vals), name)
    for suffix, fn in (('_median', statistics.median), ('_min', min), ('_max', max)):
        row[name + suffix + unit] = round(fn(vals), 6)


def join(args):
    def load(path):
        records = [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{')]
        d = {p['transcript']: p for p in records}
        validate(len(d) == len(records), path)
        return d

    zen, intel = map(load, args.join)
    rows = []
    for guest, n, jobs in capture(args.log, args.trials):
        warm = jobs[1:]
        row = dict(guest=guest, retired=n, job='cuda-warm', protocol='v11-p61-r36', samples=len(warm))
        for key in ('image', 'm', 'div', 'load', 'store', 'runs', 'ram_cells', 'bus_leaves',
                    'raw_bits', 'committed_bits', 'bits_per_cycle'):
            validate(all(p[key] == jobs[0][key] for p in warm), key)
            row[key] = jobs[0][key]
        for key in ('bytes', 'attempts', 'MHz', 'wall_ms', 'device_ms'):
            summary(row, key.removesuffix('_ms'), [p[key] for p in warm], '_ms' if key.endswith('_ms') else '')
        for stage in STAGES:
            summary(row, stage, [p['ms'][stage] for p in warm], '_ms')
        times = [[], []]
        for i, p in enumerate(jobs):
            a, b = (d.pop(p['transcript']) for d in (zen, intel))
            for k, record in enumerate((a, b)):
                validate(record['guest'] == guest and record['retired'] == n and record['sample'] == i and
                         record['probes'] == (25 if i == 1 else 0), p['transcript'])
                samples = record.pop('verify_ms')
                validate(len(samples) == args.repeats and all(0 < x < math.inf for x in samples), p['transcript'])
                if i:
                    times[k].extend(samples)
            validate(a == b, 'CPU inputs differ')
            if i == 1:
                row.update(elf_sha256=a['elf_sha256'], claim_sha256=a['claim_sha256'],
                           control_proof_sha256=a['proof_sha256'], control_transcript=p['transcript'],
                           probes_per_cpu=a['probes'])
        row['verification_samples_per_cpu'] = len(times[0])
        summary(row, 'verify', times[0], '_ms')
        summary(row, 'i9_verify', times[1], '_ms')
        validate(all(value != '' and value is not None for value in row.values()), 'empty measurement')
        rows.append(row)
    validate(not zen and not intel, 'unexpected receipt')
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--join', type=Path, nargs=2, metavar=('ZEN5', 'I9'))
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if min(args.trials, args.repeats) < 3:
        parser.error('at least three warm proofs and three checks required')
    (join if args.join else measure)(args)
