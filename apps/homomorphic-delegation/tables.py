#!/usr/bin/env python3
"""Validate the run logs and print the measured tables."""
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parent
NAMES = {'sha': 'SHA-256', 'simon': 'SIMON'}
OPS = {'sha': 16384, 'simon': 65536}


def log(mode, work):
    return (ROOT / 'results' / f'{mode}-{work}.log').read_text()


def lines(raw, token):
    return [line.split(',') for line in raw.splitlines() if line.startswith(token + ',')]


def table(head, rows):
    def row(values):
        return '| ' + ' | '.join(map(str, values)) + ' |'
    return '\n'.join([row(head.split('/')), row(['---'] * (1 + head.count('/'))), *map(row, rows)])


def read_timings(raw):
    return list(map(float, re.findall(r'decode_verify_ms=([0-9.]+) ACCEPT', raw)))


def headline():
    rows = []
    for work, name in NAMES.items():
        blind, = lines(log('seed',work), 'BLIND')
        delta = [r for r in lines(log('delta',work), 'DELTA') if int(r[2]) and int(r[3]) == 1]
        def gain(field):
            def sample(kind):
                return median(float(r[field]) for r in delta if r[4] == kind)
            return sample('cold') / sample('inc')
        raw = log('stream',work)
        settle, = lines(raw, 'SETTLE')
        live = median(float(r[-1]) for r in lines(raw,'LIVE'))
        rows.append([name, f'{float(blind[7])/1000:.2f} s', f'{gain(6):.1f}×', f'{gain(10):.2f}×',
                     f'{live:.2f} ms', f'{float(settle[-1]):.2f} ms'])
    return table('Circuit/Seeded client/C gain, 1 dirty/Proof gain, 1 dirty/Live median/Settlement per batch',
                 rows)


def blind_tables():
    client, gpu = [], []
    for work, name in NAMES.items():
        for mode in ('seed', 'tape'):
            raw = log(mode, work)
            assert 'bins=50625 each=1' in raw and 'whole proof equal' in raw
            assert 'REJECT worker=2' in raw and 'REJECT sumcheck' in raw
            assert f'PASS reference {work}.proof' in raw
            assert f'ACCEPT {work} ' in raw and 'apple-metal/bench' in raw
            one, = lines(raw, 'BLIND')
            data = list(map(float, one[3:]))
            split, add, fs, lift, total, workers, leaf, local, ratio = data
            assert abs(split + add + fs + lift - total) < .001
            verify, = read_timings(raw)
            client.append([name, mode, *(f'{v:,.2f}' for v in (split, add, fs, lift, total, local)),
                           f'{ratio:.3f}×', f'{verify:.2f}'])
            rows = [list(map(float, r[4:])) for r in lines(raw, 'WORKER')]
            assert len(rows) == 3 and abs(sum(v[-1] for v in rows) - workers) < .001
            gpu.append([name, mode, *(f'{sum(v[i] for v in rows):,.1f}' for i in range(5)),
                        ' · '.join(f'{v[-1]:,.1f}' for v in rows), f'{workers:,.1f}', f'{leaf:,.1f}'])
    return {
        'client': table('Circuit/Masks/Split/Add C Y G/FS/Lift Z/Client/Local/Local ÷ client/Verify', client),
        'gpu': table('Circuit/Masks/Expand/B4/Affine + Gram/Bin1²/Fold/Workers 1 · 2 · 3/Sum/Leaf', gpu),
    }


def delta_tables():
    updates, phases = [], []
    for work, name in NAMES.items():
        raw = log('delta', work)
        assert 'PASS empty update' in raw and 'PASS one record' in raw
        times = read_timings(raw)
        assert len(times) == 5
        records = lines(raw, 'DELTA')
        assert raw.count('U W V wire=equal') == len(records) // 2
        for d, check in zip((256, 64, 16, 4, 1), times):
            rows = [r for r in records if int(r[2]) and int(r[3]) == d]
            inc = [r for r in rows if r[4] == 'inc']
            cold = [r for r in rows if r[4] == 'cold']
            pairs = d * (513 - d) // 2
            assert len(inc) == len(cold) and all(int(r[12]) == pairs for r in inc)
            def med(data, index):
                return median(float(r[index]) for r in data)
            base, elapsed = med(cold, 10), med(inc, 10)
            updates.append([name, d, f'{100*d/256:.6g}%', f'{base:.2f}', f'{elapsed:.2f}',
                            f'{base/elapsed:.2f}×', f'{OPS[work] * 1000/elapsed:,.0f}',
                            f'{d * OPS[work] * 1000/(elapsed*256):,.0f}', f'{check:.2f}'])
            phases.append([name, d, f'{pairs:,}', f'{med(cold,6):.2f}', f'{med(inc,6):.2f}',
                           f'{med(cold,6)/med(inc,6):.1f}×', f'{med(inc,7):.2f}',
                           f'{med(inc,8):.2f}', f'{med(inc,9):.2f}'])
    return {
        'updates': table('Circuit/Dirty/Share/Full ms/Delta ms/Gain/Batch ops·s⁻¹/Changed ops·s⁻¹/Verify ms',
                         updates),
        'phases': table('Circuit/Dirty/Pairs/Full C/Delta C/C gain/Delta G/Projection/Folds + leaf', phases),
    }


def stream_tables():
    live, settle, faults = [], [], []
    for work, name in NAMES.items():
        raw = log('stream', work)
        assert f'ACCEPT epochs=16 ops={OPS[work]} openings=1 sumchecks=1' in raw
        assert 'epoch=11 pre-anchor' in raw and 'epoch=-1 cause=sumcheck' in raw
        rows = lines(raw, 'LIVE')
        assert [int(r[2]) for r in rows] == list(range(16))
        samples = list(zip(*(list(map(float, r[3:])) for r in rows)))
        total = samples[-1]
        live.append([name, OPS[work]//16, *(f'{median(v):.2f}' for v in samples),
                     f'{min(total):.2f}–{max(total):.2f}'])
        row, = lines(raw, 'SETTLE')
        verify, = lines(raw, 'VERIFY_STREAM')
        assert int(row[6]) == 16*int(row[4]) + int(row[5]) + 72*int(row[2]) + 48
        settle.append([name, row[2], f'{int(row[6]):,}', f'{float(row[8]):.2f}', f'{float(row[11]):.2f}',
                       f'{float(row[12]):.2f}', f'{(sum(total)+float(row[11]))/16:.2f}',
                       f'{float(verify[-1]):.2f}', f'{float(verify[-1])/16:.2f}'])
        direct = re.search(r'touched=1 checkpoint_ms=([.0-9]+)', raw)[1]
        scans = [re.search(r'REJECT epoch=11 cause=' + reason + r' .*scan_ms=([.0-9]+)', raw)[1]
                 for reason in ('checkpoint', 'commitment')]
        faults.append([name, *(f'{float(v):.3f}' for v in [direct, *scans])])
    return {
        'live': table('Circuit/Ops/Trace/B4/Bin1² + Gram/Bind + fold/From W,V/Total/Total range', live),
        'settle': table('Circuit/Rounds/Receipt bytes/SC ms/Settle ms/Settle ÷ 16/Live + settle mean/'
                        'Verify ms/Verify ÷ 16', settle),
        'faults': table('Circuit/Indexed check ms/Scan to changed Gram ms/Scan to changed Z ms', faults),
    }


if __name__ == '__main__':
    tables = {'headline': headline(), **blind_tables(), **delta_tables(), **stream_tables()}
    print('\n\n'.join(tables.values()))
