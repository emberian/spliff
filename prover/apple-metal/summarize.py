"""Summarize each measured wall interval separately. Trial zero is warmup."""
import csv
import json
import statistics
from pathlib import Path
import sys

results = Path(__file__).resolve().parent / 'results'
if '--replay' in sys.argv:
    results /= 'replay'
summary = {}


def values(samples):
    assert samples and all(x > 0 for x in samples)
    return dict(median=statistics.median(samples), min=min(samples), max=max(samples), n=len(samples))


def rows(name):
    with (results / (name + '.log')).open() as stream:
        return list(csv.reader(stream))


legacy = rows('legacy')
assert any(r[0].startswith('PASS legacy SHA') for r in legacy)
for kind in ['LEGACY', 'DIRECT']:
    table = {}
    for tag, trial, name, elapsed in (r for r in legacy if r[0] == kind):
        if int(trial) > 0:
            table.setdefault(name, []).append(float(elapsed))
    summary[kind] = {name: values(ts) for name, ts in table.items()}
    for data in summary[kind].values():
        data['GBps'] = 29696 * 16384 / 8 / data['median'] / 1e6
        data['ops'] = 16384000 / data['median']

for work, n, bits, payload in [('sha',16384,27648,64), ('simon',65536,8704,16)]:
    text = rows(work)
    assert any(r[0].startswith('PASS ' + work + ' 524288') for r in text)
    assert any('identical CPU/Metal' in r[0] for r in text)
    assert sum(r[0].startswith('REJECT ') for r in text) == 13
    secondary = rows('reverse-' + work)
    assert any('identical CPU/Metal' in r[0] for r in secondary)
    first = [r for r in text if r[0]=='RUN' and int(r[3])>0]
    second = [r for r in secondary if r[0]=='RUN' and int(r[3])>0]
    assert len(first)==len(second) and all(a[2]!=b[2] and a[3]==b[3] for a,b in zip(first,second))
    text += secondary
    cols = next(r[4:] for r in text if r[0] == 'FIELDS')
    table = {}
    for r in text:
        if r[0] != 'RUN':
            continue
        trial = int(r[3])
        if trial in [0,-1,-2]:
            continue
        engine = 'continuous' if trial < -2 else r[2]
        data = dict(zip(cols, map(float,r[4:]), strict=True))
        data['projection'] = data['j1'] + data['j2']
        data['pass2'] = data['projection'] + data['gram']
        data['leaf'] = data['prove'] - data['stage1']
        data['sumcheck'] = data['contract'] + data['rounds']
        for name, x in data.items():
            table.setdefault(engine,{}).setdefault(name,[]).append(x)
    assert {len(t['total']) for t in table.values()} == {len(table['metal']['total'])}
    summary[work] = {}
    for engine, measurements in table.items():
        t = {metric: values(ts) for metric,ts in measurements.items()}
        for stage in ['commit','stage1','prove','total']:
            secs = t[stage]['median'] / 1000
            t[stage].update(ops=n/secs, GBps=n*bits/8/secs/1e9, payload_GBps=n*payload/secs/1e9)
        summary[work][engine] = t
    ver = rows('verify-' + work)
    assert any(r[0].startswith('ACCEPT ' + work) for r in ver)
    for tag, log in [('VERIFY',text),('STANDALONE',ver)]:
        summary[work][tag]={name:values([float(r[i]) for r in log if r[0]==tag and int(r[2])>0])
                            for i,name in enumerate(['decode','check','total'],3)}

(results/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for kind in ['LEGACY','DIRECT']:
    for engine,data in summary[kind].items():
        print(kind,engine,data)
for work in ['sha','simon']:
    for engine,t in summary[work].items():
        print(work,engine,' '.join(f"{k}={x['median']:.3f}" for k,x in t.items()))
        if 'commit' in t:
            print('commit', t['commit'])
        print('total',t['total'])
