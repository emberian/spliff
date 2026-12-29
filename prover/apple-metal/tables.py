import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
results = root / 'results'
if '--replay' in sys.argv:
    results /= 'replay'
s = json.loads((results / 'summary.json').read_text())
def time(d):
    return f"{d['median']:.3f}"
def span(d):
    return f"{d['min']:.3f}–{d['max']:.3f}"
workloads = [('sha','SHA-256'), ('simon','SIMON128/128')]
print('''| Same-height B4 comparison | Warm ms | Range ms | Packed GB/s | Compressions/s |
|---|---:|---:|---:|---:|''')
for k,tag in [('DIRECT','Direct'),('LEGACY','Rotation')]:
    for engine in ['rust','lazyLocal8','commit8','lazy8','compact8']:
        if engine not in s[k]:
            continue
        t = s[k][engine]
        print(f"| {tag} · `{engine}` | {time(t)} | {span(t)} | {t['GBps']:.4f} | {t['ops']:,.0f} |")
print('''
| Batch | Engine | B4 ms | B4 GB/s | Through W′ ms | Through encoding ms | Range ms | Operations/s | Packed GB/s | Payload GB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for k,tag in workloads:
    for e,name in [('cpu','CPU'),('metal','Metal'),('continuous','Metal consecutive')]:
        t=s[k][e]
        j,c=t['total'],t['commit']
        print(f"| {tag} | {name} | {time(c)} | {c['GBps']:.4f} | {time(t['stage1'])} | {time(j)} | {span(j)} | {j['ops']:,.0f} | {j['GBps']:.4f} | {j['payload_GBps']:.6f} |")
print('''
| Host interval, ms | SHA CPU | SHA Metal | SIMON CPU | SIMON Metal |
|---|---:|---:|---:|---:|''')
for key, title in [
('trace','Generate and check packed W,V'),('commit','B4 with final reduction'),('fs1','Bind statement and C, derive J'),('j1','First projection'),('j2','Second projection with layout conversion'),('gram','Gram, including symmetry fill'),('fs2','Bind Y,G and draw Alpha'),('fold','Fold W'),('stage1','Cumulative through W′'),('vfold','Fold V'),('bind','Bind W′, mixers, target and public fold'),('contract','Contract both padded factors'),('rounds','Quadratic rounds and Fiat–Shamir'),('sumcheck','Contraction and rounds together'),('tie','Prover transpose and both terminal checks'),('leaf','All work after W′ through transpose'),('prove','Cumulative before encoding'),('encode','Encode contiguous proof'),('total','Cumulative through encoding')]:
    print('| ' + title + ' | ' + ' | '.join(time(s[k][e][key]) for k,_ in workloads for e in ('cpu','metal')) + ' |')
print('''
| Standalone verifier | Proof bytes | Decode ms | Checks ms | Total ms | Range ms | Operations/s |
|---|---:|---:|---:|---:|---:|---:|''')
for k,tag in workloads:
    t=s[k]['STANDALONE']
    n=(root / (k+'.proof')).stat().st_size
    ops=(16384 if k=='sha' else 65536)*1000/t['total']['median']
    print(f"| {tag} | {n:,} | {time(t['decode'])} | {time(t['check'])} | {time(t['total'])} | {span(t['total'])} | {ops:,.0f} |")
