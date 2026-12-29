"""Validate the run ledger and generate full timing and memory tables."""
import csv
import hashlib
from itertools import product
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1] if len(sys.argv)>1 else 'results')

def read(name):
    with (root/name).open(newline='') as file:
        return list(csv.DictReader(file))

def check(ok, *context):
    if not ok:
        raise ValueError(context)

rows = read('runs.csv')
bad = read('faults.csv')
works = ('sha','simon')
backends = ('cpu','metal')
arms = ('A','B','C','BW')
names = {'sha':'SHA-256','simon':'SIMON'}
check(len(rows)==96 and len(bad)==48, 'incomplete series',len(rows),len(bad))
check((root/'checks.log').read_text().count('DENSE,')==6,'dense tests')
check((root/'checks.log').read_text().count('TRACE,')==2,'trace checks')
def dim(r):
    return r['work'],r['backend'],r['arm']
def at(work,backend,arm):
    return [r for r in rows if dim(r)==(work,backend,arm) and r['trial']!='0']
def numbers(group,field):
    return [float(r[field]) for r in group]
def mid(group,field):
    return median(numbers(group,field))
def factors(g,h,field):
    return [x / y for x,y in zip(numbers(g,field),numbers(h,field),strict=True)]
def spread(x,places=2):
    return f'{median(x):.{places}f} [{min(x):.{places}f}–{max(x):.{places}f}]'
def ops(w):
    return 16384 if w=='sha' else 65536

for w in works:
    data=[r for r in rows if r['work']==w]
    check(len({(r['C'],r['Y']) for r in data})==1,'prefix',w)
    check(len({r['wire'] for r in data if r['arm'] in ('A','BW')})==1,'weighted protocols',w)
    for a in arms:
        check(len({r['wire'] for r in data if r['arm']==a})==1,'repeatability',w,a)
for w,b,a in product(works,backends,arms):
    full=[r for r in rows if dim(r)==(w,b,a)]
    check([r['trial'] for r in full]==list('012345'),'trials',w,b,a)
    n,d=(1769472,21) if w=='sha' else (2228224,22)
    wire=2359296+36*n+(262144+d*72+48 if a=='C' else (d+8)*72+6144)
    for r in full:
        check(r['result']=='ACCEPT' and r['tied']=='1' and int(r['bytes'])==wire,'receipt',r)
        check(int(r['position'])==(arms.index(a)-int(r['trial'])-(b=='metal')-2*(w=='simon'))%4,'rotation',r)
        for total,fields in [('prove',['common','gate','encode']),('common',['trace','commit','projection']),
                             ('verify',['decode','checks'])]:
            check(abs(float(r[total])-sum(float(r[k]) for k in fields))<0.00001,'timing',total,r)
        check(float(r['gate'])+.00001>=sum(float(r[k]) for k in ['early','late','fold','tie']),'gate',r)
        check(int(r['resident'])>0 and int(r['footprint'])>0 and ((int(r['gpu'])>0)==(b=='metal')),'memory',r)
    faults=[r for r in bad if dim(r)==(w,b,a)]
    check(sorted(x['fault'] for x in faults)==['V','Wprime','round'],'fault coverage',w,b,a)
    for x in faults:
        check(x['wire']!=full[0]['wire'] and x['verdict'] in ('sumcheck','transpose','integer','commitment','projection'),'fault',x)
        if x['fault']=='V':
            check(x['verdict']=='transpose','semantic fault',x)
for line in (root/'sources.sha256').read_text().splitlines():
    sha,name=line.split(' ',1)
    if name=='bench': continue  # Recompilation can change the executable.
    check(hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,'source changed',name)

out=[]
def table(header):
    out.append('')
    out.append('| '+' | '.join(header)+' |')
    out.append('|:---|'+'---:|'*(len(header)-1))
def row(*cells):
    out.append('| '+' | '.join(str(v) for v in cells)+' |')

out.extend(['# Timing and memory detail','',
    'Each row covers five warm receipts. Brackets give the minimum and maximum around the median. '
    'Wall times are milliseconds. Rates divide the batch size by median prove time. '
    'The verifier runs in a separate CPU process. Its rows are split by producer to show run variation.',
    '', '## Warm results'])
table(['Work / path / arm','Prove','Operations/s','Gate reduction','Standalone verify','Proof bytes'])
for w,b,a in product(works,backends,arms):
    g=at(w,b,a)
    row(f'{names[w]} / {b} / {a}',spread(numbers(g,'prove')),f"{1000*ops(w)/mid(g,'prove'):,.0f}",
        spread(numbers(g,'gate')),spread(numbers(g,'verify')),f"{int(g[0]['bytes']):,}")
out.extend(['','## Paired time ratios','',
    'Each ratio divides the named arm’s time by C’s time in the same workload, backend and trial. '
    'Above one favors C. These are medians of five ratios.'])
table(['Work / path','A / C prove','B / C prove','BW / C prove','A / C gate','B / C gate','BW / C gate'])
for w,b in product(works,backends):
    row(f'{names[w]} / {b}',*(spread(factors(at(w,b,a),at(w,b,'C'),metric),3)
                           for metric in ('prove','gate') for a in ('A','B','BW')))
out.extend(['','## Sensitivity to shared work','',
    'Each trial below uses the median common-prefix time across A, B, C and BW as a common estimate, '
    'then adds each arm’s own measured gate and encoding intervals. These are estimates in milliseconds. '
    'Use the measured times above for throughput. Win counts use the original paired measurements.'])
table(['Work / path','A adjusted','B adjusted','C adjusted','BW adjusted','B faster than C, prove','B faster than C, gate'])
for w,b in product(works,backends):
    groups=[at(w,b,a) for a in arms]
    prefixes=[median(float(x['common']) for x in block) for block in zip(*groups,strict=True)]
    adjusted=[median(t+float(x['gate'])+float(x['encode']) for t,x in zip(prefixes,g,strict=True)) for g in groups]
    row(f'{names[w]} / {b}',*(f'{x:.2f}' for x in adjusted),
        *(str(sum(f<1. for f in factors(groups[1],groups[2],metric)))+'/5' for metric in ('prove','gate')))
out.extend(['','## Stage medians','',
    'Projection includes binding the public data and C and expanding both maps. '
    'Early covers the first four weighted rounds and lookup preparation for A and BW, the Hamming pass through '
    'field expansion for B, or Gram through sampling Alpha for C. Late covers the remaining sumcheck for A, '
    'B and BW. For C it includes the V fold, mixer, public fold, target, contraction and leaf. '
    'Small binding and public-fold intervals in A, B and BW enter the gate total directly. '
    'Independent stage medians need not add up.'])
fields=['trace','commit','projection','common','early','late','fold','tie','encode','decode','checks']
table(['Work / path / arm',*fields])
for w,b,a in product(works,backends,arms):
    g=at(w,b,a)
    row(f'{names[w]} / {b} / {a}',*(f'{mid(g,k):.2f}' for k in fields))
out.extend(['','## Per-prover memory in MiB','',
    'Each arm has a separate persistent process. Values are maxima of snapshots after warm proofs. '
    'Resident and physical peaks include process setup and warmup. Metal allocation measures resources '
    'at the snapshot. These counters overlap on unified memory and must not be summed.'])
table(['Work / path / arm','Resident peak','Physical footprint peak','getrusage peak','Metal allocated'])
for w,b,a in product(works,backends,arms):
    g=at(w,b,a)
    row(f'{names[w]} / {b} / {a}',*(f'{max(numbers(g,k))/2**20:.1f}' for k in ['resident','footprint','rss','gpu']))
out.extend(['','## Faults by verifier outcome','',
    'Each cell is the first check to reject the altered receipt. The V fault recomputes a proof '
    'with one changed bit. The remaining faults alter the serialized bytes.'])
table(['Work / path / arm','V','Round 8','W′'])
for w,b,a in product(works,backends,arms):
    f={x['fault']:x['verdict'] for x in bad if dim(x)==(w,b,a)}
    row(f'{names[w]} / {b} / {a}',f['V'],f['round'],f['Wprime'])
(root/'DETAIL.md').write_text('\n'.join(out)+'\n')
print('Validated 80 measured + 16 warmup receipts and 48 fault rejections.')
print('\n'.join(out[:34]))
