"""Validate raw captures and regenerate the machine-readable and Markdown result tables."""
from pathlib import Path
import json
import statistics
import sys

base = Path(__file__).resolve().parent
shapes = {"sha16":("SHA-256 · 16K", 16384,27648),
          "sha64":("SHA-256 · 64K",65536,27648),
          "blake3":("BLAKE3 · 64K",65536,18944),
          "simon":("SIMON · 64K",65536,8704)}
full = '--gpu-only' not in sys.argv
gpu = (base/'gpu.log').read_text().splitlines()
cpu = (base/'cpu.log').read_text().splitlines() if full else []
def parse(lines,tag):
    return [a.split()[1:] for a in lines if a.startswith(tag+' ')]
def summarize(v):
    return dict(median=statistics.median(v),minimum=min(v),maximum=max(v))
def metric(s,k='median'):
    return s[k]
def series(lines,tag,k,m):
    keys=parse(lines,'FIELDS')[0][3:]
    values={int(i):list(map(float,t)) for shape,mode,i,*t in parse(lines,tag) if (shape,mode)==(k,m) and int(i)>0}
    assert len(values)==(7 if tag=='RUN' else 5), (tag,k,m,len(values))
    assert sorted(values)==list(range(1,len(values)+1))
    for v in values.values():
        assert len(v)==len(keys)
        if tag=='RUN':
            assert abs(sum(v[:13])-v[-1])<0.001
            assert abs(sum(v[:8])-v[-2])<0.001
        else:
            # Includes function exit and destruction of verifier temporaries.
            assert v[-1]>=sum(v[:6])-0.001
    result={key:summarize([v[i] for v in values.values()]) for i,key in enumerate(keys)}
    if tag=='VERIFY':
        result['outside_stage_timers']=summarize([v[-1]-sum(v[:6]) for v in values.values()])
    return result,len(values)
def span(s,prec=2):
    return f"{s['median']:.{prec}f} [{s['minimum']:.{prec}f}–{s['maximum']:.{prec}f}]"
def output(header, rows, left=1):
    return '\n'.join(['| '+' | '.join(row)+' |' for row in [header,[':---']*left+['---:']*(len(header)-left)]+rows])
micro = {}
for k,test,*vals in parse(gpu,'MICRO'):
    assert len(vals)>=5
    micro.setdefault(k,{})[test]=summarize(list(map(float,vals)))
wires={k+m:(int(n),h,int(bits.split('=')[1])) for k,m,n,h,bits in parse(gpu,'WIRE')}
assert len(wires)==8
assert len(parse(gpu,'TRACE'))==4
schools = parse(gpu, 'SCHOOL')
assert len(schools) == 5
rank = int(schools[0][2]) // (2 * 256 * 256)
assert rank in (7, 8) and all(int(s[2]) == rank * 2 * 256 * 256 for s in schools)
assert len(parse(gpu,'CROSS'))==8 and len(parse(gpu,'PROJECTION'))==len(parse(gpu,'GRAM'))==4
if full:
    for k,m,n,h in parse(cpu,'READ'):
        assert wires[k+m][:2]==(int(n),h)
    assert len(parse(cpu,'READ'))==cpu.count('VERIFIED')==8
    assert len(parse(cpu,'REJECT'))==8*12, len(parse(cpu,'REJECT'))
    assert len(parse(cpu,'INNER'))==8 and 'CPU COMPLETE' in cpu
    for mode in 'AB':
        checks = [fields[-1] for fields in parse(cpu,'INNER') if fields[0]==mode]
        assert checks == ['V4+V5','V6','V7','V7']
    assert sum('product-preserving-swap at transpose' in line for line in cpu)==8
    assert sum('isolated AW, JW, public output, integer sum and integer Gram faults' in line for line in cpu)==8
reference=gpu
original_micro=micro
second = '--replay' in sys.argv
if second:
    gpu=(base/'replay.log').read_text().splitlines()
    assert len(parse(gpu,'IDENTICAL'))==8
    assert parse(gpu,'WIRE')==parse(reference,'WIRE')
    micro={'67M':original_micro['67M']}
    for k,test,*vals in parse(gpu,'MICRO'):
        assert len(vals)>=5
        micro.setdefault(k,{})[test]=summarize(list(map(float,vals)))
modes={}
prior={'sha16':(284.701894,103.762317),'sha64':(1060.978164,411.801668),'blake3':(718.794856,287.733826)}
speed=[];opt=[];setup=[]; gram2=[]; throughput=[]

summary=[];stages=[];tail=[];ver=[];gram=[];proj=[];commit=[];sweep=[];wire=[]
for k,(name,bits,n) in shapes.items():
    mm=micro[k]
    gram_winner=next(a[1] for a in parse(gpu,'GRAM') if a[0]==k)
    tested=['pop64','imma','bmma']+(['vec2048','vec1024'] if second else [])
    assert mm[gram_winner]['median']==min(mm[g]['median'] for g in tested)
    assert next(a[1] for a in parse(gpu,'PROJECTION') if a[0]==k)==min(('imma','bmma'),key=lambda name:mm['J1_'+name]['median'])
    best_tile=min(('64','128','256'),key=lambda n:mm['B4_'+n]['median'])
    assert next(a[1] for a in parse(gpu,'TILE') if a[0]==k)==best_tile
    gram.append([name]+[span(mm[o],3) for o in ('pop64','imma','bmma')])
    if second:
        gram2.append([name]+[span(mm[o],3) for o in ('vec2048','vec1024')]+[gram_winner])
    proj.append([name]+[span(mm[o]) for o in ('J1_imma','J1_bmma')]+[f"{metric(mm['J1_imma'])/metric(mm['J1_bmma']):.2f}×"])
    commit.append([name]+[span(mm[o]) for o in ('B4_64','B4_128','B4_256')]+[next(a[1] for a in parse(gpu,'TILE') if a[0]==k)])
    M=n*bits//256
    for m in 'AB':
        key=k+m
        size,h,rounds=wires[key]
        assert rounds==(M-1).bit_length()
        width = 2 * rank * 256 if m == 'A' else 1536
        assert size == 36*M + 72*rounds + 48 + 2*256**2*4 + width*256*4
        row=[name,m]
        run,ng=series(gpu,'RUN',k,m)
        rate=bits*1000/metric(run['total'])
        t=metric(run['total'])
        one=metric(run['AW'])
        throughput.append(row+[f"{bits*n/one/1e6:.2f}",f"{bits*n/8/t/1e6:.3f}", f"{100*one/t:.1f}%", f"{2*1536*bits*n/one/1e9:.2f}" if m=='B' else '—'])
        if k in prior:
            ref=prior[k][m=='B']
            speed.append(row+[f"{ref:.2f}",f"{t:.2f}",f"{ref/t:.2f}×"])
        if second:
            old,_=series(reference,'RUN',k,m)
            def last(lines):
                return summarize([sum(map(float,item[11:16])) for item in parse(lines,'RUN') if item[0]==k and item[1]==m and int(item[2])>0])
            opt.append(row+[span(old['total']),span(run['total']),f"{metric(old['total'])/t:.3f}×",f"{metric(last(reference)):.2f}",f"{metric(last(gpu)):.2f}"])
        _,_,elapsed,free=next(z for z in parse(gpu,'SETUP') if z[:2]==[k,m])
        setup.append(row+[f'{float(elapsed):,.1f}',f'{int(free.split("=")[1]):,}'])

        entry=dict(rank=rank,gram=gram_winner,b4_tile=int(best_tile) if m=="A" else None,count=bits,bits_per_instance=n,rows=M,rounds=rounds,wire_bytes=size,wire_fingerprint=h,gpu_ms=run,gpu_trials=ng,operations_per_second=rate)
        if second:
            entry['reference_ms']=old
        summary.append(row+[span(run['total']),f"{rate:,.0f}",span(run['throughW']),f"{size:,}"])
        stages.append(row+[f"{metric(run[o]):.3f}" for o in ('trace','AW','bindCJ','J1','J2','gram','bindYG','foldW')])
        tail.append(row+[f"{metric(run[o]):.3f}" for o in ('foldVIO_hashZ','SC','tie','drain','encode')])
        sweep.append(row+[span(run['AW']),span(run['foldW']),span(run['SC']),span(run['tie'])])
        wire.append(row+[f'{size:,}',f'`{h}`'])
        if full:
            r,nv=series(cpu,'VERIFY',k,m)
            entry.update(cpu_ms=r,cpu_trials=nv)
            ver.append(row+[span(r['total'],1)]+[f"{metric(r[o]):.1f}" for o in ('decode','replay','tie','AW','JW','integer')])
        modes[key]=entry
tables={
    'setup':output(['Workload','Mode','Setup ms','Free MiB after setup'],setup,2),
    'speed':output(['Workload','Mode','Prior ms','Native ms','Prior / native'],speed,2),
    'throughput':output(['Workload','Mode','AW Gbit/s','Packed GB/s','AW share','Mode B effective TOPS'],throughput,2),
    'end': output(['Workload','Mode','Prove ms','Instances/s','Through W′ ms','Wire bytes'],summary,2),
    'stage':output(['Workload','Mode','Trace','AW','Bind C + J','J₁','J₂','Gram','Bind Y,G','W′'],stages,2),
    'leaf':output(['Workload','Mode','Hash W′ + folds + target','Sumcheck','Transpose','Wait','Encode'],tail,2),
    'gram':output(['Workload','AND + POPC','INT8 IMMA','Scalar-load binary MMA'],gram),
    'j':output(['Workload','INT8 IMMA','Binary MMA','Ratio'],proj),
    'tiles':output(['Workload','64 rings','128 rings','256 rings','Selected'],commit),
    'ranges':output(['Workload','Mode','AW','W′','Sumcheck','Transpose'],sweep,2),
    'micro':output(['67,108,864 bits','Time in ms'],[[o,span(v,3)] for o,v in micro['67M'].items()]),
    'wire':output(['Workload','Mode','Bytes','BLAKE3 fingerprint'],wire,2)}
if second:
    tables['opt']=output(['Workload','Mode','First run ms','Replay ms','Ratio','First tail','Replay tail'],opt,2)
    tables['gram2']=output(['Workload','Vector 2,048','Vector 1,024','Selected'],gram2)
if full:
    tables['verify']=output(['Workload','Mode','Verify ms','Decode','Replay','Tie','AW′','JW′','Integer'],ver,2)
    (base/'summary.json').write_text(json.dumps(dict(workloads=modes,micro_ms=micro,reference_micro_ms=original_micro),indent=2)+'\n')
    (base/'tables.md').write_text('\n\n'.join('## '+k+'\n\n'+v for k,v in tables.items())+'\n')
print('\n\n'.join(tables[x] for x in tables if x!='wire'))
