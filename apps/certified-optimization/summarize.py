#!/usr/bin/env python3
"""Recompute warm medians and crossover rates from the saved logs."""
import csv
import json
import re
import sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'results')
with (root/'rv64im.csv').open() as f:
    rv = {r['family']: {k: float(v) if k=='median' else int(v)
                       for k,v in r.items() if k!='family'} for r in csv.DictReader(f)}
assert set(rv)=={'auction','flow','ilp'}
report = {}
for name, trace in rv.items():
    log = (root/(name+'.log')).read_text().splitlines()
    setup = next(x for x in log if x.startswith('SETUP '))
    dims = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',setup)}
    assert dims['count']==trace['n']
    cols = next(x for x in log if x.startswith('FIELDS,')).split(',')[4:]
    passed = next(x for x in log if ' CPU==Metal ' in x)
    digest = passed.split('hash=')[1].split()[0]
    assert f"ACCEPT {name} bytes={dims['proof']} digest={digest}" in log
    assert any('packed integer equations' in x for x in log)
    rejected = [x for x in log if x.startswith('REJECT '+name+' regenerated ')]
    assert len(rejected)==(3 if name=='ilp' else 4)
    samples = {k:[] for k in ['cpu','metal','verify']}
    for line in log:
        parts=line.split(',')
        if parts[0]=='RUN' and int(parts[3])>0:
            samples[parts[2]].append(dict(zip(cols,map(float,parts[4:]),strict=True)))
        if parts[0]=='STANDALONE' and int(parts[2])>0:
            samples['verify'].append(dict(zip(['decode','verify','total'],map(float,parts[3:]),strict=True)))
    n=len(samples['metal'])
    assert n and all(len(vals)==n for vals in samples.values())
    times = {engine:{col:median(row[col] for row in rows) for col in rows[0]}
             for engine,rows in samples.items()}
    hz = {k:dims['count']*1000/t['total'] for k,t in times.items()}
    metal = times['metal']['total']
    report[name]=dict(dimensions=dims,proof_digest=digest,rv64im=trace,warm_trials=n,ms=times,
                      throughput=hz,metal_over_cpu=times['cpu']['total']/metal,
                      retired_per_instance=trace['retired']/trace['n'],
                      crossover_rv_instructions_per_second=trace['retired']*1000/metal,
                      crossover_bits_per_instruction=dims['committed']*trace['n']/trace['retired'],
                      committed_Gbit_s=hz['metal']*dims['committed']/1e9,
                      gram_input_Gbit_s=trace['n']*dims['rows']/times['metal']['gram']/1e6,
                      commitment_bits=dims['committed']*trace['n'])
    print(name, 'median ms', {k:round(t['total'],3) for k,t in times.items()},
          'per second', {k:round(v) for k,v in hz.items()})
(root/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
