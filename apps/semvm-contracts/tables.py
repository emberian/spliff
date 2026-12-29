#!/usr/bin/env python3
"""Derive throughput and wire tables from one recorded bench.py run."""
import json
import sys
from statistics import median
from pathlib import Path

folder=Path(sys.argv[1] if len(sys.argv)>1 else "results/replay")
data=json.loads((folder/"matrix.json").read_text())
def name(r):
    label=dict(sem="SemVm",spl="SPL",evm="WETH9",core="Core")[r["mode"]]
    return f"{label} {r['batch']:,}"

def runs(r,engine):
    return r[engine]["times"][1:]
def med(r,engine,*fields):
    return median(sum(x[k] for k in fields) for x in runs(r,engine))
def verify(r):
    return median(a[2] for a in r["metal"]["verify"][1:])
def ops(r):
    return r["ops"]

def perf(r,e):
    total=med(r,e,"total")
    rates=[t["total"] for t in runs(r,e)]
    freq=1000*r["batch"]/total
    check=verify(r)
    return (name(r),e.upper() if e=="cpu" else "Metal",f"{total:.2f}",f"{min(rates):.2f}–{max(rates):.2f}",
            f"{freq:,.0f}",f"{ops(r)*freq/1e6:.4f}",f"{check:.2f}",f"{r['batch']*1000/(total+check):,.0f}")

def cold(r,e):
    v=r[e]["verify"][0][3]
    t=r[e]["cold"][1]
    freq=1000*r["batch"]/t
    return (name(r),e.upper() if e=="cpu" else "Metal",f"{r[e]['cold'][0]:.2f}",f"{t:.2f}",f"{freq:,.0f}",
            f"{ops(r)*freq/1e6:.4f}",f"{v:.2f}",f"{r['batch']*1000/(t+v):,.0f}")
def shape(r):
    assert 0 < r["proofBytes"] < 1 << 24 and r["publicBytes"]>64
    return [name(r)]+[f"{r[k]:,}" for k in ("lanes","w","hashes","v","m","vm","rounds","publicBytes","proofBytes")]
def table(head,rows):
    print("| "+" | ".join(head)+" |")
    print("|---|"+"---:|"*(len(head)-1))
    for row in rows:
        assert len(row)==len(head)
        print("| "+" | ".join(row)+" |")
    print()
def meters(r,e):
    return [name(r),e]+[f"{med(r,e,*s.split()):.2f}" for s in
        ["execute","pack_trace","Gram","opening"]]
def summary():
    assert len(data)==5 or (len(data)==1 and data[0]["mode"]=="core" and data[0]["lanes"]==256)
    for r in data:
        for e in ("cpu","metal"):
            for t in r[e]["times"]:
                assert abs(sum(list(t.values())[:4])-t["total"])<0.1
    cases=[(r,e) for r in data for e in ("cpu","metal")]
    print("## Warm batches\n")
    table(["Batch","Engine","Prove ms","Range ms","Frames or tx/s","MHz","Check ms","Serial accepts/s"],[perf(r,e) for r,e in cases])
    print("## First call including setup and file I/O\n")
    table(["Batch","Engine","Setup ms","Prove ms","Frames or tx/s","MHz","Check ms","Serial accepts/s"],[cold(r,e) for r,e in cases])
    print("## Costs by stage\n")
    table(["Batch","Engine","Execute","Pack + trace","Gram","Opening"],[meters(r,e) for r,e in cases])
    print("## Size and layout\n")
    table(["Batch","Lanes","W bits","Hash subset","V rows","W height","V height","Rounds","Public B","Proof B"],[shape(r) for r in data])
    print("## SHA-256 of the compared wire files\n")
    table(["Batch","Statement","Proof"],[(name(r),"\u0060"+r['shaPublic']+"\u0060","\u0060"+r["shaProof"]+"\u0060") for r in data])
if __name__=="__main__":
    summary()
