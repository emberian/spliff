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
    return r["ops"]-(3 if r["mode"]=="core" else 0)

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
    size=2621440+36*r["m"]+72*r["rounds"]+128
    assert size==r["proofBytes"] and r["publicBytes"]==r["words"]*8*r["batch"]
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
        ["execute","pack_trace","B4","bind_bus","expand","J1","J2","Gram","alpha_foldW","foldV","bind_public","contract","rounds","tie","encode"]]
def comparison(r):
    a=med(r,"cpu","total")
    b=med(r,"metal","total")
    gbps=r["m"]*256/8/1e6/med(r,"metal","B4")
    cold=r["metal"]["cold"][1]
    return [name(r),f"{a/b:.2f}×",f"{med(r,'cpu','B4')/med(r,'metal','B4'):.2f}×",f"{gbps:.3f}",f"{cold:.2f}",f"{r['metal']['verify'][0][3]:.2f}"]
def summary():
    assert len(data)==5
    for r in data:
        for e in ("cpu","metal"):
            for t in r[e]["times"]:
                assert abs(sum(list(t.values())[:15])-t["total"])<0.1
    cases=[(r,e) for r in data for e in ("cpu","metal")]
    print("## Warm batches\n")
    table(["Batch","Engine","Prove ms","Range ms","Frames or tx/s","MHz","Check ms","Serial accepts/s"],[perf(r,e) for r,e in cases])
    print("## First call including setup and file I/O\n")
    table(["Batch","Engine","Setup ms","Prove ms","Frames or tx/s","MHz","Check ms","Serial accepts/s"],[cold(r,e) for r,e in cases])
    print("## Costs by stage\n")
    table(["Batch","Engine","Execute","Pack + trace","B4","Bind + bus","Expand","J1","J2","Gram","α + W′","V′","Bind + I/O fold","Contract","Rounds","Tie","Encode"],[meters(r,e) for r,e in cases])
    print("## Size and layout\n")
    table(["Batch","Lanes","W bits","Hash subset","V rows","W height","V height","Rounds","Public B","Proof B"],[shape(r) for r in data])
    print("## CPU to Metal ratios and Metal commitment bandwidth\n")
    table(["Batch","Total","B4","B4 GB/s","First proof ms","First check ms"],[comparison(r) for r in data])
    print("## SHA-256 of the compared wire files\n")
    table(["Batch","Statement","Proof"],[(name(r),"\u0060"+r['shaPublic']+"\u0060","\u0060"+r["shaProof"]+"\u0060") for r in data])
if __name__=="__main__":
    summary()
