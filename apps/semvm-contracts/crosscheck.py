#!/usr/bin/env python3
"""Regenerate the recorded statements and audit public outputs using Python integers."""
from pathlib import Path
import hashlib
import json
import struct
import subprocess
import sys

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/replay")
anvil = json.loads(Path("fixtures/weth9-transfer-anvil.json").read_text())
token = struct.unpack("<4Q",bytes.fromhex("06ddf6e1d765a193d9cbe146ceeb79ac1cb485ed5f5b37913a8cf5857eff00a9"))

def u256(r,k):
    return sum(r[k+j] << (64*j) for j in range(4))

def audit(mode,t,r):
    if mode=="sem":
        assert len(r)==33 and r[0]==1 and r[1]>0
        assert r[8]*r[9]==r[10]<r[1] and not r[11] and r[2]==r[1]-r[10]
        assert r[3]+r[4]==r[5]+r[6]+r[7]
        assert r[17:21]==r[25:29] and r[21:25]==r[29:33]
        return r[3]+r[4]>=1<<64
    if mode=="spl":
        assert r[1:5]==r[48:52]==r[53:57] and r[5:9]==r[85:89]
        assert r[23:27]==r[44:48]==r[75:79]==token
        assert r[0] and r[31] and r[52] and r[89]!=355
        assert r[90:100]==(4,0x100ff,255,0x100ff,0x1ff,10,12,165,82,165)
        assert r[14]>>32&65535==1 and r[66]>>32&255==1
        assert r[37]>>32&65535==256+r[84] and r[10]&255==0
        assert r[27:31]!=r[79:83] and r[100]-r[101]==105
        assert r[9]-r[83]==r[102] and r[61]+r[83]==r[103]
        assert r[104:108]==(r[9],r[61],r[102],r[103])
        return 0
    amount=u256(r,8)
    assert r[16]==0xa9059cbb and not u256(r,12) and r[17]-r[18]==12862 and r[19]==1
    assert u256(r,28)-amount==u256(r,36) and (u256(r,32)+amount)%(1<<256)==u256(r,40)
    assert r[20:44]==r[44:68] and r[28:32]==r[68:72]
    if mode=="core":
        assert r[0:8]==r[20:28]==r[44:52]
    if t==0:
        tx=anvil["tx"]
        assert u256(r,0)==int(tx["from"],16)
        assert tx["input"]==f"0x{r[16]:08x}{u256(r,4):064x}{amount:064x}"
        for part,off in (("pre",28),("post",36)):
            for j,v in enumerate(anvil[part]["storageProof"]):
                if mode=="evm":
                    assert int(v["key"],16)==u256(r,20+j*4)
                assert int(v["value"],16)==u256(r,off+j*4)
        calldata=bytes.fromhex(tx["input"][2:])
        assert int(anvil["receipt"]["gasUsed"],16)==21000+sum(16 if x else 4 for x in calldata)+r[17]
    return amount >= 1<<192

assert __debug__
for batch in json.loads((folder/"matrix.json").read_text()):
    mode = batch["mode"]
    raw = subprocess.check_output(["./test","records",mode,str(batch["batch"])])
    n,hidden = {"sem":(33,{2,3,4,5,6,8,9,10,11}),
                "spl":(108,{9,61,*range(102,108)}),
                "evm":(72,{*range(28,44),*range(52,72)}),
                "core":(72,{*range(28,44),*range(52,72)})}[mode]
    assert len(raw)==n*8*batch["batch"]
    assert n-len(hidden)==batch["words"]
    balances = bytearray()
    columns=[[] for _ in range(n)]
    wide = 0
    for i,r in enumerate(struct.iter_unpack(f"<{n}Q",raw)):
        wide += audit(mode,i,r)
        endpoints = (r[3:7] if mode == "sem" else
                     (r[9],r[61],r[102],r[103]) if mode == "spl" else r[28:44])
        balances.extend(struct.pack(f"<{len(endpoints)}Q",*endpoints))
        for j,v in enumerate(r):
            if j not in hidden: columns[j].append(v)
    roots = subprocess.check_output(["./test","roots",mode,str(batch["batch"])], input=balances)
    assert len(roots) < batch["publicBytes"] <= len(roots) + (batch["batch"] + 1)*batch["words"]*8
    assert roots[:64].hex() == batch["roots"]
    digest = hashlib.sha256(roots)
    references={}
    for j,col in enumerate(columns):
        if j in hidden: continue
        if min(col)==max(col): digest.update(struct.pack("<QQ",0,col[0]))
        elif tuple(col) in references: digest.update(struct.pack("<Q",2+references[tuple(col)]))
        else:
            digest.update(struct.pack(f"<{len(col)+1}Q",1,*col))
            references[tuple(col)]=j
    assert digest.hexdigest()==batch["shaPublic"]
    print("PASS",mode,batch["batch"],"records, both balance roots, statement digest, wide cases",wide,flush=True)
