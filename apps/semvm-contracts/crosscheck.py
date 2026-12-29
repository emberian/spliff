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
        assert r[0]==1 and r[1]>r[8]*r[9]==r[10]+(r[11]<<64)
        assert r[1]-r[10]==r[2]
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
    assert u256(r,28)-amount==u256(r,36) and u256(r,32)+amount==u256(r,40)
    assert r[20:44]==r[44:68] and r[28:32]==r[68:72]
    if t==0:
        tx=anvil["tx"]
        assert u256(r,0)==int(tx["from"],16)
        assert tx["input"]==f"0x{r[16]:08x}{u256(r,4):064x}{amount:064x}"
        for part,off in (("pre",28),("post",36)):
            for j,v in enumerate(anvil[part]["storageProof"]):
                assert int(v["key"],16)==u256(r,20+j*4)
                assert int(v["value"],16)==u256(r,off+j*4)
        calldata=bytes.fromhex(tx["input"][2:])
        assert int(anvil["receipt"]["gasUsed"],16)==21000+sum(16 if x else 4 for x in calldata)+r[17]
    return amount >= 1<<192

assert __debug__
for batch in json.loads((folder/"matrix.json").read_text()):
    mode = batch["mode"]
    raw = subprocess.check_output(["./test","records",mode,str(batch["batch"])])
    assert len(raw)==batch["publicBytes"]==batch["words"]*8*batch["batch"]
    assert hashlib.sha256(raw).hexdigest()==batch["shaPublic"]
    vals = struct.iter_unpack(f"<{batch['words']}Q",raw)
    wide = sum(audit(mode,i,r) for i,r in enumerate(vals))
    print("PASS",mode,batch["batch"],"records, statement digest, wide cases",wide,flush=True)
