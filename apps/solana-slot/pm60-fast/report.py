"""Join the timed replay and CUDA runs with both independent readers."""
import csv
import json
from pathlib import Path
import sys

fields = ("slot", "trial", "upload_decode_ms", "trace_ms", "logup_ms", "bmma_checks_ms", "imma_ms",
          "fold_ms", "opening_ms", "attempts", "resident_through_write_ms", "bytes")
samples = [(s, i) for s in (482658242, 482653434) for i in range(6)]


def read(path):
    with Path(path).open() as f:
        data = [json.loads(line) for line in f]
    assert len(data) == len(samples)
    return data


out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow([*fields, "compact_bytes", "svm_execution_ms", "replay_pack_ms", "handoff_ms", "end_to_end_ms",
              "zen5_ms", "i9_ms", "zen5_wall_ms", "i9_wall_ms", "verified",
              "execution_proven", "row_constraints_proven", "same_slot_finality", "sha256"])
for (slot, i), trial, zen, intel in zip(samples, *map(read, sys.argv[1:]), strict=True):
    r = trial["replay"]
    values = trial["cuda"].split(",")
    gpu = dict(zip(fields, values, strict=True))
    assert (r["slot"], r["trial"]) == (zen["slot"], zen["trial"]) == (intel["slot"], intel["trial"]) == (
        int(gpu["slot"]), int(gpu["trial"])) == (slot, i)
    assert zen["sha256"] == intel["sha256"] and zen["size"] == intel["size"] == int(gpu["bytes"])
    scope = ("verified", "execution_proven", "row_constraints_proven", "same_slot_finality")
    assert all(zen[k] == intel[k] for k in (*scope, "finality"))
    assert zen["verified"] == "signed_ledger_bls_and_pm60_aggregates"
    assert not zen["execution_proven"] and not zen["row_constraints_proven"]
    assert zen["same_slot_finality"] == (slot == 482658242)
    for target in ("carried", "same_slot"):
        assert zen["finality"][target] == r["finality"][target]
    e2e = trial["end_to_end_ms"]
    transfer = e2e - r["replay_pack_ms"] - float(gpu["resident_through_write_ms"])
    assert transfer > 0
    if i:
        times = (r["execution_ms"], r["replay_pack_ms"], transfer, e2e, zen["verify_ms"], intel["verify_ms"],
                 zen["wall_ms"], intel["wall_ms"])
        out.writerow([*values, r["compact"]["bytes"], *(f"{x:.3f}" for x in times),
                      *(str(zen[k]).lower() for k in scope), zen["sha256"]])
