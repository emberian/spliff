"""Combine the CUDA compare sweep and pinned Mac trial logs into one CSV."""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

FIELDS = (
    "hardware mode tokens layers trial wall_ms tok_s local_ms local_tok_s "
    "weights_router_ms forward_ms route_ms prepare_ms stage_ms pack_ms b4_ms "
    "gram_bin1_ms fold_ms check_ms rw_ms collapse_ms cpu_panels metal_panels "
    "stage_upload_bytes stage_download_bytes root output"
).split()


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def rates(row):
    local = sum(float(row.get(k, 0)) for k in ("stage_ms", "check_ms", "route_ms", "prepare_ms"))
    tokens = int(row["tokens"])
    row.update(layers=40, local_ms=f"{local:.6f}", local_tok_s=f"{1000*tokens/local:.6f}",
               tok_s=f"{1000*tokens/float(row['wall_ms']):.6f}")
    return row


def metal(layers, log, profile=False):
    data = read(layers)
    text = log.read_text()
    trials = re.findall(r"trial=(\d+) wall_ms=([\d.]+) output=([0-9a-f]{64})", text)
    if (not trials or len(data) != 40 * len(trials) or "Pinned UD-Q4_K_M" not in text
            or "All 40 mixtures match" not in text):
        raise ValueError(f"incomplete pinned Mac run in {log}")
    if profile and len(trials) != 1:
        raise ValueError("collect Metal event times in a separate single trial")
    for i, (trial, wall, output) in enumerate(trials):
        group = data[40*i:40*(i+1)]
        if int(trial) != i or [int(x["layer"]) for x in group] != list(range(40)):
            raise ValueError(f"unordered layer or trial in {layers}")

        def total(key):
            return sum(float(x[key]) for x in group)

        digest = hashlib.sha256(b"".join(bytes.fromhex(x["stage_digest"]) for x in group))
        row = dict(hardware="M2 Max", mode="y-elim-profile" if profile else "y-elim",
                   tokens=4096, trial=i, wall_ms=wall, root=digest.hexdigest(), output=output,
                   cpu_panels=int(total("cpu_panels")), metal_panels=int(total("metal_panels")),
                   stage_ms=f"{total('stage_incl_pack_ms'):.3f}",
                   pack_ms=f"{total('pack_worker_ms'):.3f}",
                   check_ms=f"{total('rw_ms')+total('collapse_ms'):.3f}")
        for key in ("weights_router_ms", "forward_ms", "route_ms", "prepare_ms",
                    "rw_ms", "collapse_ms"):
            row[key] = f"{total(key):.3f}"
        if profile:
            for key, label in (("b4_ms", "b4"), ("gram_bin1_ms", "gram_bin"), ("fold_ms", "fold")):
                events = re.findall(rf"\b{label}=([\d.]+)", text)
                if len(events) != 40 * 42:
                    raise ValueError(f"incomplete {label} intervals in {log}")
                row[key] = f"{sum(map(float, events)):.6f}"
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda", type=Path, required=True, help="CUDA compare CSV")
    p.add_argument("--mac", type=Path, nargs=2, required=True, metavar=("LAYERS", "LOG"))
    p.add_argument("--profile", type=Path, nargs=2, metavar=("LAYERS", "LOG"))
    args = p.parse_args()
    rows = [dict(r, hardware="A100") for r in read(args.cuda)]
    if {r.get("mode") for r in rows} != {"full", "y-elim"}:
        raise ValueError("expected both CUDA layouts")
    rows.extend(metal(*args.mac))
    if args.profile:
        rows.extend(metal(*args.profile, profile=True))
    roots = {}
    for row in rows:
        key = row["hardware"], row["tokens"], row["mode"].removesuffix("-profile")
        digests = row["root"], row.get("output")
        if roots.setdefault(key, digests) != digests:
            raise ValueError(f"unstable transcript or output for {key}")
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(map(rates, rows))


if __name__ == "__main__":
    main()
