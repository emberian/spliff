"""Run all five alternating SHA pairs for one CPU mask. Keep boot and warm trials separate."""

import argparse
import csv
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e"))
from release import quiet, run

RX = "rx6750xt-i9-12900"
ZEN = "ryzen-ai9-zen5-890m-xdna2"
PAIRS = {
    RX: [("vulkan", "cpu+vulkan")],
    ZEN: [("cpu", "cpu+vulkan"), ("cpu", "cpu+vulkan+xdna2"), ("cpu+vulkan", "cpu+vulkan+xdna2")],
}
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("platform", choices=PAIRS)
p.add_argument("dir", type=Path)
a = p.parse_args()
threads = 22 if a.platform == RX else 24
assert os.sched_getaffinity(0) == set(range(threads))
a.dir.mkdir(exist_ok=True)
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "platform,threads,format,profile,columns,rows,wires,panels,digest,baseline,candidate,trial,order,engine,load1,busy_before_pct,stage1_ms,total_ms,proof_bytes,cpu_panels,vulkan_panels,xdna2_panels".split(
        ","
    )
)
for x, y in PAIRS[a.platform]:
    busy = quiet()
    prefix = a.dir / (x + "-vs-" + y)
    result = run(
        ["target/release/examples/composite", x, y, "65536", "5"], prefix.with_suffix(".log"), threads
    )
    prefix.with_suffix(".txt").write_text(result)
    header = re.fullmatch(
        r"sha256 rows=(65536) wires=(\d+) panels=(\d+) digest=([0-9a-f]{64}) privacy=ZkStructuralZeroSkip transcript=unmasked",
        result.splitlines()[0],
    )
    rows, wires, panels, digest = header.groups()
    samples = re.findall(
        r"trial=(\d+) engine=(\S+) stage1_ms=([.\d]+) total_ms=([.\d]+) bytes=(\d+) load1=([.\d]+) profile=(\w+) columns=(\d+) panels=(.*)",
        result,
    )
    assert len(samples) == 12
    for i, (trial, engine, stage, total, size, load, profile, columns, counts) in enumerate(samples):
        assert int(trial) == i // 2 and engine == (x, y)[(i // 2 + i % 2) % 2]
        assert columns == "0" and profile == "ZeroAbortZk"
        split = {"cpu": 0, "vulkan": 0, "xdna2": 0}
        if "+" not in engine:
            split[engine] = int(panels)
        else:
            for device, n in re.findall(r'"spliff-(cpu|vulkan|xdna2)-[^"]+": (\d+)', counts):
                split[device] += int(n)
        assert sum(split.values()) == int(panels), counts
        if i >= 2:
            out.writerow(
                [
                    a.platform,
                    threads,
                    "SPLF60-v2",
                    profile,
                    columns,
                    rows,
                    wires,
                    panels,
                    digest,
                    x,
                    y,
                    trial,
                    i % 2 + 1,
                    engine,
                    load,
                    busy,
                    stage,
                    total,
                    size,
                    *split.values(),
                ]
            )
    sys.stdout.flush()
