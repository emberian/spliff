"""A kernel service that returns one wrong value never yields an accepted proof.

    python -B tests/test_untrusted_service.py PROVER_BINARY NEW_SCRATCH_DIR

For each of the four served kernels, the service is run with that kernel's
result off by one in a single entry. The prover (without its host cross-check)
either stops, or writes a proof that the standalone verifier rejects. A clean
service run is the positive control.
"""

import os
import subprocess
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sgl_jax_prove import kernel_service  # noqa: E402
from sgl_jax_prove import stage1_kernels as k1  # noqa: E402

SHAPE = "small"


def attempt(binary, scratch, name, fault):
    """Returns (prover exit status, verifier exit status or None)."""
    original = {op: getattr(k1, op) for op in ("commit", "gram", "bin1", "outer")}
    if fault:
        def wrong(*args, **kwargs):
            out = original[fault](*args, **kwargs)
            out.reshape(-1)[out.size // 3] += 1
            return out
        setattr(k1, fault, wrong)
    try:
        path = os.path.join(scratch, f"{name}.sock")
        service = kernel_service.Service(commit_batch=256, gram_tile=1 << 15, bin1_tile=1 << 12)
        started = threading.Event()
        thread = threading.Thread(target=kernel_service.listen, args=(path, service, None, True, started.set))
        thread.start()
        started.wait()
        out = os.path.join(scratch, name)
        env = dict(os.environ, SPLIFF_KERNEL_SERVICE=path, BENCH_LOCK_FD="0")
        env.pop("SPLIFF_KERNEL_CHECK", None)
        proved = subprocess.run([binary, "bench", SHAPE, "42", "16", "2", out], env=env, capture_output=True)
        thread.join()
    finally:
        for op, fn in original.items():
            setattr(k1, op, fn)
    if proved.returncode != 0:
        return proved.returncode, None
    files = [os.path.join(out, f) for f in ("model", "request", "proof.bin")]
    return 0, subprocess.run([binary, "verify", *files], capture_output=True).returncode


def main():
    binary, scratch = sys.argv[1:3]
    os.makedirs(scratch)
    assert attempt(binary, scratch, "clean", None) == (0, 0), "clean service run must be accepted"
    for fault in ("commit", "gram", "bin1", "outer"):
        proved, verified = attempt(binary, scratch, fault, fault)
        outcome = "prover stopped" if proved != 0 else f"verifier exit {verified}"
        assert proved != 0 or verified != 0, f"wrong {fault} result was accepted"
        print(f"ok   wrong {fault}: {outcome}")
    print("PASS a faulty kernel service is never accepted; the clean run is")


if __name__ == "__main__":
    main()
