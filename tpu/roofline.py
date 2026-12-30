"""Synchronized integer throughput and streaming read/write calibration."""
import json
from importlib.metadata import version
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from mxu_srel_engine import dot


def measure(fn, *args):
    run = jax.jit(fn).lower(*args).compile()
    times = []
    for _ in range(13):
        start = perf_counter()
        result = jax.block_until_ready(run(*args))
        times.append(perf_counter() - start)
    return median(times[2:]), result


def calibrate():
    device, = jax.devices()
    assert device.platform == "tpu"
    print(json.dumps(dict(device=device.device_kind, limit=device.memory_stats()["bytes_limit"],
                          jax=jax.__version__, jaxlib=version("jaxlib"), libtpu=version("libtpu"))))
    rng = np.random.default_rng(41)
    for m, k, n in [(4096, 4096, 4096), (8192, 8192, 8192), (8192, 16384, 4096), (16384, 256, 2048)]:
        x = rng.integers(-128, 128, (m, k), dtype=np.int8)
        y = rng.integers(-128, 128, (k, n), dtype=np.int8)
        t, z = measure(dot, jnp.asarray(x), jnp.asarray(y))
        assert z.dtype == jnp.int32
        np.testing.assert_array_equal(z[:4, :4], x[:4].astype(np.int32) @ y[:, :4])
        print(json.dumps(dict(m=m, k=k, n=n, ms=t*1000, tops=2*m*n*k/t/1e12)))
        del x, y, z
    for mib in (256, 512, 1024):
        x = jnp.arange(mib * 2**18, dtype=jnp.uint32).reshape(-1, 4096)
        t, z = measure(jnp.bitwise_not, x)
        assert int(z[-1, -1]) == 2**32 - x.size
        print(json.dumps(dict(mib=mib, ms=t*1000, gb_s=2*x.nbytes/t/1e9)))
        del x, z


if __name__ == "__main__":
    calibrate()
