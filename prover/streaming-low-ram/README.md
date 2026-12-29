# Streaming receipts

Use the [Apple toolchain](../apple-metal). Run `make test` for reference-sized receipts, packed traces, negative controls and diskless replay. Run `make bench` to include the larger SHA batches. Results go to a timestamped JSON file under `results/`. Use `make buffers` for a CPU-only buffer inventory.

The streaming schedule rebuilds tiles as needed and uses separate sender and verifier processes. On M2 Max the 262,144-compression case took 23.84 seconds with 38.81 MiB peak physical footprint, 46.31 MiB peak RSS and 7.13 MiB reported Metal allocation. These counters measure overlapping resources. At the reference sizes both layouts match [the standard files](../wire.sha256).
