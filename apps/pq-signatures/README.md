# Signature verification circuits

The harness covers FIPS 205 SLH-DSA-SHA2-128s batches of 8 and 64 signatures, plus Ethereum leanXMSS experiments with BLAKE3 and SHA-256. The native implementations and circuit builders use deterministic test inputs. These are research benchmarks with public openings. Keep operational signing keys out of the harness.

Run `make && python3 ../../scripts/locked.py ./ef_pq_bench selftest` here for known answers, circuit comparisons and rejection tests. Run `bash reproduce.sh` to include timings and JSON results. Timing ends at the in-memory proof fields. The recorded M2 Max rate of 24.57 SLH-DSA signatures per second uses the batch of 64.
