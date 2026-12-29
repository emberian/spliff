# Verifiable FHE Blind-Rotation & Secret-LUT Positive-Cone Prototype

Exact-integer functional reference and cost model for proving TFHE `CMUX` blind-rotation gadget decompositions, rounding steps, committed secret 4-bit lookup tables, and multi-party carry checks over the non-negative integer cone.

## Usage

```sh
python3 vfhe_cone_proto.py
python3 costs.py
```

- [`vfhe_cone_proto.py`](vfhe_cone_proto.py) — Deterministic exact-integer 64-step `CMUX` blind-rotation & positive-cone LUT verifier (`(V1)–(V7)`) with fault-injection checks (`64/64` ciphertext faults, `6/6` rounding/witness faults, `16/16` committed secret LUT addresses, `16/16` encrypted GLWE LUT addresses, `4,096/4,096` carry cases).
- [`costs.py`](costs.py) — Gate-bit and kernel cost calculator across `CMUX` blind-rotation, key-switching rescale, and quantized `C127` matrix-multiplication schedules.

*Scope note:* This prototype models exact integer functional relations on deterministic fixtures without zero-knowledge masking or outer succinct PCS compression.
