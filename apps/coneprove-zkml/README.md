# ConeProve inference demo

Run `cargo run --locked --release` on Apple Silicon. The build compiles the Metal bridge. The executable constructs test tensors and lookup tables, runs verification checks and measures a one-layer quantized mixture-of-experts workload. It writes `results.json` here. The larger model calculations are projections. They do not load a pretrained model or serve text.
