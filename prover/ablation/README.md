# Matched reduction experiment

On a [Metal 4 Mac](../apple-metal), run `bash reproduce.sh` here. The script generates the public fixtures from seed 17, checks their hashes, rotates the implementations across CPU and GPU, tests altered receipts and writes a new directory of logs, CSV files and tables. Supply a fresh directory name as the first argument to select the output path.

| Arm | Method |
|---|---|
| A | DirectBatch-Fq3 weighted zerocheck |
| BW | Packed implementation of the same weighted protocol |
| B | FastBool unweighted packed sumcheck |
| C | PositiveCone-GramFold |

Trial zero is warmup. A and BW share a wire protocol. The receiver uses a separate process. The measured comparison includes the cost of serializing the opening. See [the application study](../../paper/sections/07_applications.tex) for timing and round counts.
