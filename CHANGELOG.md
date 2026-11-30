# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 0.1.0 — <date>
- engine: <Model> (<format>, `zai-org/GLM-5.3-Flash`) on two GB10, TP2 — <the model's blocks and how they are split>, <drafter> drafts
- correctness gate: the engine vs the Python reference forward (<stack> @<commit> numerics, <weights as used>) within the noise floor of two lossless implementations
- decode / verify, bitwise (patch_check): <patches, with ms before → after>
- prefill, bitwise: <patches, with ms before → after>
- serving (./start.sh): server_check <N>/<N>, needle <N>/3 (<N> tokens); KV pool ≈ <N> tokens a rank, prefix checkpoints P146, copy drafts P168
