# Fish Diffusion compatibility patch

**English** · [简体中文](README_CN.md) · [Training](../../docs/training.md)

Apply only to revision `8e8f8cd849717f2db561e6c194df1a320c910e62`. [files.json](files.json) records SHA-256 before and after patching. The installer rejects unknown edits.

The adapter loads ContentVec, Parselmouth, WaveNet and NSF-HiFiGAN, delays optional imports, loads the local NSF checkpoint and fixes indexing when only one F0 value is nonzero. It preserves the upstream diffusion loss and denoiser. Upstream code remains MIT. Check each asset's license, including the NSF release license.
