# SoulX-Singer-SVC in stage 05

`soulx_singer_svc` converts only the stage-04 lead using the stage-00 target
reference. Stage 06 aligns the dry result and retains the original backing vocals
and instrumental. Seed-VC remains the default. This backend uses the official
**SVC** checkpoint; it does not use the lyrics/score-conditioned SVS model.

## Install into the existing environment

```bash
git submodule update --init third_party/SoulX-Singer
source scripts/environment.sh
envs/base/bin/python scripts/setup/download_soulx_singer_svc.py
```

Use the existing general `envs/base` interpreter. Do not install the upstream
requirements wholesale or replace Torch, Transformers or NumPy. The adapter was
developed for Torch/Torchaudio 2.8, Transformers 4.57.3 and NumPy 2.2.6. The
[asset lock](../configs/soulx_singer_svc_assets.lock.json) pins the upstream commit,
SVC checkpoint, Whisper-base, RMVPE and source file hashes. Downloading refuses
to overwrite mismatched existing assets; inference verifies hashes and loads
local models in offline mode. No extra Python environment is required.

## Run and reproduce

```bash
bash scripts/05_voice_conversion/fork_run.sh \
  --source-run runs/source_song --run runs/soulx_song
bash scripts/run_baseline.sh --run runs/soulx_song --from 05 \
  --voice-backend soulx_singer_svc --voice-mode zero_shot --no-review
```

A fork references verified 00–04 artifacts; retain its parent. For a new song,
use the regular `--config configs/local/song.yaml` pipeline entry. The individual
05 entry is `scripts/05_voice_conversion/soulx_singer_svc/run.sh`. The normal
05→06→10→11 path produces, evaluates and packages WAV/MP3 output. `--no-review`
skips only review stages 07–09.

The effective preset is **32 flow-matching steps, CFG 3, FP16 inference and FP32
Mel extraction**, following the official SVC script. Generic `--steps` does not
override the SoulX preset. The seed is explicit, `auto_shift=False` and
`pitch_shift=0`; source pitch adaptation remains the responsibility of 02/04.
There is one zero-shot candidate and no training or Seed-VC voice profile.

## Compatibility boundaries

- **Transformers:** upstream calls the 4.41 Llama attention API. The adapter
  replaces only each SoulX NAR layer's forward method in its isolated backend
  process. It supplies per-layer RoPE to 4.57 eager attention, preserves the
  bidirectional mask and adaptive normalization, and disables KV caching. RoPE
  uses the real 1024/16 layer configuration, not the parent's placeholder config.
  The CFM solver, CFG formula, learned tensors and vocoder are unchanged.
- **Weights:** the SVC state dictionary loads strictly. Every named parameter
  is compared exactly with the checkpoint before the FP16 conversion. Whisper is
  a separate plain Python encoder object; its pinned local model is explicitly
  placed on the selected GPU and set to eval mode.
- **Audio:** the same source/reference are decoded to native 24 kHz mono.
  Select a 1–25 second reference explicitly in 00; longer references are rejected,
  not silently cropped. Source F0 covers the entire input, including songs over
  the upstream extractor's default five-minute limit. The 480-sample F0 grid is
  checked; a possible one-frame rounding adjustment is recorded.
- **Segmentation:** upstream F0-based merging can exceed its declared 30-second
  limit when a short interval precedes a long one. Only oversized write intervals
  are split evenly on the 50 Hz F0 grid, with preceding context bounded to 30
  seconds. This preserves every officially selected write frame and leaves
  already valid chunks unchanged. The adapter checks actual context lengths, logs each
  input/write range and the raw vocoder length before upstream padding, then
  checks exact full-song frame count before 06. The official mostly-silent
  segment filter can omit tiny voiced regions; omitted voiced-frame counts are
  reported explicitly. Output length alone is not proof of vocal coverage.
- **Other backends:** no global Transformers patch or environment upgrade is
  applied. Backend imports are isolated in a subprocess, so generic upstream
  module names do not leak into Seed-VC/YingMusic execution.

`conversion.json` records source/reference/asset hashes, environment versions,
strict parameter loading, compatibility implementation, seed, actual shift,
32-step/64-forward chunk audits, bounded-segment adjustments, F0 coverage,
duration, timing and peak memory.

## Validation

```bash
bash scripts/run_baseline.sh --run runs/soulx_song --stage 05 \
  --voice-backend soulx_singer_svc --voice-mode zero_shot --preflight
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src envs/base/bin/python \
  -m unittest discover -s tests -p 'test_soulx*.py' -v
```

Tests cover routing, reference limits, corrupted assets, complete F0 grids,
30-second/long-song timeline boundaries, and attention parity against an
independent Apache-2.0 Transformers 4.41.2 fixture. Numerical tests include the
real 64-dimensional attention heads, offset positions, padding masks and future
visibility. CPU tests require the initialized submodule and installed model
libraries but do not load checkpoints or run inference.

Real acceptance additionally requires a short weighted inference and a full
05→06→10→11 run. Compare dry ECAPA and RMVPE pitch metrics on identical source
windows and reference, recording voiced coverage alongside common-frame pitch
errors. Use equal stem gains and one shared master scalar for listening copies.
Final MP3 re-extraction adds codec and separator error; report it separately.
ECAPA cosine is a diagnostic, not an identity probability or listening score.

Official sources: [pinned SVC CLI](https://github.com/Soul-AILab/SoulX-Singer/blob/81aeb3ae772c70093c3de74dc23c92d983801ae4/cli/inference_svc.py),
[official preset](https://github.com/Soul-AILab/SoulX-Singer/blob/81aeb3ae772c70093c3de74dc23c92d983801ae4/example/infer_svc.sh),
[model release](https://huggingface.co/Soul-AILab/SoulX-Singer).
Consult the pinned upstream license and model card for their respective terms.
