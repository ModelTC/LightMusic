# YingMusic-SVC in stage 05

`yingmusic_svc` is a separate zero-shot backend. It uses the official YingMusic
network and full checkpoint, with the target singing excerpt from stage 00 and
the lead vocal from stage 04. Stage 06 retains responsibility for alignment and
mixing. Seed-VC remains the default backend.

## Setup in the existing environment

```bash
git submodule update --init third_party/YingMusic-SVC
source scripts/environment.sh
envs/base/bin/python scripts/setup/download_yingmusic_svc.py
```

Use the existing general `envs/base` interpreter. No dedicated environment is
created. The inference dependencies are already shared with Seed-VC; do not
install the upstream requirements wholesale or replace the existing Torch stack.
The asset lock pins the official source, checkpoint and shared RMVPE, CAMPPlus,
Whisper-small and BigVGAN files by SHA256. Setup refuses to overwrite a mismatched
existing model. Inference checks all hashes and uses local assets in offline mode.

## Run

Select `backend: yingmusic_svc`, `mode: zero_shot` in `05_voice_conversion`, or use:

```bash
bash scripts/run_baseline.sh --config configs/local/song.yaml \
  --voice-backend yingmusic_svc --voice-mode zero_shot --no-review
```

For a completed compatible arrangement, preserve the source run and fork 00–04:

```bash
bash scripts/05_voice_conversion/fork_run.sh \
  --source-run runs/source_song --run runs/yingmusic_song
bash scripts/run_baseline.sh --run runs/yingmusic_song --from 05 \
  --voice-backend yingmusic_svc --voice-mode zero_shot --no-review
```

The fork preserves the original reference and arrangement. For a different target
reference, create a new task from stage 00 instead. `--no-review` skips 07–09 while
still executing evaluation and delivery (10–11).

Inference follows the official `my_infer.sh` preset: **100 diffusion steps**,
CFG 0.7, length adjustment 1.0, F0 conditioning and FP16. The generic request
`steps`/`--steps` setting remains the Seed-VC setting and does not override this
preset. The request seed is applied explicitly. Stage 05 always passes
`semi_tone_shift=0`; pitch adaptation belongs to stages 02/04. Upstream automatic
octave shifting, echo, reverb and accompaniment mixing are not enabled.

Select a 1–25 second singing reference explicitly in stage 00. The adapter rejects
longer input instead of silently truncating it. Source and reference are 44.1 kHz
mono. The official API chunks long songs internally. Only one zero-shot candidate
is supported; this route does not train or consume a Seed-VC/LoRA voice profile.

## Verification and output

The normal stage contract is `converted.wav` plus `conversion.json`. The adapter
checks complete trainable parameter coverage and exact loaded tensors, finite and
audible audio, and output duration before stage 06 can pad or align it. The audit
records asset hashes, effective reference frames, actual chunk count, seed,
inference parameters, package versions, timings and peak CUDA memory. The final
MP3 is produced by 06 and packaged by 11 through the normal pipeline.

```bash
bash scripts/run_baseline.sh --config configs/local/song.yaml \
  --stage 05 --voice-backend yingmusic_svc --voice-mode zero_shot --preflight
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src envs/base/bin/python \
  -m unittest discover -s tests -p 'test_yingmusic.py' -v
```

CPU tests are contract checks. Model acceptance additionally requires a real
multi-chunk excerpt and full-song 05→06→10→11 execution. Compare F0 on the dry
stage-05 output and inspect duration/tail before mixing. ECAPA and F0 diagnostics
are not subjective listening scores or identity accuracy percentages.

Official sources: [code](https://github.com/GiantAILab/YingMusic-SVC),
[weights](https://huggingface.co/GiantAILab/YingMusic-SVC),
[paper](https://arxiv.org/abs/2512.04793). Code is MIT; the released main weights
are CC-BY-NC-4.0. Shared auxiliary models retain their own licenses.
