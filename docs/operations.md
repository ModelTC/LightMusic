# Run, inspect and recover a cover

**English** · [简体中文](operations_CN.md) · [Guides](README.md) · [Voice-only](30_pure_cover.md) · [Restyled](31_style_cover.md)

## Select stages

From the repository root, replace `configs/local/song.yaml` with your [task file](../USAGE.md). Use a unique directory per comparison. The two previews below do not run inference.

```bash
bash scripts/run_baseline.sh --config configs/local/song.yaml --plan
bash scripts/run_baseline.sh --config configs/local/song.yaml --preflight
bash scripts/run_baseline.sh --config configs/local/song.yaml --run runs/song --until 06
bash scripts/run_baseline.sh --run runs/song --status
```

| Goal | Flags for `bash scripts/run_baseline.sh --run runs/song` |
|---|---|
| Reuse earlier stages and produce the review package | `--review --from 07` |
| Evaluate and deliver without review stems or MIDI | `--no-review --from 10` |
| Rerun just the mix in a new attempt | `--stage 06 --force` |
| Retry from a failed conversion after fixing its inputs | `--from 05` |

`--stage` runs one stage. `--from` and `--until` bound a range of enabled stages. Changing a reference crop, arrangement or pitch can invalidate earlier stages. Restart at the first invalid stage or let the launcher check all dependencies. For a fresh mix after a forced rerun, continue to 11 before using `deliverables/`.

## What key did the model use?

Read `02_pitch_adaptation/attempt_…/artifacts/transposition.json` inside `stages/`. The mix follows `applied_semitones`. Inspect `recommended_semitones`, `status` and `reasons` to explain a fallback.

- `0` bypasses range analysis. An integer from −12 to +12 sets a fixed shift. On the original route, the same shift applies to the separated stems. On the generated route, YuE2 consumes the transposed score. Stage 05 adds zero semitones.
- `auto` compares voiced F0 distributions from the source and reference recordings. [Stage 02 defaults](../configs/modules/02_pitch_adaptation.yaml) search −6 to +6 semitones and penalize large shifts. Use clean solo singing under `range_references` and set `reference_kind: singing` only for singing. Otherwise the song pipeline keeps the original key. Low voiced time, unstable direction or little improvement also trigger a fallback. The [batch tool](../README_batch.md) has its own pitch policy.
- In automatic mode, compare candidates in `pitch_candidates.csv` and the original audio against `score_audio_consistency.json`. Use `target_low_midi` and `target_high_midi` together for a soft range penalty. The prediction describes the recordings supplied.

## Find the current output

Use the attempt listed in `stage_state.json`. A later directory may belong to a failed attempt. Under `stages/<stage>/attempt_<number>/` check `inputs.json`, `command.json`, `process.log` and `outputs.json` or `failure.json`. The [engine](../src/music_cover/engine.py) checks source, configuration, runtime and input fingerprints before reuse. Keep the original inputs and linked runs available.

For a voice comparison, fork the verified stages through 04 to a new path. The fork references the source run. Keep it until all dependent jobs have finished and been archived.

```bash
bash scripts/05_voice_conversion/fork_run.sh --source-run runs/song --run runs/take2
bash scripts/run_baseline.sh --run runs/take2 --from 05 --config configs/local/voice-only.yaml
```

The override should contain just the voice changes. A different vocal split requires rerunning 04. For two voices, inspect the primary and `secondary/` conversion reports and compare `voice_id`, `version` and checkpoint digests. An empty backing track remains silent when both roles are converted separately.

## Verify a completed run

```bash
PYTHONPATH=src envs/separator/bin/python scripts/verify_review.py runs/song
```

Use `envs/review/bin/python` on Mac. Check `deliverables/listen.html`, `final.mp3`, `final.wav` and `evaluation.json`. With review enabled, `review/index.html` presents stems and MIDI. Listen for timing errors, consonants, pitch jumps, lead leakage and clipped endings. Compare stage 04 against the converted stems and final mix. Technical validation checks file integrity, timing and reconstruction. ECAPA similarity and pitch estimates cannot establish identity or lyrical accuracy. In candidate reports `selected_id` may identify a listenable fallback when no candidate qualified for `recommended_id`.
