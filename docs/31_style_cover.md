# Main cover workflow · Restyle and convert

**English** · [简体中文](31_style_cover_CN.md) · [Home](../README.md) · [Keep the original arrangement](30_pure_cover.md)

YuE2 creates a new performance from the score, lyrics and style prompt. The voice converter works on **that performance**. A retained lead or backing part comes from stage 03. The new arrangement can differ in duration and phrasing from the input.

## First mix · One voice

Copy [cover.yaml](../configs/examples/cover.yaml) to `configs/local/my_cover.yaml` and set the song, lyrics, target vocal and reference window as shown in [Usage](../USAGE.md). This command uses Seed-VC V1 on the combined vocals. It keeps the source key.

```bash
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/style_first --arrangement generated --transpose 0 \
  --style "Upbeat R&B, syncopated bass, Rhodes piano, layered chorus harmonies" \
  --vocal-mode both --both-strategy joint --until 06_mix
```

Listen to `runs/style_first/stages/06_mix/attempt_001/artifacts/final.mp3`. For a second **zero-shot** voice, use a new run directory, replace `joint` with `separate` and add `--backing-reference data/raw/references/backing/reference.wav`. Lead and backing then use separate references. Install LeadDuo for this split.

## Complete run · Two trained voices on CUDA

For [RVC](backends.md) prepare two exported `voice.json` profiles. Keep a clean reference for the lead in the task. If it contains speech, set `modules.02_pitch_adaptation.reference_kind` to `speech`. A sung range reference generally gives a more useful estimate.

```bash
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/style_duet --arrangement generated --transpose auto \
  --style "Upbeat R&B, syncopated bass, Rhodes piano, layered chorus harmonies" \
  --vocal-mode both --both-strategy separate \
  --voice-backend rvc --voice-mode finetuned --voice-candidates 1 \
  --voice-profile models/voices/lead/voice.json \
  --backing-voice-profile models/voices/backing/voice.json \
  --review
```

`--review` enables stages 07–09 even when the template disables them. Play `runs/style_duet/deliverables/final.mp3`. For two separate tracks with the **same voice**, omit `--backing-voice-profile`. To change only one part, use `--vocal-mode lead` or `--vocal-mode backing`, keep only the intended `--voice-profile` and omit `--both-strategy`.

## Workflow

```mermaid
flowchart TD
  Prep["00 Song, lyrics and reference"] --> Score["01 SheetSage2 score"]
  Score --> Key{"02 Choose key"}
  Key -->|0| Pass["Keep score"]
  Key -->|auto| Range["Compare vocal ranges and check confidence"]
  Key -->|Semitones| Shift["Transpose score by applied shift"]
  Range --> Shift
  Pass --> Gen["03 YuE2 generates from score, style and lyrics"]
  Shift --> Gen
  Gen --> Sep["04 Separate generated vocals and instruments"]
  Sep --> Route{"Which vocals?"}
  Route -->|both + joint| Joint["05 Convert combined vocals"]
  Route -->|Other routes| Duo["04 Split with LeadDuo"]
  Duo -->|lead or backing| Single["05 Convert one part and retain the other"]
  Duo -->|both + separate| Dual["05 Convert each part independently"]
  LoRA["YingMusic LoRA weights and reference"] -.-> Joint
  LoRA -.-> Single
  LoRA -.-> Dual
  Joint --> Mix["06 Align and mix with new accompaniment"]
  Single --> Mix
  Dual --> Mix
  Mix -->|Review| Stems["07 Review stems"]
  Mix -->|Review| Final["08 Final score"]
  Stems --> Midi["09 Stem MIDI"]
  Final --> Midi
  Midi --> Eval["10 Technical evaluation"]
  Mix -->|Skip review| Eval
  Eval --> Package["11 Verify and deliver locally"]
```

## What happens at each step

| Stage | Action and listening checks |
|---|---|
| [00](../scripts/00_prepare/README.md) | Decode `source.wav`, clean `lyrics.txt` and crop `reference.wav`. |
| [01](../scripts/01_source_score/README.md) | Estimate the source melody and timing. Check `score.abc` and `events.json`. |
| [02](../scripts/02_pitch_adaptation/README.md) | Use the selected key for `score_transposed.abc`. Check `transposition.json`. If `auto` lacks reliable singing evidence, `applied_semitones` can stay at 0 despite a nonzero recommendation. |
| [03](../scripts/03_style_generation/README.md) | YuE2 renders `generated/audio.flac`. Check lyrics, section order and backing harmonies here. If backing is missing, try a different style prompt or seed. |
| [04](../scripts/04_vocal_separation/README.md) | BS-RoFormer separates the new accompaniment and total vocals. LeadDuo splits the latter for independent routes. The new key is already in the arrangement. |
| [05](../scripts/05_voice_conversion/README.md) | Optional [YingMusic LoRA](yingmusic_lora.md) uses the task reference and exported weights. Convert the selected parts without another shift. For separate voices, compare `converted.wav` with `secondary/converted.wav` and check both `conversion.json` files. |
| [06](../scripts/06_mix/README.md) | Match timing and gain, mix and limit peaks. Check `final.wav`, `final.mp3` and `mix.json`. Stop at `--until 06_mix` for listening. |
| [07](../scripts/07_stem_separation/README.md) | Prepare aligned review stems and `stems.json`. Joint conversion has no isolated backing performance. |
| [08](../scripts/08_final_score/README.md) | Transcribe the final mix into a score and `chords.mid`. |
| [09](../scripts/09_stem_midi/README.md) | Use stems and chords to produce per-part MIDI and `midi.json`. |
| [10](../scripts/10_evaluation/README.md) | Check the mix and selected diagnostics in `evaluation.json`. Listen for unclear words and leakage between parts. |
| [11](../scripts/11_delivery/README.md) | Check and collect the local package under `deliverables/`. `--no-review` skips 07–09 while retaining 10 and 11. |
