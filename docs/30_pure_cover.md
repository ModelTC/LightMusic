# Voice-only cover · Keep the arrangement

**English** · [简体中文](30_pure_cover_CN.md) · [Home](../README.md) · [Restyle instead](31_style_cover.md)

Keep the original accompaniment and vocal timing. Use the modular workflow below for one song or [batch conversion](../README_batch.md) for a folder. Both work without lyrics.

## Run a song

Copy [cover_original.yaml](../configs/examples/cover_original.yaml) to `configs/local/my_cover.yaml` and set the song and target voice reference as shown in [Usage](../USAGE.md). This example replaces the lead only. It keeps both the original key and the original backing vocals.

```bash
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/lead_only --arrangement original --transpose 0 \
  --vocal-mode lead --until 06_mix
```

Play `runs/lead_only/stages/06_mix/attempt_001/artifacts/final.mp3`. For an automatic key and two separately trained voices, use [the RVC example](31_style_cover.md) with `--arrangement original` and omit `--style`.

## Workflow

```mermaid
flowchart TD
  Song["Song"] --> Entry{"Entry point"}
  Entry -->|Single song| Prep["00 Prepare song and voice reference"]
  Lyrics["Optional lyrics for review"] -.-> Prep
  Prep --> Score["01 Transcribe with SheetSage2"]
  Score --> Plan["02 Select one key shift"]
  Plan --> Sep["04 Use original vocal and instrumental stems"]
  Entry -->|Folder| Batch["Batch decode, separate and choose shift"]
  Sep --> Route{"Which vocals?"}
  Batch --> Route
  Route -->|both + joint| Total["Use combined vocals"]
  Route -->|Other routes| Split["Split lead and backing with LeadDuo"]
  Total --> Key["Shift all stems together if needed"]
  Split --> Key
  LoRA["YingMusic LoRA weights and reference"] -.-> VC
  Key --> VC["05 Convert selected vocals"]
  VC --> Mix["06 Align and mix with accompaniment and retained parts"]
  Mix -->|Batch| Files["MP3 files and TSV report"]
  Mix -->|Single song| Out["WAV, MP3 and mix report"]
  Out -->|Continue| Review["Optional 07–09 review"]
  Review --> Check["10 Evaluate and 11 deliver locally"]
  Out -->|Skip review| Check
```

## What happens at each step

Stage numbers refer to the modular launcher. The batch script uses the same routing and mixing logic but runs its own separation and pitch analysis.

| Step | Action and output |
|---|---|
| [00](../scripts/00_prepare/README.md) | Decode `source.wav` and crop `reference.wav`. Stage 00 writes `lyrics.txt` only if you supply lyrics. |
| [01](../scripts/01_source_score/README.md) | SheetSage2 writes `score.abc` and melody events on the original timeline. |
| [02](../scripts/02_pitch_adaptation/README.md) | Keep the key, select it automatically or set a semitone shift. For `auto` or a nonzero shift, analyze the original vocals and reference. Read `applied_semitones` in `transposition.json`. |
| [04](../scripts/04_vocal_separation/README.md) | Reuse the stems from 02 or separate with BS-RoFormer. If needed, split the vocals with LeadDuo. Apply the same shift to every track, including retained vocals. Verify `stem_plan.json`. |
| [05](../scripts/05_voice_conversion/README.md) | Optional [YingMusic LoRA](yingmusic_lora.md) uses the task reference and exported weights. Convert only the voices selected below. There is no second pitch shift. See `converted.wav` and, for two independent parts, `secondary/converted.wav`. |
| [06](../scripts/06_mix/README.md) | Align converted tracks, match levels, add retained parts and limit peaks. Check `final.wav`, `final.mp3` and `mix.json`. |
| [07](../scripts/07_stem_separation/README.md)–[09](../scripts/09_stem_midi/README.md) | Optional review produces aligned stems (07), the final score ([08](../scripts/08_final_score/README.md)) and stem MIDI (09). |
| [10](../scripts/10_evaluation/README.md)–[11](../scripts/11_delivery/README.md) | Evaluate the mix in `evaluation.json` (10), check and publish `deliverables/` locally (11). [Continue after 06](../USAGE.md) with or without review. |

## Select the vocals

| Options | What you hear |
|---|---|
| `--vocal-mode both --both-strategy joint` | One conversion of the combined vocals. No extra copy of the original backing. |
| `--vocal-mode both --both-strategy separate` | Lead and backing converted independently. Add `--backing-reference` or `--backing-voice-profile` to use a second voice. |
| `--vocal-mode lead` | New lead over the original backing. |
| `--vocal-mode backing` | Original lead over the new backing. This requires an audible backing part. |

For a fixed shift, try `--transpose -3`. For `--transpose auto`, use a singing reference and check stage 02. A nonzero audio shift requires the Rubber Band R3 CLI and FFmpeg's `rubberband` filter. The batch script checks both tools before automatic selection. Listen to a dense chorus to check for lead bleed in the backing stem.
