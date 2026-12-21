"""Compatibility exports. Implementations live in common/ and backends/."""
from .common.io import artifact_paths, write_json as save_json
from .common.review_audio import RATE, LEAF_ROLES, PITCHED_ROLES, LABELS, stereo_aligned, mix_components, write_stem
from .backends.review_stems import separate_review
from .backends.midi import write_midi, notes_csv, midi_stats, drum_onset_notes, transcribe_stems
from .backends.analysis import loudness, describe_audio
from .backends.package import build_review_package

__all__ = [
    "artifact_paths", "save_json", "RATE", "LEAF_ROLES", "PITCHED_ROLES", "LABELS",
    "stereo_aligned", "mix_components", "write_stem", "separate_review", "write_midi",
    "notes_csv", "midi_stats", "drum_onset_notes", "transcribe_stems", "loudness",
    "describe_audio", "build_review_package",
]
