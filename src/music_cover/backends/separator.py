from __future__ import annotations
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from ..common.paths import ROOT

def separate(args):
    from audio_separator.separator import Separator
    # audio-separator 0.30.2's soundfile writer uses the process working
    # directory, even when output_dir is provided. Keep every output in
    # this attempt's private directory so concurrent runs cannot collide.
    os.chdir(args.output)
    separator = Separator(
        output_dir=args.output, output_format="WAV", model_file_dir=str(ROOT / "models/separation"),
        normalization_threshold=1.0, amplification_threshold=0.0, sample_rate=44100,
        use_soundfile=True,
    )
    if args.device is not None and separator.torch_device.type != args.device:
        raise RuntimeError(f"Separator selected {separator.torch_device}, expected {args.device}")
    separator.load_model(model_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    if args.device == "mps":
        import torch

        def axial_fp16(forward):
            def call(x):
                with torch.autocast("mps", dtype=torch.float16):
                    return forward(x).float()
            return call

        # The loaded RoFormer belongs to this single separation invocation.
        for layers in separator.model_instance.model_run.layers:
            for transformer in layers:
                transformer.forward = axial_fp16(transformer.forward)
    results = separator.separate(args.input)
    found = {}
    for name in results:
        path = Path(name)
        if not path.is_absolute():
            path = Path(args.output) / path
        role = "instrumental" if "instrumental" in path.name.lower() else "vocals" if "vocals" in path.name.lower() else None
        if role:
            target = Path(args.output) / f"{role}.wav"
            if target != path:
                shutil.move(path, target)
            found[role] = str(target)
    if set(found) != {"instrumental", "vocals"}:
        raise RuntimeError(f"Unexpected separation outputs: {results}")
