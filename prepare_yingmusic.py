"""Cache YingMusic-SVC LoRA features for a directory of clean vocal clips."""

import sys
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    from music_cover.yingmusic_training.prepare import main

    main()
