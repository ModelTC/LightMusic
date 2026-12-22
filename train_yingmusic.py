"""Train YingMusic-SVC attention LoRA on cached vocal features."""

import sys
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    from music_cover.yingmusic_training.trainer import main

    main()
