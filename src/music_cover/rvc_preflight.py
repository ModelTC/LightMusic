"""Read-only checks for RVC base runtime and public assets; no model inference."""
from .common import voice_preflight
from .rvc import check_assets


def parser():
    return voice_preflight.parser(__doc__)


def check(args):
    return voice_preflight.check(args, 'rvc', check_assets)


def main(argv=None):
    voice_preflight.run(parser(), check, argv)


if __name__ == '__main__':
    main()
