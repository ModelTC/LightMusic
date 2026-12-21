"""Read-only checks for SVC in the existing base, including evaluation dependencies."""
from .common import voice_preflight
from .svc import check_assets


def parser():
    return voice_preflight.parser(__doc__)


def check(args):
    return voice_preflight.check(args, 'so_vits_svc', check_assets)


def main(argv=None):
    voice_preflight.run(parser(), check, argv)


if __name__ == '__main__':
    main()
