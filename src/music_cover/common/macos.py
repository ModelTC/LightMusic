"""Environment names shared by macOS installation, assembly and execution."""

ENVIRONMENTS = {
    'control': 'control',
    'sheetsage2': 'sheetsage2',
    'yue2': 'yue2-torch215',
    'separator': 'separator-torch215',
    'seed-vc': 'seed-vc-torch215',
}
# These independent environments are installed for the selected review and SVC routes.
OPTIONAL_ENVIRONMENTS = {'review': 'separator', 'voice-metrics': 'seed-vc'}
WORKSPACE = 'envs/mps-optimized'


def lock_path(root, name):
    return root / 'configs/macos' / f'{ENVIRONMENTS[OPTIONAL_ENVIRONMENTS.get(name, name)]}.txt'


def vendor_root(root, device):
    return root / WORKSPACE if device == 'mps' else root



def yue_source(root):
    return root / WORKSPACE / 'third_party/YuE/src'
