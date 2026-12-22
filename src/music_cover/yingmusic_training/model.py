"""Target-only flow matching with frozen YingMusic prompt conditioning."""

from pathlib import Path

import torch
import yaml
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def _conditioned_estimator(module, args, kwargs):
    # The pinned CFM passes prompt_lens in the DiT's boolean mask_content slot.
    return args[:6], dict(kwargs, mask_content=False)


class YingMusicNetworks(nn.Module):
    def __init__(self, cfm, length_regulator):
        super().__init__()
        self.cfm = cfm
        self.length_regulator = length_regulator.eval()
        self.cfm.estimator.register_forward_pre_hook(_conditioned_estimator, with_kwargs=True)
        self.max_length = 0

    def setup(self, batch_size, max_length):
        self.cfm.estimator.setup_caches(max_batch_size=batch_size, max_seq_length=max_length)
        self.max_length = max_length

    def _align(self, clip, style):
        # The regulator interpolates to ylens.max(), so align each clip before padding.
        mel = clip['mel']
        length = torch.tensor([mel.size(-1)], device=mel.device)
        cond, _, _, _, _, residual = self.length_regulator(
            clip['whisper'].unsqueeze(0),
            ylens=length,
            f0=clip['f0'].unsqueeze(0),
            style=style.unsqueeze(0),
            return_style_residual=True,
        )
        return cond[0], residual[0]

    def forward(self, pairs):
        prompts = [ref['mel'].size(-1) for ref, _ in pairs]
        totals = [p + target['mel'].size(-1) for p, (_, target) in zip(prompts, pairs)]
        if any(not 0 < p < n <= self.max_length for p, n in zip(prompts, totals)):
            raise ValueError('Invalid prompt or target length, or pair exceeds the DiT cache')
        mels, conditions, residuals = [], [], []
        styles = torch.stack([ref['style'] for ref, _ in pairs])
        for (ref, target), style in zip(pairs, styles):
            prompt_cond, prompt_res = self._align(ref, style)
            cond, res = self._align(target, style)
            mels.append(torch.cat((ref['mel'], target['mel']), dim=1).T)
            conditions.append(torch.cat((prompt_cond, cond)))
            residuals.append(torch.cat((prompt_res, res)))
        loss, _ = self.cfm(
            x1=pad_sequence(mels, batch_first=True).transpose(1, 2).contiguous(),
            x_lens=torch.tensor(totals, device=styles.device),
            prompt_lens=torch.tensor(prompts, device=styles.device),
            mu=pad_sequence(conditions, batch_first=True),
            style=styles,
            style_r=pad_sequence(residuals, batch_first=True),
            balance_loss=True,
        )
        return loss


def build_networks(project, config):
    from modules import commons

    if not Path(commons.__file__).resolve().is_relative_to(project.resolve()):
        raise ImportError(f'Expected YingMusic modules under {project}, got {commons.__file__}')
    params = yaml.safe_load(config.read_text())['model_params']
    nets = commons.build_model(commons.recursive_munch(params), stage='DiT')
    return YingMusicNetworks(nets.cfm, nets.length_regulator)
