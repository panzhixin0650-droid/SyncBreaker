"""CAF: spatial variance of audio-conditioned attention, without token averaging.

Attention probabilities are [frames, heads, spatial positions, audio tokens].
The original setting computes spatial variance per token/head, then averages.
An explicit development option averages heads before the same spatial variance.
Averaging over all tokens *before* variance would give the constant 1/N and
would be an invalid CAF implementation.
"""
from __future__ import annotations
import fnmatch
import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0


class AttentionCollector:
    def __init__(self, response='probabilities'):
        self.response = response
        self.targets = set()
        self.losses = []
        self.details = []
        self.enabled = False
        self.capture_all = False
        self.spatial_size = 0
        self.spatial_maps = []

    def begin(self, targets, capture_all=False, spatial_size=0):
        self.targets = set(targets)
        self.losses = []
        self.details = []
        self.enabled = True
        self.capture_all = capture_all
        self.spatial_size = int(spatial_size)
        self.spatial_maps = []

    def wanted(self, alias):
        return self.enabled and (self.capture_all or alias in self.targets)

    def record(self, name, alias, value):
        self.losses.append(value)
        self.details.append((name, alias, float(value.detach())))

    @torch.no_grad()
    def record_spatial(self, name, alias, probabilities, output):
        """Optional profiling only; the attack loss and its gradient are unchanged.

        Per-position energy is squared deviation from each token's spatial mean,
        averaged over frames/heads/tokens *after* centering. Its spatial mean is
        exactly the CAF variance. A token mean of softmax probabilities would
        instead produce a constant map and cannot describe spatial responses.
        """
        if not self.spatial_size:
            return
        if self.response in ('probabilities', 'head_mean_probabilities'):
            values = probabilities.detach().float()
            if self.response == 'head_mean_probabilities':
                values = values.mean(dim=1, keepdim=True)
            energy = (values - values.mean(dim=-2, keepdim=True)).square().mean(dim=(0, 1, 3))
        else:
            values = output.detach().float()
            energy = (values - values.mean(dim=1, keepdim=True)).square().mean(dim=(0, 2))
        side = int(energy.numel() ** .5)
        if side * side != energy.numel():
            raise ValueError(f'Non-square attention grid: {name}, {tuple(energy.shape)}')
        resized = F.interpolate(energy.reshape(1, 1, side, side),
                                size=(self.spatial_size, self.spatial_size), mode='area')[0, 0]
        self.spatial_maps.append({'name': name, 'alias': alias, 'native_size': side,
                                  'mean_energy': float(energy.mean()), 'energy': resized.cpu()})

    def loss(self):
        if not self.losses:
            raise RuntimeError(f'No CAF attention units matched {sorted(self.targets)}')
        # Equal weight per layer-branch unit, even if it contains multiple blocks.
        grouped = {}
        for value, (_, alias, _) in zip(self.losses, self.details):
            grouped.setdefault(alias, []).append(value)
        return torch.stack([torch.stack(v).mean() for v in grouped.values()]).mean()

    def clear(self):
        self.losses = []
        self.details = []
        self.enabled = False
        self.capture_all = False
        self.spatial_size = 0
        self.spatial_maps = []


class CAFAttentionProcessor:
    def __init__(self, collector, name, alias):
        self.collector, self.name, self.alias = collector, name, alias
        self.regular = AttnProcessor2_0()

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, *args, **kwargs):
        if not self.collector.wanted(self.alias):
            return self.regular(attn, hidden_states, encoder_hidden_states,
                                attention_mask, temb)
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch, channel, height*width).transpose(1, 2)
        batch = hidden_states.shape[0]
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        head_dim = key.shape[-1] // attn.heads
        query = query.view(batch, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch, -1, attn.heads, head_dim).transpose(1, 2)
        scores = (query.float() @ key.float().transpose(-1, -2)) * attn.scale
        if attention_mask is not None:
            mask = attn.prepare_attention_mask(attention_mask, key.shape[-2], batch)
            scores = scores + mask.view(batch, attn.heads, -1, key.shape[-2])
        probs = scores.softmax(dim=-1)
        hidden_states = (probs.to(value.dtype) @ value).transpose(1, 2).reshape(batch, -1, attn.heads*head_dim)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if self.collector.response == 'probabilities':
            variance = probs.var(dim=-2, unbiased=False).mean()
        elif self.collector.response == 'head_mean_probabilities':
            # Eq18 still uses spatial variance of the selected attention maps.
            # The paper does not specify the reduction over attention heads.
            # Keep audio tokens separate: their pre-variance mean is constant.
            variance = probs.mean(dim=1).var(dim=-2, unbiased=False).mean()
        elif self.collector.response == 'output':
            variance = hidden_states.float().var(dim=1, unbiased=False).mean()
        else:
            raise ValueError(self.collector.response)
        self.collector.record(self.name, self.alias, variance)
        if self.collector.spatial_size:
            self.collector.record_spatial(self.name, self.alias, probs, hidden_states)
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


def install_caf_processors(unet, collector):
    """Names like down_0_lip refer to a U-Net block and one of its three branches."""
    units = []
    for name, module in unet.named_modules():
        if '.audio_modules.' not in name or not name.rsplit('.', 1)[-1].startswith('attn2_'):
            continue
        if not hasattr(module, 'set_processor'):
            continue
        pieces = name.split('.')
        if pieces[0] == 'down_blocks':
            layer = f'down_{pieces[1]}'
        elif pieces[0] == 'up_blocks':
            layer = f'up_{pieces[1]}'
        elif pieces[0] == 'mid_block':
            layer = 'mid_0'
        else:
            raise ValueError(name)
        branch = {'attn2_0':'pose', 'attn2_1':'expression', 'attn2_2':'lip'}[pieces[-1]]
        alias = f'{layer}_{branch}'
        module.set_processor(CAFAttentionProcessor(collector, name, alias))
        units.append({'name':name, 'alias':alias})
    if not units:
        raise RuntimeError('No audio cross-attention modules found')
    return units
