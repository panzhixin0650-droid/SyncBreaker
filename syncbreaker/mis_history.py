"""MIS with neutral history frames during optimization, an unpublished choice.

The current portrait remains the differentiable static target and reference.
The two unavailable history frames use normalized-zero (gray) pixels, as in
the preserved public Silencer attack. This changes only their conditioning;
Eq8--14, all four intervals,100 PGD updates and the original budget remain.
Generation always uses the original Hallo inference implementation.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from .attacks import run_mis
from .io import atomic_json, load_image, load_waveform
from .runtime import deadline_epoch
from .victim import HalloVictim


class NeutralHistoryVictim(HalloVictim):
    def __init__(self, config):
        if config.get('image_motion_reference_mode') != 'neutral_gray':
            raise ValueError('Explicit neutral-history MIS configuration required')
        super().__init__(config)
        with torch.no_grad():
            # Hallo/Silencer normalized-zero pixels correspond to0.5 in the
            # original[0,1] image domain, not black pixels or a zero latent.
            neutral = torch.full((1, 3, 512, 512), .5, device=self.device)
            self.neutral_reference = super().encode_image(neutral).detach()
        self.reference_calls = 0

    def write_reference(self, ref_latents, condition, cfg=False):
        if ref_latents.shape[0] != 3:
            raise ValueError('Keep one current portrait and two history slots')
        reference = torch.cat([ref_latents[:1], self.neutral_reference.repeat(2, 1, 1, 1)])
        self.reference_calls += 1
        return super().write_reference(reference, condition, cfg=cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--max-seconds', type=int, default=500)
    parser.add_argument('--frozen-plan')
    args = parser.parse_args()
    stop = min(time.time() + args.max_seconds, deadline_epoch())
    config = json.loads(Path(args.config).read_text())
    if config['iterations'] != 100 or config['image_loss'] != 'epsilon':
        raise ValueError('Keep the original100-step epsilon-prediction MIS')
    samples = [sample for sample in json.loads(Path('data/manifest.json').read_text())
               if sample['id'] in args.ids.split(',')]
    if len(samples) != 1:
        raise ValueError('Optimize one original paired input per invocation')
    sample = samples[0]
    if sample['split'] != 'dev':
        if not args.frozen_plan:
            raise ValueError('A formal history choice needs an independently frozen plan')
        plan = json.loads(Path(args.frozen_plan).read_text())
        source_path = Path(plan['source_config'])
        source = json.loads(source_path.read_text())
        if (sample['split'] != 'test' or sample['id'] not in plan['test_ids']
                or plan.get('attack_module') != 'syncbreaker.mis_history'
                or plan.get('attack_stream') != 'mis'
                or Path(plan['config']).resolve() != Path(args.config).resolve()
                or config != dict(source, name=plan['name'])
                or hashlib.sha256(source_path.read_bytes()).hexdigest() != plan['source_sha256']
                or hashlib.sha256(Path(plan['manifest']).read_bytes()).hexdigest() != plan['manifest_sha256']):
            raise ValueError('Neutral-history MIS differs from the frozen source/protocol')
    directory = Path('outputs') / config['name'] / sample['id']
    status_path = directory / 'mis/status.json'
    if status_path.exists() and json.loads(status_path.read_text()).get('complete'):
        return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    victim = NeutralHistoryVictim(config)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    seed = config['seed'] + sum((index + 1) * ord(char) for index, char in enumerate(sample['id']))
    result = run_mis(victim, load_image(sample['image']), load_waveform(sample['audio']),
                     face, directory, seed, stop)
    result.update(image_motion_reference_mode=config['image_motion_reference_mode'],
                  reference_calls_this_invocation=victim.reference_calls,
                  neutral_latent_l2=float(victim.neutral_reference.norm()),
                  note='Only the two unavailable history slots change during optimization. '
                       'Current portrait remains differentiable in both paths; no extra loss, '
                       'pretrained-network update, inference change or budget change.')
    atomic_json(status_path, result)
    print(json.dumps({'id': sample['id'], 'step': result['step'], 'complete': result['complete'],
                      'checkpoint': result['checkpoint']}), flush=True)


if __name__ == '__main__':
    main()
