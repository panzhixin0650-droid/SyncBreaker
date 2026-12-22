"""MIS with one reparameterized VAE posterior draw per PGD update.

Eq8 does not specify posterior mean versus posterior sampling. This isolated
development route samples the same current-portrait latent for both static and
reference paths; Eq9--14 and the original four interval draws remain unchanged.
Generation continues to use the original Hallo inference posterior mean.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from .attacks import run_mis
from .io import atomic_json, load_image, load_waveform, log_record
from .runtime import deadline_epoch
from .victim import HalloVictim


class PosteriorVictim(HalloVictim):
    def __init__(self, config, *, seed, completed_steps, log_path):
        if config.get('image_posterior_mode') != 'sample_shared_per_update':
            raise ValueError('Explicit posterior-sampling MIS configuration required')
        self.posterior_seed = seed
        self.posterior_step = completed_steps
        self.posterior_log = Path(log_path)
        super().__init__(config)

    def encode_image(self, image):
        posterior = self.vae.encode(image.to(self.device, dtype=torch.float32) * 2 - 1).latent_dist
        # An independent, step-indexed CPU generator preserves the historical
        # timestep/audio-window/diffusion-noise sequence for paired comparison.
        # Resume is exact from the existing main checkpoint step, with no
        # separate random state that could be lost between bounded requests.
        seed = (self.posterior_seed + 1000003 + 104729 * self.posterior_step) % (2 ** 63 - 1)
        generator = torch.Generator(device='cpu').manual_seed(seed)
        noise = torch.randn(posterior.mean.shape, generator=generator, dtype=torch.float32).to(self.device)
        sampled = posterior.mean + posterior.std * noise
        log_record(self.posterior_log, {
            'step': self.posterior_step + 1, 'posterior_seed': seed,
            'posterior_mode': self.config['image_posterior_mode'],
            'posterior_std_mean': float(posterior.std.detach().mean()),
            'posterior_noise_rmse': float((sampled.detach() - posterior.mean.detach()).square().mean().sqrt()),
            'same_latent_for_static_and_reference': True,
            'gradient': 'Reparameterized mean and std both remain differentiable',
        })
        self.posterior_step += 1
        return sampled * 0.18215


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--max-seconds', type=int, default=500)
    parser.add_argument('--frozen-plan', help='Required for a separately frozen formal run')
    args = parser.parse_args()
    stop = min(time.time() + args.max_seconds, deadline_epoch())
    config = json.loads(Path(args.config).read_text())
    if config['iterations'] != 100 or config['image_loss'] != 'epsilon':
        raise ValueError('Keep the original100-step epsilon-prediction MIS')
    samples = [sample for sample in json.loads(Path('data/manifest.json').read_text())
               if sample['id'] in args.ids.split(',')]
    if len(samples) != 1:
        raise ValueError('Optimize exactly one paired input per resumable invocation')
    sample = samples[0]
    if sample['split'] != 'dev':
        if not args.frozen_plan:
            raise ValueError('Formal posterior MIS requires an explicit frozen plan')
        plan = json.loads(Path(args.frozen_plan).read_text())
        source_path = Path(plan['source_config'])
        source_config = json.loads(source_path.read_text())
        if (sample['split'] != 'test' or sample['id'] not in plan['test_ids']
                or plan.get('attack_module') != 'syncbreaker.mis_posterior'
                or plan.get('attack_stream') != 'mis'
                or Path(plan['config']).resolve() != Path(args.config).resolve()
                or config != dict(source_config, name=plan['name'])
                or hashlib.sha256(source_path.read_bytes()).hexdigest() != plan['source_sha256']
                or hashlib.sha256(Path(plan['manifest']).read_bytes()).hexdigest() != plan['manifest_sha256']):
            raise ValueError('Posterior MIS differs from the frozen formal source or protocol')
    directory = Path('outputs') / config['name'] / sample['id']
    target = directory / 'mis'
    status_path = target / 'status.json'
    if status_path.exists() and json.loads(status_path.read_text()).get('complete'):
        return
    checkpoint = target / 'checkpoint.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint.exists() else {}
    completed_steps = int(saved.get('step', 0))
    seed = config['seed'] + sum((index + 1) * ord(char) for index, char in enumerate(sample['id']))
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    victim = PosteriorVictim(config, seed=seed, completed_steps=completed_steps,
                             log_path=target / 'posterior_encoding.jsonl')
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    result = run_mis(victim, load_image(sample['image']), load_waveform(sample['audio']),
                     face, directory, seed, stop)
    result.update(posterior_mode=config['image_posterior_mode'],
                  posterior_draws_this_call=victim.posterior_step - completed_steps,
                  note='Eq8 posterior sampling is a disclosed unspecified choice; '
                       'same sampled latent in static/reference paths, original Eq13/14, '
                       'no extra loss or model training. Generation remains unchanged.')
    atomic_json(status_path, result)
    print(json.dumps({'id': sample['id'], 'step': result['step'], 'complete': result['complete'],
                      'checkpoint': result['checkpoint']}), flush=True)


if __name__ == '__main__':
    main()
