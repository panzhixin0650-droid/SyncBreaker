"""Development-only use of Hallo's training noise schedule in Eq13 or Eq18.

Hallo explicitly trains with scaled_linear betas; stage2 validation and public
inference use linear betas. The SyncBreaker paper does not identify which schedule its
optimization uses. Change only this unpublished choice, one stream at a time;
keep epsilon MSE (not velocity loss), the existing PGD code and inference.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from diffusers import DDIMScheduler
from omegaconf import OmegaConf

from .attacks import run_caf, run_mis
from .io import atomic_json, load_image, load_waveform
from .runtime import deadline_epoch
from .victim import HalloVictim


CHOICES = {'mis': 'image_noise_schedule', 'caf': 'audio_noise_schedule'}


def frozen(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'Preserve the existing schedule specification: {path}')
    if not path.exists():
        atomic_json(path, value)


def training_scheduler(victim):
    """Verify the single change against both public Hallo training configs."""
    sources = []
    expected = None
    for stage in ('stage1', 'stage2'):
        path = victim.root / f'vendor/hallo/configs/train/{stage}.yaml'
        official = OmegaConf.to_container(OmegaConf.load(path))
        kwargs = dict(official['noise_scheduler_kwargs'])
        if official['enable_zero_snr']:
            kwargs.update(rescale_betas_zero_snr=True, timestep_spacing='trailing',
                          prediction_type='v_prediction')
        kwargs['beta_schedule'] = 'scaled_linear'
        scheduler = DDIMScheduler(**kwargs)
        if expected is not None and not torch.equal(expected.alphas_cumprod, scheduler.alphas_cumprod):
            raise ValueError('The two public training schedules differ; do not silently choose one')
        expected = scheduler
        script = victim.root / f'vendor/hallo/scripts/train_{stage}.py'
        sources.append({'config': str(path.relative_to(victim.root)),
                        'config_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'script': str(script.relative_to(victim.root)),
                        'script_sha256': hashlib.sha256(script.read_bytes()).hexdigest(),
                        'noise_scheduler_kwargs': kwargs})
    changed = DDIMScheduler.from_config(victim.scheduler.config, beta_schedule='scaled_linear')
    if not torch.equal(changed.alphas_cumprod, expected.alphas_cumprod):
        raise ValueError('Changing only beta_schedule does not match official training alpha values')
    if (changed.config.prediction_type != 'v_prediction'
            or changed.config.num_train_timesteps != 1000
            or victim.scheduler.config.beta_schedule != 'linear'):
        raise ValueError('Keep the existing public Hallo velocity predictor and1000-step schedule')
    if torch.equal(changed.alphas_cumprod, victim.scheduler.alphas_cumprod):
        raise ValueError('The proposed schedule is unchanged; no duplicate experiment')
    timesteps = [0, 50, 99, 100, 150, 199, 300, 350, 399, 700, 900, 950, 998, 999]
    evidence = {'official_training_sources': sources,
                'only_changed_scheduler_key': 'beta_schedule',
                'optimization_beta_schedule': changed.config.beta_schedule,
                'generation_beta_schedule': victim.scheduler.config.beta_schedule,
                'prediction_type': changed.config.prediction_type,
                'epsilon_conversion': 'sqrt(alpha_bar)*model_velocity + sqrt(1-alpha_bar)*noisy_latent',
                'timesteps': timesteps,
                'optimization_alpha_bar': changed.alphas_cumprod[timesteps].tolist(),
                'generation_alpha_bar': victim.scheduler.alphas_cumprod[timesteps].tolist(),
                'optimization_alpha_sha256': hashlib.sha256(changed.alphas_cumprod.numpy().tobytes()).hexdigest(),
                'generation_alpha_sha256': hashlib.sha256(victim.scheduler.alphas_cumprod.numpy().tobytes()).hexdigest()}
    return changed, evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--max-seconds', type=int, default=500)
    args = parser.parse_args()
    if not 60 <= args.max_seconds <= 1700:
        raise ValueError('Keep optimization within this paper\'s bounded gpu.sh request')
    stop = min(time.time() + args.max_seconds, deadline_epoch())
    config = json.loads(Path(args.config).read_text())
    selected = [stream for stream, key in CHOICES.items() if key in config]
    if len(selected) != 1 or config[CHOICES[selected[0]]] != 'hallo_training_scaled_linear':
        raise ValueError('Change the diffusion schedule in exactly one stream')
    stream = selected[0]
    source = Path('configs/full_caf_original.json')
    base = json.loads(source.read_text())
    if config != dict(base, name=config['name'], **{CHOICES[stream]: 'hallo_training_scaled_linear'}):
        raise ValueError('This trial changes only the noise schedule; preserve formulas/steps/budgets')
    plan_path = Path('data/schedule_refinement_plan.json')
    plan = json.loads(plan_path.read_text())
    cases = [case for case in plan['cases'] if case['name'] == config['name']]
    if (len(cases) != 1 or cases[0]['stream'] != stream
            or cases[0]['attack_module'] != 'syncbreaker.schedule_refinement'
            or Path(cases[0]['config']).resolve() != Path(args.config).resolve()
            or cases[0]['source_sha256'] != hashlib.sha256(source.read_bytes()).hexdigest()):
        raise ValueError('Use the frozen development case')
    samples = [sample for sample in json.loads(Path('data/manifest.json').read_text())
               if sample['id'] in args.ids.split(',')]
    if len(samples) != 1 or samples[0]['split'] != 'dev' or samples[0]['id'] not in plan['dev_ids']:
        raise ValueError('One of the original eight development pairs is required')
    sample = samples[0]
    directory = Path('outputs') / config['name'] / sample['id']
    status_path = directory / stream / 'status.json'
    if status_path.exists() and json.loads(status_path.read_text()).get('complete'):
        print(json.dumps({'id': sample['id'], 'event': 'already_complete'}), flush=True)
        return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    victim = HalloVictim(config)
    scheduler, evidence = training_scheduler(victim)
    evidence.update(id=sample['id'], stream=stream, config=config,
                    note='An unpublished attack noise-schedule choice, not a proven correction. '
                         'The separate ordinary CLI generates using the unchanged linear inference schedule. '
                         'All original100 PGD updates, noise samples, intervals, weights and input budgets remain.')
    frozen(directory / stream / 'schedule_specification.json', evidence)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    seed = config['seed'] + sum((index + 1) * ord(char) for index, char in enumerate(sample['id']))
    if stream == 'caf':
        seed += 1000000
    original_scheduler = victim.scheduler
    try:
        victim.scheduler = scheduler
        result = (run_mis if stream == 'mis' else run_caf)(
            victim, load_image(sample['image']), load_waveform(sample['audio']), face, directory, seed, stop)
    finally:
        victim.scheduler = original_scheduler
    result.update(optimization_noise_schedule='hallo_training_scaled_linear',
                  schedule_specification=str(directory / stream / 'schedule_specification.json'),
                  inference_noise_schedule='original_linear')
    atomic_json(status_path, result)
    print(json.dumps({'id': sample['id'], 'stream': stream, 'step': result['step'],
                      'complete': result['complete'], 'checkpoint': result['checkpoint']}), flush=True)


if __name__ == '__main__':
    main()
