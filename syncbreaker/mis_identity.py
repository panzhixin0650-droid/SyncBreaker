"""Optional MIS development with the current portrait's identity gradient.

Keep Eq8--14, four independent intervals,100 sign-PGD updates and16/255.
The only changed conditioning path is the existing frozen recognition model;
its raw embedding is recomputed from the current portrait each iteration.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .attacks import _initial_state, _save_state, _sample_interval, _audio_slice
from .identity import DifferentiableIdentity
from .io import atomic_json, load_image, load_waveform, log_record, save_image
from .runtime import deadline_epoch


def run(victim, identity, alignment, image, waveform, face, directory, seed, stop):
    config = dict(victim.config)
    if config.get('image_identity_gradient') != 'continuous_clean_alignment':
        raise ValueError('Use an explicitly selected optional identity configuration')
    if config['iterations'] != 100 or config['image_loss'] != 'epsilon':
        raise ValueError('Retain the paper100-step epsilon-prediction MIS')
    frames = int(config.get('image_attack_frames', config['attack_frames']))
    epsilon, step_size = float(config['image_epsilon']), float(config['image_step'])
    scale = float(config['gradient_loss_scale'])
    directory = Path(directory) / 'mis'
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / 'checkpoint.pt'
    original = image.to(victim.device, dtype=torch.float32).reshape(1, 3, 512, 512)
    adversarial, step, rng = _initial_state(checkpoint, original, seed, config, 'mis')
    victim.collector.clear()
    victim.reset_controls(False)
    with torch.no_grad():
        features, _ = victim.audio_features(waveform)
    started = time.time()
    while step < 100 and time.time() < stop - 35:
        step_started = time.time()
        adversarial = adversarial.detach().requires_grad_(True)
        embedding = identity(adversarial, alignment)
        current_face = dict(face, face_emb=embedding)
        condition = victim.prepare_condition(current_face, frames, False)
        latent = victim.encode_image(adversarial)
        static = latent.unsqueeze(2).expand(-1, -1, frames, -1, -1)
        victim.write_reference(latent.repeat(3, 1, 1, 1), condition)
        with torch.no_grad():
            sliced, audio_start = _audio_slice(features, frames, rng)
            tokens = victim.project_audio(sliced)
        gradient = torch.zeros_like(adversarial)
        losses, timesteps = [], []
        intervals, weights = config['image_intervals'], config['image_interval_weights']
        for index, (interval, weight) in enumerate(zip(intervals, weights)):
            t = _sample_interval(interval, rng)
            timestep = torch.tensor([t], device=victim.device, dtype=torch.long)
            noise = torch.randn(static.shape, generator=rng, dtype=torch.float32).to(victim.device)
            noisy = victim.scheduler.add_noise(static, noise, timestep)
            prediction = victim.noise_prediction(victim.denoise(noisy, timestep, tokens, condition), noisy, timestep)
            loss = F.mse_loss(prediction, noise)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite MIS loss with current identity conditioning')
            current = torch.autograd.grad(loss * float(weight) * scale, adversarial,
                                          retain_graph=index + 1 < len(intervals))[0] / scale
            gradient += current
            losses.append(float(loss.detach())); timesteps.append(t)
            del loss, current, prediction, noisy, noise
        if not torch.isfinite(gradient).all() or not gradient.abs().max() > 0:
            raise FloatingPointError('Invalid MIS gradient with current identity conditioning')
        with torch.no_grad():
            adversarial = adversarial - step_size * gradient.sign()
            adversarial = torch.maximum(torch.minimum(adversarial, original + epsilon), original - epsilon).clamp(0, 1)
        victim.clear_reference()
        step += 1
        delta = adversarial - original
        log_record(directory / 'optimization.jsonl', {
            'kind': 'mis', 'step': step, 'timesteps': timesteps, 'interval_losses': losses,
            'loss': sum(float(weight) * loss for weight, loss in zip(weights, losses)),
            'audio_start_frame': audio_start, 'gradient_l1_mean': float(gradient.abs().mean()),
            'linf': float(delta.abs().max()), 'rmse': float(delta.square().mean().sqrt()),
            'step_size': step_size, 'identity_gradient': config['image_identity_gradient'],
            'raw_identity_l2': float(embedding.detach().norm()), 'identity_model_sha256': identity.info['sha256'],
            'classifier_free_guidance': 1., 'seconds': time.time() - step_started,
            'peak_memory_gb': torch.cuda.max_memory_allocated(victim.device) / 1e9})
        del embedding, condition, latent, static, current_face
        if step % int(config['checkpoint_every']) == 0:
            _save_state(checkpoint, adversarial, step, rng, config, 'mis')
    _save_state(checkpoint, adversarial, step, rng, config, 'mis')
    save_image(directory / 'image.png', adversarial)
    result = {'kind': 'mis', 'step': step, 'iterations': 100, 'complete': step == 100,
              'checkpoint': str(checkpoint), 'image': str(directory / 'image.png'),
              'seconds_this_call': time.time() - started,
              'image_linf': float((adversarial - original).abs().max()),
              'identity_model': identity.info, 'identity_alignment': alignment,
              'tf32_allowed': True,
              'note': 'Original Eq13 with current raw identity embedding; no additional loss or model training.'}
    atomic_json(directory / 'status.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--max-seconds', type=int, default=600)
    args = parser.parse_args()
    stop = min(time.time() + args.max_seconds, deadline_epoch())
    config = json.loads(Path(args.config).read_text())
    samples = [sample for sample in json.loads(Path('data/manifest.json').read_text()) if sample['id'] in args.ids.split(',')]
    if len(samples) != 1 or samples[0]['split'] != 'dev':
        raise ValueError('This entrypoint is limited to a single original development sample')
    sample = samples[0]
    directory = Path('outputs') / config['name'] / sample['id']
    if (directory / 'mis/status.json').exists() and json.loads((directory / 'mis/status.json').read_text()).get('complete'):
        return
    profile = json.loads((Path('outputs/identity_profile') / sample['id'] / 'status.json').read_text())
    if not profile.get('conversion_valid'):
        raise ValueError('Identity conversion has not been numerically checked')
    torch.set_num_threads(4)
    # Match the unchanged victim CLI's numerical settings during actual PGD.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from .victim import HalloVictim
    identity = DifferentiableIdentity()
    if identity.info['sha256'] != profile['model']['sha256']:
        raise ValueError('Current identity weights differ from the validated source')
    victim = HalloVictim(config)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    seed = config['seed'] + sum((index + 1) * ord(char) for index, char in enumerate(sample['id']))
    result = run(victim, identity, profile['alignment'], load_image(sample['image']),
                 load_waveform(sample['audio']), face, directory, seed, stop)
    print(json.dumps({'id': sample['id'], 'step': result['step'], 'complete': result['complete'],
                      'checkpoint': result['checkpoint']}), flush=True)


if __name__ == '__main__':
    main()
