"""Original MIS objective averaged over the full development audio clip.

Each update samples exactly one timestep and one80-frame Gaussian tensor for
each of the four paper intervals. Five native16-frame denoiser applications
share that timestep and partition that tensor; their MSEs are averaged before
one PGD sign update. This tests temporal coverage, not a new loss or more PGD
steps. The current portrait stays differentiable in both original image paths.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .attacks import _initial_state, _sample_interval, _save_state
from .io import atomic_json, load_image, load_waveform, log_record, save_image
from .runtime import deadline_epoch
from .victim import HalloVictim


def run(victim, image, waveform, face, directory, seed, stop):
    config = dict(victim.config)
    if (config.get('image_audio_window_mode') != 'all_chunks'
            or config['image_intervals'] != [[0, 100], [100, 200], [300, 400], [900, 1000]]
            or config['image_interval_weights'] != [.25] * 4
            or config['image_loss'] != 'epsilon' or config['iterations'] != 100
            or config['image_attack_frames'] != 16
            or config.get('image_attack_cfg', 1.) != 1.
            or config.get('image_weight_gradient_mode', 'scaled_loss') != 'scaled_loss'):
        raise ValueError('This single-factor trial keeps the original four-interval MIS configuration')
    directory = Path(directory) / 'mis'
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / 'checkpoint.pt'
    original = image.to(victim.device, dtype=torch.float32).reshape(1, 3, 512, 512)
    adversarial, step, rng = _initial_state(checkpoint, original, seed, config, 'mis')
    frames = config['image_attack_frames']
    epsilon, step_size = float(config['image_epsilon']), float(config['image_step'])
    scale = float(config['gradient_loss_scale'])
    victim.collector.clear()
    victim.reset_controls(False)
    with torch.no_grad():
        features, audio_frames = victim.audio_features(waveform)
        if audio_frames != 80 or features.shape[1] != 80:
            raise ValueError('Only the unchanged80-frame development audio is eligible')
        starts = list(range(0, 80, frames))
        tokens = [victim.project_audio(features[:, start:start + frames]) for start in starts]
        condition = victim.prepare_condition(face, frames, False)
    started = time.time()
    while step < 100 and time.time() < stop - 35:
        step_started = time.time()
        adversarial = adversarial.detach().requires_grad_(True)
        latent = victim.encode_image(adversarial)
        static = latent.unsqueeze(2).expand(-1, -1, frames, -1, -1)
        victim.write_reference(latent.repeat(3, 1, 1, 1), condition)
        gradient = torch.zeros_like(adversarial)
        losses, timesteps, chunk_losses, gradient_l2 = [], [], [], []
        for interval_index, (interval, weight) in enumerate(zip(config['image_intervals'], config['image_interval_weights'])):
            t = _sample_interval(interval, rng)
            timestep = torch.tensor([t], device=victim.device, dtype=torch.long)
            # One independent Gaussian tensor per interval, split across the
            # five native temporal contexts; no extra timestep draws per chunk.
            noise = torch.randn((1, latent.shape[1], 80, latent.shape[-2], latent.shape[-1]),
                                generator=rng, dtype=torch.float32).to(victim.device)
            interval_gradient = torch.zeros_like(adversarial)
            values = []
            for chunk_index, start in enumerate(starts):
                current_noise = noise[:, :, start:start + frames]
                noisy = victim.scheduler.add_noise(static, current_noise, timestep)
                output = victim.denoise(noisy, timestep, tokens[chunk_index], condition)
                prediction = victim.noise_prediction(output, noisy, timestep)
                loss = F.mse_loss(prediction, current_noise)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Full-audio MIS loss at step{step + 1},t={t},frame={start}')
                keep = interval_index + 1 < 4 or chunk_index + 1 < len(starts)
                current = torch.autograd.grad(loss * float(weight) * scale, adversarial, retain_graph=keep)[0] / scale
                interval_gradient += current / len(starts)
                values.append(float(loss.detach()))
                del current, output, prediction, loss, noisy, current_noise
            gradient += interval_gradient
            gradient_l2.append(float(interval_gradient.norm()))
            losses.append(sum(values) / len(values))
            chunk_losses.append(values)
            timesteps.append(t)
            del noise, interval_gradient
        if not torch.isfinite(gradient).all() or not gradient.abs().max() > 0:
            raise FloatingPointError(f'Full-audio MIS invalid combined gradient at step{step + 1}')
        with torch.no_grad():
            adversarial = adversarial - step_size * gradient.sign()
            adversarial = torch.maximum(torch.minimum(adversarial, original + epsilon), original - epsilon).clamp(0, 1)
        victim.clear_reference()
        step += 1
        delta = adversarial - original
        log_record(directory / 'optimization.jsonl', {
            'kind': 'mis', 'step': step, 'timesteps': timesteps, 'interval_losses': losses,
            'loss': sum(weight * value for weight, value in zip(config['image_interval_weights'], losses)),
            'audio_window_mode': 'all_chunks', 'audio_window_starts': starts, 'chunk_frames': frames,
            'interval_chunk_losses': chunk_losses, 'weighted_interval_gradient_l2': gradient_l2,
            'timestep_draws_this_update': 4, 'gaussian_tensors_this_update': 4,
            'gaussian_tensor_shape': [1, 4, 80, 64, 64], 'denoiser_calls_this_update': 20,
            'gradient_l1_mean': float(gradient.abs().mean()), 'linf': float(delta.abs().max()),
            'rmse': float(delta.square().mean().sqrt()), 'step_size': step_size,
            'seconds': time.time() - step_started,
            'peak_memory_gb': torch.cuda.max_memory_allocated(victim.device) / 1e9,
        })
        if step % int(config['checkpoint_every']) == 0:
            _save_state(checkpoint, adversarial, step, rng, config, 'mis')
        del latent, static, gradient
    _save_state(checkpoint, adversarial, step, rng, config, 'mis')
    save_image(directory / 'image.png', adversarial)
    result = {'kind': 'mis', 'step': step, 'iterations': 100, 'complete': step == 100,
              'checkpoint': str(checkpoint), 'image': str(directory / 'image.png'),
              'image_linf': float((adversarial - original).abs().max()),
              'seconds_this_call': time.time() - started, 'image_audio_window_mode': 'all_chunks',
              'note': 'Original weighted epsilon MSE and one timestep per paper interval, averaged '
                      'over five native contexts covering80 frames. One Gaussian tensor per interval, '
                      'one PGD update per iteration. Keep both image gradients and the original inference.'}
    atomic_json(directory / 'status.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--max-seconds', type=int, default=1300)
    parser.add_argument('--frozen-plan', help='Required for an independently frozen formal run')
    args = parser.parse_args()
    if not 60 <= args.max_seconds <= 1600:
        raise ValueError('Run in a bounded gpu.sh request')
    stop = min(time.time() + args.max_seconds, deadline_epoch())
    config = json.loads(Path(args.config).read_text())
    ids = json.loads(Path('data/refinement_plan.json').read_text())['dev_ids']
    samples = [sample for sample in json.loads(Path('data/manifest.json').read_text()) if sample['id'] == args.ids]
    if len(samples) != 1:
        raise ValueError('Optimize one paired input per resumable invocation')
    sample = samples[0]
    if sample['split'] == 'dev':
        if args.ids not in ids:
            raise ValueError('This trial is limited to the original eight development pairs')
    else:
        if not args.frozen_plan:
            raise ValueError('Formal full-audio MIS requires an independently frozen plan')
        plan = json.loads(Path(args.frozen_plan).read_text())
        source_path = Path(plan['source_config'])
        source_config = json.loads(source_path.read_text())
        if (sample['split'] != 'test' or sample['id'] not in plan['test_ids']
                or plan.get('attack_module') != 'syncbreaker.mis_full_audio'
                or plan.get('attack_stream') != 'mis'
                or Path(plan['config']).resolve() != Path(args.config).resolve()
                or config != dict(source_config, name=plan['name'])
                or hashlib.sha256(source_path.read_bytes()).hexdigest() != plan['source_sha256']
                or hashlib.sha256(Path(plan['manifest']).read_bytes()).hexdigest() != plan['manifest_sha256']):
            raise ValueError('Full-audio MIS differs from the frozen formal source or protocol')
    directory = Path('outputs') / config['name'] / sample['id']
    status = directory / 'mis/status.json'
    if status.exists() and json.loads(status.read_text()).get('complete'):
        return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    victim = HalloVictim(config)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    seed = config['seed'] + sum((i + 1) * ord(char) for i, char in enumerate(sample['id']))
    result = run(victim, load_image(sample['image']), load_waveform(sample['audio']), face, directory, seed, stop)
    print(json.dumps({'id': sample['id'], **result}), flush=True)


if __name__ == '__main__':
    main()
