#!/usr/bin/env python3
"""Measure whether each MIS interval's gradient DIRECTION is useful, not just large.

Round 2 rejected one gradient-combination candidate
(`normalized_weighted_sum`). That result does not show that [900,1000) carries
little information -- it only shows that equalizing directional influence hurt.
Small magnitude and low information are different claims, and the earlier work
log conflated them. This script measures the direction question directly.

For each interval it reports, per optimization step:

  * `self_consistency`  -- cosine similarity between this interval's gradient at
    consecutive steps. A direction that is merely noisy flips sign run to run
    and averages near zero; a direction carrying real signal persists.
  * `agreement`         -- cosine similarity between this interval's gradient
    and the sum of the other three. Near zero means the interval pulls in a
    direction unrelated to the rest; negative means it actively opposes them.
  * `sign_agreement`    -- fraction of pixels where this interval's gradient
    sign matches the combined gradient's sign. This is what actually matters
    under PGD, which applies `gradient.sign()`.

Everything is computed on DEVELOPMENT inputs only, from the frozen round-1 and
round-2 configurations, with the paper's four intervals, uniform weights and
epsilon loss unchanged. It runs no PGD updates and writes no adversarial image:
it re-evaluates gradients at a fixed reference point, so it cannot alter any
existing result.

The reference point is the ORIGINAL clean image, not a checkpoint, so the
measurement is independent of whichever arm's trajectory happened to be stored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .io import atomic_json
from .paired_mis_diagnosis import (CANONICAL_INTERVALS, PurposeSplitRng, image_stream_seed,
                                   interval_rank)
from .runtime import deadline_epoch


def cosine(a, b):
    return float(F.cosine_similarity(a.flatten().unsqueeze(0), b.flatten().unsqueeze(0)).item())


def measure(victim, image, waveform, face, sample_id, intervals, replicate, steps, stop_at):
    """Per-step per-interval gradients at a fixed point; returns a record list."""
    config = dict(victim.config)
    original = image.to(victim.device, dtype=torch.float32).reshape(1, 3, 512, 512)
    frames = int(config.get('image_attack_frames', config['attack_frames']))
    scale = float(config['gradient_loss_scale'])
    if config['image_loss'] != 'epsilon':
        raise ValueError('Keep the paper epsilon-prediction nullifying loss')

    base_seed = image_stream_seed(config, sample_id)
    rng = PurposeSplitRng(base_seed, intervals, replicate)

    victim.collector.clear()
    victim.reset_controls(False)
    with torch.no_grad():
        features, _ = victim.audio_features(waveform)
        condition = victim.prepare_condition(face, frames, False)

    records, previous = [], {}
    for step in range(steps):
        if time.time() > stop_at - 45:
            break
        # Fixed reference point: the clean image. No PGD update is applied.
        point = original.detach().clone().requires_grad_(True)
        latent = victim.encode_image(point)
        static_latent = latent.unsqueeze(2).expand(-1, -1, frames, -1, -1)
        victim.write_reference(latent.repeat(3, 1, 1, 1), condition, cfg=False)

        with torch.no_grad():
            available = max(1, features.shape[1] - frames + 1)
            audio_start = int(torch.randint(0, available, (1,), generator=rng.audio))
            tokens = victim.project_audio(features[:, audio_start:audio_start + frames])

        gradients, losses, timesteps, ranks = {}, {}, {}, []
        for index, interval in enumerate(intervals):
            rank = interval_rank(interval)
            generator = rng.intervals[rank]
            low, high = int(interval[0]), min(int(interval[1]), 1000)
            t = int(torch.randint(low, high, (1,), generator=generator))
            timestep = torch.tensor([t], device=victim.device, dtype=torch.long)
            noise = torch.randn(static_latent.shape, generator=generator,
                                dtype=torch.float32).to(victim.device)
            noisy = victim.scheduler.add_noise(static_latent, noise, timestep)
            output = victim.denoise(noisy, timestep, tokens, condition)
            prediction = victim.noise_prediction(output, noisy, timestep)
            loss = F.mse_loss(prediction, noise)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'loss nonfinite at step {step + 1}, t={t}')
            grad = torch.autograd.grad(loss * scale, point,
                                       retain_graph=index + 1 < len(intervals))[0] / scale
            gradients[rank] = grad.detach().clone()
            losses[rank] = float(loss.detach())
            timesteps[rank] = t
            ranks.append(rank)
            del output, prediction, loss, grad
        victim.clear_reference()

        combined = torch.zeros_like(original)
        for rank in ranks:
            combined += gradients[rank] / len(ranks)
        combined_sign = combined.sign()

        row = {'step': step + 1, 'sample_id': sample_id, 'replicate': replicate,
               'audio_start_frame': audio_start, 'intervals': {}}
        for rank in ranks:
            grad = gradients[rank]
            magnitude = float(grad.abs().mean())
            others = torch.zeros_like(original)
            for other in ranks:
                if other != rank:
                    others += gradients[other]
            entry = {'interval': CANONICAL_INTERVALS[rank], 'timestep': timesteps[rank],
                     'loss': losses[rank], 'grad_l1_mean': magnitude,
                     'agreement_with_others': cosine(grad, others) if magnitude > 0 else None,
                     'sign_agreement_with_combined':
                         float((grad.sign() == combined_sign).float().mean()) if magnitude > 0 else None}
            # Consecutive-step self consistency: is the direction reproducible
            # at the same point under a fresh timestep and noise draw?
            if rank in previous and magnitude > 0:
                entry['self_consistency_vs_previous_step'] = cosine(grad, previous[rank])
            row['intervals'][str(rank)] = entry
            previous[rank] = grad
        records.append(row)
        del gradients, combined, combined_sign
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', default='data/devdiag_paired_mis_20261028_plan.json')
    parser.add_argument('--ids', required=True)
    parser.add_argument('--replicate', type=int, default=0)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--max-seconds', type=int, default=600)
    parser.add_argument('--out', default='outputs/gradient_direction_20261028')
    args = parser.parse_args()
    stop_at = min(time.time() + args.max_seconds, deadline_epoch())

    plan = json.loads(Path(args.plan).read_text())
    if plan.get('purpose') != 'development_diagnosis':
        raise ValueError('Development plans only')
    entry = plan['replicate_configs'][str(args.replicate)]
    config_path = Path(entry['config'])
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != entry['config_sha256']:
        raise ValueError(f'{config_path} changed after the plan was written')
    config = json.loads(config_path.read_text())

    samples = [s for s in json.loads(Path(plan['manifest']).read_text())
               if s['id'] in args.ids.split(',')]
    if len(samples) != 1:
        raise ValueError('One development input per invocation')
    sample = samples[0]
    if sample['split'] != 'dev' or sample['id'] not in plan['dev_ids']:
        raise ValueError('Development diagnosis only; no test-set inputs through this entry')

    from .victim import HalloVictim
    from .io import load_image, load_waveform

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    victim = HalloVictim(config)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    intervals = plan['arms'][0]['intervals']

    records = measure(victim, load_image(sample['image']), load_waveform(sample['audio']),
                      face, sample['id'], intervals, args.replicate, args.steps, stop_at)
    out = Path(args.out) / f'rep{args.replicate}' / sample['id']
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'gradient_directions.json', {
        'sample_id': sample['id'], 'protocol': sample['protocol'], 'split': sample['split'],
        'replicate': args.replicate, 'intervals': intervals, 'steps_measured': len(records),
        'config': str(config_path), 'config_sha256': entry['config_sha256'],
        'reference_point': 'clean input image, no PGD update applied',
        'purpose': 'Test whether each interval gradient direction is informative, '
                   'independent of its magnitude. Round 2 rejected one combination rule; '
                   'it did not establish that a small-magnitude interval is uninformative.',
        'records': records})
    print(json.dumps({'sample_id': sample['id'], 'replicate': args.replicate,
                      'steps_measured': len(records), 'out': str(out)}), flush=True)


if __name__ == '__main__':
    main()
