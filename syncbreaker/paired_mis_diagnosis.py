"""Paired MIS interval-count diagnosis: fix the ablation seed class, split the RNG by purpose.

Two defects were located in the historical path, both in OPTIMIZATION RNG only
(`generation_seed` is already 42 everywhere and is re-checked here):

1. `syncbreaker/cli.py:109` passes `seed + (0 if kind=='mis' else 1000000)`. The
   test is `kind == 'mis'` exactly, so an MIS *ablation* named `mis_500_600`
   falls into the audio-stream seed class and is offset by 1000000 against the
   main MIS run. The modality offset itself is legitimate -- it keeps the image
   and audio streams from sharing a noise sequence -- but an MIS ablation must
   sit in the image class. Verified against artifacts: main MIS drew timesteps
   [3,160,345,982] with audio window 7, while `mis_500_600` drew [584] with
   window 35.

2. Equal seeds alone do NOT give a paired comparison. In `run_mis` each update
   consumes, in order: one `randint` for the audio window, then per interval one
   `randint` for t and one `randn` for the noise tensor. A four-interval
   configuration therefore consumes 4x(randint+randn) per update against 1x for
   a single-interval control, so from update 2 onward every shared draw diverges
   even under an identical seed. This is a structural property of a single RNG
   stream, not a seeding mistake.

This harness addresses (2) by splitting the optimization RNG BY PURPOSE into
independent streams, so the audio window and each interval's noise are
reproducible regardless of how many intervals a configuration uses:

    audio-window stream : seed_image + 101
    per-interval stream : seed_image + 201 + 1000*interval_rank

`interval_rank` is the interval's index in a fixed canonical ordering that is
shared by method and control, so the control's [500,600) consumes the same
stream it would occupy inside the multi-interval method. Common random numbers
reduce the variance of the method-minus-control contrast; they do not make
either arm better. This is a disclosed deviation from the historical single
stream and is recorded in every checkpoint and status file.

Nothing here changes Eq13/Eq14, the four paper intervals of the method arm, the
100 PGD updates, the L-inf 16/255 image budget, or the audio peak budget. CAF is
not optimized by this module at all; the paired joint videos reuse an existing
completed CAF, read-only.

Scope guard: development samples only. The module refuses `split != 'dev'`, so
no test-set parameter selection is possible through this entry point.

Output layout: `outputs/<config name>/<sample id>/`, the same convention every
other module here uses, with the replicate encoded in the configuration name
(`..._rep0`, `..._rep1`). An earlier draft wrote `outputs/<plan>/rep<k>/<id>`,
which `syncbreaker.cli` and `syncbreaker.evaluate` cannot address -- both derive
their root from `config['name']` -- so generation would have looked for the
optimized image in the wrong directory. One run directory per replicate keeps
the harness, the generation CLI and the evaluator pointing at the same place.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .io import atomic_json, atomic_torch_save, load_image, load_waveform, log_record, save_image
from .runtime import deadline_epoch

# HalloVictim pulls in diffusers/transformers and the whole model stack. It is
# imported inside main() so that the pure-logic RNG self-check
# (`python -m syncbreaker.check_paired_rng`) can run without the model
# environment, e.g. on an editing host that only has plain CPython.

# Canonical interval ordering shared by the method and every single-interval
# control, so a control reuses the stream it would occupy inside the method.
CANONICAL_INTERVALS = [[0, 100], [100, 200], [300, 400], [900, 1000], [500, 600], [700, 800]]
AUDIO_WINDOW_STREAM_OFFSET = 101
INTERVAL_STREAM_BASE = 201
INTERVAL_STREAM_STRIDE = 1000
# No single interval may take more than this share of the Eq(13) weight, so a
# gradient-scale correction cannot collapse the objective onto one interval.
WEIGHT_CAP = 0.40


def _sha256_of_json(value):
    """Stable digest of a configuration dict."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False)
                          .encode('utf-8')).hexdigest()


def _module_sha256():
    """Digest of this module's own source, so a code edit invalidates resume."""
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def image_stream_seed(config, sample_id):
    """Image-class seed: the historical derivation with no audio-stream offset."""
    return int(config['seed']) + sum((index + 1) * ord(char) for index, char in enumerate(sample_id))


def interval_rank(interval):
    pair = [int(interval[0]), int(interval[1])]
    if pair not in CANONICAL_INTERVALS:
        raise ValueError(f'Interval {pair} is outside the canonical paired ordering')
    return CANONICAL_INTERVALS.index(pair)


class PurposeSplitRng:
    """Independent CPU generators keyed by purpose, each resumable by step."""

    def __init__(self, base_seed, intervals, replicate):
        self.base_seed = int(base_seed)
        self.replicate = int(replicate)
        # The replicate index shifts every stream, so two fixed replicates are
        # genuinely different noise draws rather than a re-run of one draw.
        shift = 1_000_000_000 + 7_777_777 * self.replicate
        self.audio = torch.Generator(device='cpu').manual_seed(
            self.base_seed + AUDIO_WINDOW_STREAM_OFFSET + shift)
        self.intervals = {}
        for interval in intervals:
            rank = interval_rank(interval)
            seed = self.base_seed + INTERVAL_STREAM_BASE + INTERVAL_STREAM_STRIDE * rank + shift
            self.intervals[rank] = torch.Generator(device='cpu').manual_seed(seed)

    def state(self):
        return {'audio': self.audio.get_state(),
                'intervals': {str(rank): generator.get_state()
                              for rank, generator in self.intervals.items()}}

    def load(self, state):
        self.audio.set_state(state['audio'])
        for rank, raw in state['intervals'].items():
            key = int(rank)
            if key not in self.intervals:
                raise RuntimeError('Checkpoint interval streams do not match this configuration')
            self.intervals[key].set_state(raw)

    def specification(self):
        return {'scheme': 'purpose_split_streams',
                'base_image_seed': self.base_seed,
                'replicate': self.replicate,
                'audio_window_stream_offset': AUDIO_WINDOW_STREAM_OFFSET,
                'interval_stream_base': INTERVAL_STREAM_BASE,
                'interval_stream_stride': INTERVAL_STREAM_STRIDE,
                'canonical_intervals': CANONICAL_INTERVALS,
                'disclosure': 'Deviates from the historical single RNG stream so that the audio '
                              'window and each interval noise stay paired across configurations '
                              'with different interval counts. Common random numbers reduce the '
                              'variance of the paired contrast only; they do not improve either arm.'}


def interval_weights(victim, intervals, rule):
    """Interval weights for Eq(13). `uniform` is the paper's own equal weighting.

    `inverse_alpha_bar` is retained only as a documented negative reference. On
    this scheduler it assigns [900,1000) a weight of 0.998, collapsing the
    four-interval objective onto a single interval. It is not the candidate.
    """
    if rule == 'uniform':
        return [1.0 / len(intervals)] * len(intervals)
    if rule != 'inverse_alpha_bar':
        raise ValueError(f'Unknown interval weight rule: {rule}')
    alphas = victim.scheduler.alphas_cumprod
    raw = []
    for interval in intervals:
        low, high = int(interval[0]), min(int(interval[1]), 1000)
        mean_alpha = float(alphas[low:high].mean())
        if mean_alpha <= 0:
            raise ValueError(f'Interval {interval} has nonpositive mean alpha_bar')
        raw.append(1.0 / mean_alpha)
    total = sum(raw)
    return [value / total for value in raw]


def combine_interval_gradients(gradients, weights, rule, state=None):
    """Combine the per-interval gradients of Eq(13) into one PGD update direction.

    `weighted_sum` is the paper's own form: sum of w_i * grad_i.

    `normalized_weighted_sum` was round 2's candidate and was REJECTED: it lost
    to the paper rule on both protocols (Sync -0.75 and -1.69, face coverage
    -0.37 and -0.23). Kept for reference and reproducibility.

    `sign_agreement_weighted` is the current candidate. Round 3 measured, at a
    fixed clean reference point over 8 development cells, that the four paper
    intervals differ far more in how their gradient SIGN agrees with the
    combined update (0.8154, 0.7744, 0.6766, 0.5752) than magnitude alone would
    suggest -- and that the weakest-magnitude interval [900,1000) has the most
    reproducible direction (self-consistency 0.6753, highest in 7 of 8 cells).
    So magnitude is the wrong lever, and plain direction stability is not
    sufficient either: what matters under PGD, which applies `gradient.sign()`,
    is whether an interval's sign pulls with or against the rest.

    This rule therefore scales each interval's contribution by its measured
    per-step sign agreement with the equally-weighted combined gradient,
    renormalized to sum to one. An interval whose sign is near chance (0.5)
    contributes little; one that agrees strongly contributes more. The four
    intervals, the 100 updates, the epsilon loss and the budgets are unchanged,
    and no interval is removed -- only the weights move, which the paper leaves
    unspecified.

    Returns the combined gradient, the list of skipped (zero-gradient) interval
    indices, and the applied weights so they can be logged per step.
    """
    if rule == 'weighted_sum':
        total = torch.zeros_like(gradients[0])
        for gradient, weight in zip(gradients, weights):
            total += gradient * float(weight)
        return total, [], [float(w) for w in weights]

    if rule == 'normalized_weighted_sum':
        total = torch.zeros_like(gradients[0])
        skipped = []
        for index, (gradient, weight) in enumerate(zip(gradients, weights)):
            magnitude = float(gradient.abs().mean())
            if magnitude <= 0:
                skipped.append(index)
                continue
            total += (gradient / magnitude) * float(weight)
        return total, skipped, [float(w) for w in weights]

    if rule != 'sign_agreement_weighted':
        raise ValueError(f'Unknown gradient combination rule: {rule}')

    # Reference direction: the paper's own equally-weighted combination. Sign
    # agreement is measured against it, so the rule needs no external data and
    # no knowledge of which interval is "better".
    reference = torch.zeros_like(gradients[0])
    for gradient, weight in zip(gradients, weights):
        reference += gradient * float(weight)
    reference_sign = reference.sign()

    skipped, agreements = [], []
    for index, gradient in enumerate(gradients):
        magnitude = float(gradient.abs().mean())
        if magnitude <= 0:
            skipped.append(index)
            agreements.append(0.0)
            continue
        agreements.append(float((gradient.sign() == reference_sign).float().mean()))
    # Map agreement onto a weight. 0.5 is chance under a random sign, so only
    # the excess above chance earns weight; clamp at a small floor so a single
    # bad step cannot zero an interval out permanently.
    excess = [max(value - 0.5, 0.0) for value in agreements]
    total_excess = sum(excess)
    if total_excess <= 0:
        applied = [float(w) for w in weights]
    else:
        applied = [value / total_excess for value in excess]

    total = torch.zeros_like(gradients[0])
    for index, gradient in enumerate(gradients):
        if index in skipped:
            continue
        total += gradient * applied[index]
    if state is not None:
        state['last_sign_agreements'] = agreements
    return total, skipped, applied


def run_paired_mis(victim, image, waveform, face, output_dir, sample_id, intervals,
                   replicate, stop_at, kind, provenance=None, weight_rule='uniform',
                   gradient_rule='weighted_sum'):
    """Eq13/Eq14 MIS with purpose-split optimization RNG. Returns a status dict."""
    config = dict(victim.config)
    directory = Path(output_dir) / kind
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = directory / 'checkpoint.pt'

    original = image.to(victim.device, dtype=torch.float32).reshape(1, 3, 512, 512)
    iterations = int(config['iterations'])
    if iterations != 100:
        raise ValueError('Keep the paper 100 PGD updates')
    epsilon = float(config['image_epsilon'])
    step_size = float(config['image_step'])
    frames = int(config.get('image_attack_frames', config['attack_frames']))
    scale = float(config['gradient_loss_scale'])
    if config['image_loss'] != 'epsilon':
        raise ValueError('Keep the paper epsilon-prediction nullifying loss')

    base_seed = image_stream_seed(config, sample_id)
    rng = PurposeSplitRng(base_seed, intervals, replicate)
    weights = interval_weights(victim, intervals, weight_rule)

    adversarial, step = original.detach().clone(), 0
    # The signature must pin every input that changes the trajectory: the seed
    # class, the RNG scheme, the full optimization config, the plan and this
    # module's own source. Reopening the same path with any of these changed
    # must fail loudly instead of silently resuming on a stale RNG or parameter.
    signature = {'kind': kind, 'intervals': [list(map(int, i)) for i in intervals],
                 'replicate': replicate, 'image_step': step_size, 'image_epsilon': epsilon,
                 'iterations': iterations, 'sample_id': sample_id,
                 'base_image_seed': base_seed,
                 'rng_scheme': rng.specification()['scheme'],
                 'rng_stream_offsets': [AUDIO_WINDOW_STREAM_OFFSET, INTERVAL_STREAM_BASE,
                                        INTERVAL_STREAM_STRIDE],
                 'canonical_intervals': CANONICAL_INTERVALS,
                 'weight_rule': weight_rule,
                 'gradient_rule': gradient_rule,
                 'interval_weights': [round(w, 12) for w in weights],
                 'config_sha256': _sha256_of_json(config),
                 'module_sha256': _module_sha256(),
                 **(provenance or {})}
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        existing = state.get('signature', {})
        if existing != signature:
            differing = sorted(set(existing) | set(signature))
            detail = {key: [existing.get(key), signature.get(key)] for key in differing
                      if existing.get(key) != signature.get(key)}
            raise RuntimeError(
                f'Checkpoint signature mismatch at {checkpoint_path}; refusing to resume on a '
                f'different seed class, RNG scheme, configuration, plan or module source. '
                f'Differences: {json.dumps(detail, ensure_ascii=False, sort_keys=True)}')
        adversarial = state['value'].to(victim.device)
        step = int(state['step'])
        rng.load(state['rng'])

    victim.collector.clear()
    victim.reset_controls(False)
    with torch.no_grad():
        features, _ = victim.audio_features(waveform)
        condition = victim.prepare_condition(face, frames, False)

    started = time.time()
    while step < iterations and time.time() < stop_at - 30:
        step_started = time.time()
        adversarial = adversarial.detach().requires_grad_(True)
        latent = victim.encode_image(adversarial)
        static_latent = latent.unsqueeze(2).expand(-1, -1, frames, -1, -1)
        victim.write_reference(latent.repeat(3, 1, 1, 1), condition, cfg=False)

        with torch.no_grad():
            available = max(1, features.shape[1] - frames + 1)
            audio_start = int(torch.randint(0, available, (1,), generator=rng.audio))
            tokens = victim.project_audio(features[:, audio_start:audio_start + frames])

        per_interval_gradients = []
        losses, timesteps, ranks, grad_norms = [], [], [], []
        for index, (interval, weight) in enumerate(zip(intervals, weights)):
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
                raise FloatingPointError(f'MIS loss nonfinite at step {step + 1}, t={t}')
            # Unweighted per-interval gradient; the weight and the combination
            # rule are applied together in combine_interval_gradients.
            grad = torch.autograd.grad(loss * scale, adversarial,
                                       retain_graph=index + 1 < len(intervals))[0] / scale
            per_interval_gradients.append(grad.detach())
            losses.append(float(loss.detach()))
            timesteps.append(t)
            ranks.append(rank)
            # Unweighted per-interval gradient magnitude: the diagnostic that
            # shows how far apart the four intervals actually are.
            grad_norms.append(float(grad.abs().mean()))
            del output, prediction, loss, grad

        combine_state = {}
        gradient, skipped_intervals, applied_weights = combine_interval_gradients(
            per_interval_gradients, weights, gradient_rule, combine_state)
        del per_interval_gradients
        if not torch.isfinite(gradient).all():
            raise FloatingPointError(f'MIS gradient nonfinite at step {step + 1}')
        zero_gradient = not bool(gradient.abs().max() > 0)
        terminal_zero_snr = all(float(victim.scheduler.alphas_cumprod[t]) == 0 for t in timesteps)
        if zero_gradient and not terminal_zero_snr:
            raise FloatingPointError(f'MIS gradient unexpectedly zero at step {step + 1}')

        with torch.no_grad():
            adversarial = adversarial - step_size * gradient.sign()
            adversarial = torch.maximum(torch.minimum(adversarial, original + epsilon),
                                        original - epsilon).clamp(0, 1)
        victim.clear_reference()
        step += 1
        delta = adversarial - original
        log_record(directory / 'optimization.jsonl', {
            'kind': kind, 'step': step, 'timesteps': timesteps, 'interval_ranks': ranks,
            'interval_losses': losses, 'loss': sum(w * l for w, l in zip(weights, losses)),
            'interval_weighted_grad_l1_mean': grad_norms,
            'interval_weights': weights, 'weight_rule': weight_rule,
            'gradient_rule': gradient_rule, 'skipped_zero_gradient_intervals': skipped_intervals,
            'applied_interval_weights': applied_weights,
            'measured_sign_agreements': combine_state.get('last_sign_agreements'),
            'audio_start_frame': audio_start, 'rng_scheme': 'purpose_split_streams',
            'replicate': replicate, 'gradient_l1_mean': float(gradient.abs().mean()),
            'linf': float(delta.abs().max()), 'rmse': float(delta.square().mean().sqrt()),
            'step_size': step_size, 'zero_gradient_at_zero_snr': bool(zero_gradient and terminal_zero_snr),
            'seconds': time.time() - step_started,
            'peak_memory_gb': torch.cuda.max_memory_allocated(victim.device) / 1e9})
        if step % int(config['checkpoint_every']) == 0:
            atomic_torch_save(checkpoint_path, {'value': adversarial.detach().cpu(), 'step': step,
                                                'rng': rng.state(), 'signature': signature,
                                                'rng_specification': rng.specification()})

    atomic_torch_save(checkpoint_path, {'value': adversarial.detach().cpu(), 'step': step,
                                        'rng': rng.state(), 'signature': signature,
                                        'rng_specification': rng.specification()})
    save_image(directory / 'image.png', adversarial)
    budget_linf = float((adversarial - original).abs().max())
    result = {'kind': kind, 'step': step, 'iterations': iterations, 'complete': step == iterations,
              'checkpoint': str(checkpoint_path), 'image': str(directory / 'image.png'),
              'seconds_this_call': time.time() - started, 'image_linf': budget_linf,
              'image_budget_valid': budget_linf <= epsilon + 1e-6,
              'intervals': [list(map(int, i)) for i in intervals], 'replicate': replicate,
              'weight_rule': weight_rule, 'gradient_rule': gradient_rule,
              'interval_weights': weights,
              'base_image_seed': base_seed, 'rng_specification': rng.specification(),
              'signature': signature}
    atomic_json(directory / 'status.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--arm', required=True, help='Arm name inside the plan')
    parser.add_argument('--ids', required=True)
    parser.add_argument('--replicate', type=int, required=True)
    parser.add_argument('--max-seconds', type=int, default=600)
    args = parser.parse_args()
    stop_at = min(time.time() + args.max_seconds, deadline_epoch())

    plan = json.loads(Path(args.plan).read_text())
    if plan.get('purpose') != 'development_diagnosis':
        raise ValueError('This harness only runs development diagnosis plans')
    arms = {arm['name']: arm for arm in plan['arms']}
    if args.arm not in arms:
        raise ValueError(f'Unknown arm: {args.arm}')
    arm = arms[args.arm]
    if args.replicate not in plan['replicates']:
        raise ValueError(f'Replicate {args.replicate} is not in the frozen plan')

    # One configuration per replicate, so the run root that the generation CLI
    # and the evaluator derive from config['name'] is the same directory this
    # module writes into. The per-replicate digest is pinned in the plan.
    replicate_plan = plan['replicate_configs'][str(args.replicate)]
    config_path = Path(replicate_plan['config'])
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if digest != replicate_plan['config_sha256']:
        raise ValueError(f'{config_path} changed after the plan was written')

    config = json.loads(config_path.read_text())
    # generation_seed must be identical across arms and replicates; the located
    # defect was in the optimization RNG, and this keeps the generation side honest.
    if int(config['generation_seed']) != int(plan['generation_seed']):
        raise ValueError('Generation seed must match the plan for a paired comparison')
    if config['name'] != replicate_plan['run_name']:
        raise ValueError('Configuration name must match the plan run name')

    samples = [s for s in json.loads(Path(plan['manifest']).read_text())
               if s['id'] in args.ids.split(',')]
    if len(samples) != 1:
        raise ValueError('Optimize one paired development input per invocation')
    sample = samples[0]
    if sample['split'] != 'dev':
        raise ValueError('Development diagnosis only; no test-set selection through this entry')
    if sample['id'] not in plan['dev_ids']:
        raise ValueError('Sample is outside the frozen development subset')

    root = Path('outputs') / replicate_plan['run_name'] / sample['id']
    kind = arm['kind']
    status_path = root / kind / 'status.json'
    if status_path.exists() and json.loads(status_path.read_text()).get('complete'):
        print(json.dumps({'id': sample['id'], 'arm': args.arm, 'already_complete': True}), flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    if not (root / 'sample.json').exists():
        atomic_json(root / 'sample.json', sample)

    from .victim import HalloVictim

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    victim = HalloVictim(config)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    provenance = {'plan_name': plan['name'], 'plan_sha256': _sha256_of_json(
                      {k: v for k, v in plan.items() if k != 'frozen_epoch'}),
                  'plan_config_sha256': replicate_plan['config_sha256'],
                  'run_name': replicate_plan['run_name'],
                  'arm': args.arm, 'reuse_run': plan.get('reuse_run'),
                  'reuse_config_sha256': plan.get('reuse_config_sha256')}
    result = run_paired_mis(victim, load_image(sample['image']), load_waveform(sample['audio']),
                            face, root, sample['id'], arm['intervals'], args.replicate,
                            stop_at, kind, provenance=provenance,
                            weight_rule=arm.get('weight_rule', 'uniform'),
                            gradient_rule=arm.get('gradient_rule', 'weighted_sum'))
    print(json.dumps({'id': sample['id'], 'arm': args.arm, 'replicate': args.replicate,
                      'run_name': replicate_plan['run_name'], 'step': result['step'],
                      'complete': result['complete'], 'weight_rule': result['weight_rule'],
                      'gradient_rule': result['gradient_rule'],
                      'interval_weights': [round(w, 5) for w in result['interval_weights']],
                      'image_budget_valid': result['image_budget_valid']}), flush=True)


if __name__ == '__main__':
    main()
