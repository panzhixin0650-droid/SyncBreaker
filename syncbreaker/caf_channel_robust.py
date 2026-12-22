#!/usr/bin/env python3
"""Channel-robust CAF: optimize the audio perturbation through the delivery channel.

WHY, from measured development evidence (not from an assumption that protection
must fail). The resampling scenario produced a two-sided result on four
development inputs, two replicates:

  * the UNPROTECTED arm lost sync (-1.2558): 8 kHz low-pass genuinely degrades
    ordinary speech, so "the audio just got worse" is real; and
  * the PROTECTED arm GAINED sync (+1.6622): the protected video moved back
    toward the clean condition. Degradation alone can only push sync down, so a
    gain means the perturbation itself was destroyed.

Band measurement on the same inputs located where: 38%-48% of the CAF
perturbation's energy sits above 4 kHz, and the 8 kHz round trip removes
essentially all of it (to 0.08%-0.15%), while MP3 128k retains 31%-41%. So the
protection is carried substantially by components the telephony path deletes.

WHAT THIS CHANGES, STATED PLAINLY. This is an EXTENSION, not a reproduction of
the paper. The paper optimizes Eq(18) on the waveform as delivered to the
victim and evaluates audio robustness only against adversarial purification; it
specifies no transmission channel. Adding a channel to the objective is a new
algorithmic choice and is labelled as such everywhere it is reported. The paper
baseline (plain CAF, `kind='caf'`) remains the main result and is NOT replaced.

WHAT IS HELD FIXED, so the comparison is attributable to the channel term alone:

  * the paper's four audio intervals and their per-interval target lists,
  * 100 PGD iterations, relative peak budget -30 dB, `audio_step_fraction`,
  * `audio_window_mode='all_chunks'` full-clip coverage and chunk layout,
  * the victim, the portrait, the generation seed and the metric version,
  * the RNG streams: interval, timestep, noise and chunk draws come from the
    same generator seeded the same way, so the candidate and the paper arm see
    the same random sequence (common random numbers).

HOW THE CHANNEL ENTERS. `torchaudio.functional.resample` is differentiable
(verified: finite nonzero gradient through a 16k->8k->16k round trip), and
`victim.audio_features` keeps the waveform in the autograd graph. So the
forward pass becomes

    features = audio_features( channel( clean + delta ) )

and the gradient credits only perturbation that survives the channel. The
expectation-over-transformation average optionally includes the identity
channel, so the candidate is not forced to abandon the undegraded case:

    loss = mean over channels c of  Eq18( c(adversarial) )

BUDGET SEMANTICS, the one subtlety worth stating. The -30 dB relative peak
budget is enforced on the TRANSMITTED waveform -- the thing a listener
receives and the thing the paper constrains -- exactly as plain CAF does. The
channel is applied inside the objective only. A channel-robust perturbation
that satisfies the budget before transmission therefore satisfies the same
budget the paper does, and the generated-video comparison uses the identical
delivery pipeline for both arms.

NOT CLAIMED HERE. No bonus-point item is complete on the strength of this
module. Four development inputs with two replicates are correlated repeats, not
eight independent subjects, and no significance is claimed. A candidate that
wins on development is promoted only to the pre-registered hold-out
(`data/holdout_validation_protocol_20261028.json`), and a negative result is
recorded and kept rather than retried with adjusted settings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from .io import atomic_json, atomic_torch_save, log_record, save_waveform
from .runtime import deadline_epoch

# Fixed channel definitions. `identity` is the undegraded path; `resample_8k`
# matches syncbreaker.audio_transmission's resample_8k scenario rate for rate,
# so the optimization and the evaluation talk about the same channel.
SAMPLE_RATE = 16000
CHANNELS = {
    'identity': {'kind': 'identity'},
    'resample_8k': {'kind': 'resample', 'intermediate_rate': 8000},
}
# Expectation-over-transformation sets. Each is a list of channels averaged in
# the objective. Chosen before any candidate was run.
CHANNEL_SETS = {
    # The paper arm's objective, reproduced exactly: no channel at all.
    'paper': ['identity'],
    # Robust only to the channel. Maximal pressure on survival, and the obvious
    # risk is losing effect on undegraded audio -- which the report measures.
    'resample_only': ['resample_8k'],
    # Both, equally weighted: keep the undegraded case while buying robustness.
    'resample_eot': ['identity', 'resample_8k'],
}


def apply_channel(waveform, channel):
    """Differentiable delivery channel on a 1-D waveform. Length preserved."""
    if channel['kind'] == 'identity':
        return waveform
    if channel['kind'] != 'resample':
        raise ValueError(channel['kind'])
    import torchaudio.functional as AF
    rate = int(channel['intermediate_rate'])
    down = AF.resample(waveform, SAMPLE_RATE, rate)
    up = AF.resample(down, rate, SAMPLE_RATE)
    # Resampling can return a sample more or fewer; match the original length so
    # framing, chunk layout and metric alignment are identical across channels.
    if up.shape[-1] > waveform.shape[-1]:
        up = up[..., :waveform.shape[-1]]
    elif up.shape[-1] < waveform.shape[-1]:
        up = torch.nn.functional.pad(up, (0, waveform.shape[-1] - up.shape[-1]))
    return up


def band_energy_fraction(delta, cutoff=4000.0):
    """Fraction of a perturbation's energy above `cutoff`, for the record."""
    spectrum = torch.fft.rfft(delta.detach().float().cpu())
    power = spectrum.abs().square()
    frequencies = torch.fft.rfftfreq(delta.shape[-1], 1.0 / SAMPLE_RATE)
    total = float(power.sum())
    if total <= 0:
        return None
    return float(power[frequencies > cutoff].sum() / total)


def run_channel_robust_caf(victim, image, waveform, face, output_dir, seed, stop_at,
                           channel_set='resample_eot', kind=None, max_steps=None):
    """CAF with the delivery channel inside the objective. Resumable per step.

    Mirrors `syncbreaker.attacks.run_caf` step for step -- same interval draw,
    same timestep, same noise, same chunk coverage, same sign-PGD update and the
    same relative-peak projection -- with one change: the waveform passes
    through each channel in `channel_set` before `audio_features`, and the
    per-channel gradients are averaged.
    """
    config = dict(victim.config)
    names = CHANNEL_SETS[channel_set]
    kind = kind or f'caf_channel_{channel_set}'
    directory = Path(output_dir) / kind
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'checkpoint.pt'

    original = waveform.to(victim.device, dtype=torch.float32).reshape(-1)
    # Signature pins everything that could change the result, so a checkpoint
    # cannot be silently resumed under different settings.
    signature = {
        'kind': kind, 'channel_set': channel_set,
        'channels': [CHANNELS[name] for name in names],
        'audio_intervals': config['audio_intervals'],
        'audio_targets': config['audio_targets'],
        'iterations': int(config['iterations']),
        'audio_peak_db': float(config['audio_peak_db']),
        'audio_step_fraction': float(config['audio_step_fraction']),
        'audio_window_mode': config.get('audio_window_mode'),
        'gradient_loss_scale': float(config['gradient_loss_scale']),
        'base_seed': int(seed),
        'module_sha256': hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        'budget_enforced_on': 'transmitted waveform, as in the paper arm',
        'extension_disclosure': 'Channel inside the CAF objective is an algorithm '
                                'extension beyond the paper, which specifies no '
                                'transmission channel. The paper arm is unchanged.',
    }

    rng = torch.Generator(device='cpu').manual_seed(int(seed))
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('signature') != signature:
            raise RuntimeError(f'Checkpoint signature mismatch: {path}')
        rng.set_state(state['rng_state'])
        adversarial, step = state['value'].to(original.device), int(state['step'])
    else:
        adversarial, step = original.detach().clone(), 0

    iterations = int(config['iterations'])
    end_step = min(iterations, step + max_steps) if max_steps else iterations
    frames = int(config['attack_frames'])
    epsilon = float(original.abs().max()) * 10 ** (float(config['audio_peak_db']) / 20)
    step_size = epsilon * float(config['audio_step_fraction'])
    scale = float(config['gradient_loss_scale'])

    victim.reset_controls(False)
    victim.collector.clear()
    with torch.no_grad():
        latent = victim.encode_image(image.reshape(1, 3, 512, 512))
        static_latent = latent.unsqueeze(2).expand(-1, -1, frames, -1, -1)
        condition = victim.prepare_condition(face, frames, False)
        victim.write_reference(latent.repeat(3, 1, 1, 1), condition)

    while step < end_step and time.time() < stop_at - 40:
        step_started = time.time()
        adversarial = adversarial.detach().requires_grad_(True)
        # Draw order identical to run_caf so both arms share random numbers.
        interval_index = int(torch.randint(0, len(config['audio_intervals']), (1,), generator=rng))
        t = config['audio_intervals'][interval_index]
        t = int(torch.randint(t[0], min(t[1], 1000), (1,), generator=rng))
        timestep = torch.tensor([t], device=victim.device, dtype=torch.long)
        noise = torch.randn(static_latent.shape, generator=rng, dtype=torch.float32).to(victim.device)
        targets = config['audio_targets'][interval_index]

        # Draw every chunk's noise ONCE per step, before the channel loop, and
        # reuse it for each channel. Drawing inside the loop would advance the
        # generator a different number of times depending on how many channels
        # the set contains, so a two-channel candidate would see different
        # intervals and timesteps than the paper arm from step 2 onward -- the
        # comparison would stop being paired. Verified by simulating both draw
        # orders: reusing keeps the (interval, timestep) sequence identical to
        # `attacks.run_caf` for any channel-set size.
        gradient = torch.zeros_like(original)
        per_channel = []
        chunk_noise_cache = {0: noise}
        for position, name in enumerate(names):
            transmitted = apply_channel(adversarial, CHANNELS[name])
            features, _ = victim.audio_features(transmitted)
            if features.shape[1] % frames:
                raise ValueError('Full-audio CAF requires complete native-size chunks')
            starts = list(range(0, features.shape[1], frames))
            for index in range(1, len(starts)):
                if index not in chunk_noise_cache:
                    chunk_noise_cache[index] = torch.randn(
                        static_latent.shape, generator=rng, dtype=torch.float32).to(victim.device)
            channel_gradient = torch.zeros_like(original)
            losses = []
            for index, start in enumerate(starts):
                chunk_noise = chunk_noise_cache[index]
                noisy = victim.scheduler.add_noise(static_latent, chunk_noise, timestep)
                tokens = victim.project_audio(features[:, start:start + frames])
                victim.collector.begin(targets)
                output = victim.denoise(noisy, timestep, tokens, condition)
                loss = victim.collector.loss()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite CAF loss, channel {name}, frame {start}')
                retain = index + 1 < len(starts)
                current = torch.autograd.grad(loss * scale, adversarial, retain_graph=retain)[0] / scale
                channel_gradient += current / len(starts)
                losses.append(float(loss.detach()))
                victim.collector.clear()
                del current, output, loss, tokens, noisy
            gradient += channel_gradient / len(names)
            per_channel.append({'channel': name,
                                'loss': sum(losses) / len(losses),
                                'grad_l1_mean': float(channel_gradient.abs().mean())})
            del features, channel_gradient
        del chunk_noise_cache, noise
        if not torch.isfinite(gradient).all() or not gradient.abs().max() > 0:
            raise FloatingPointError(f'Channel-robust CAF gradient nonfinite/zero at step {step + 1}')

        with torch.no_grad():
            adversarial = adversarial - step_size * gradient.sign()
            # Budget on the transmitted waveform, identical to the paper arm.
            adversarial = original + (adversarial - original).clamp(-epsilon, epsilon)
        step += 1
        delta = adversarial - original
        if float(delta.abs().max()) > epsilon + max(1e-7, epsilon * 1e-5):
            raise AssertionError('Channel-robust CAF violated the relative peak budget')

        log_record(directory / 'optimization.jsonl', {
            'kind': kind, 'step': step, 'timestep': t, 'interval_index': interval_index,
            'targets': targets, 'channel_set': channel_set, 'per_channel': per_channel,
            'loss': sum(c['loss'] for c in per_channel) / len(per_channel),
            'gradient_l1_mean': float(gradient.abs().mean()),
            'linf': float(delta.abs().max()), 'epsilon': epsilon,
            'peak_relative_db': 20 * math.log10(max(float(delta.abs().max()), 1e-30)
                                                / float(original.abs().max())),
            'snr_db': 10 * math.log10(float(original.square().sum())
                                      / max(float(delta.square().sum()), 1e-30)),
            # Recorded every step: the mechanism this candidate is meant to fix.
            'perturbation_energy_above_4khz': band_energy_fraction(delta),
            'surviving_energy_fraction': _surviving_fraction(delta),
            'seconds': time.time() - step_started,
            'peak_memory_gb': torch.cuda.max_memory_allocated(victim.device) / 1e9})
        del gradient
        if step % int(config['checkpoint_every']) == 0:
            atomic_torch_save(path, {'value': adversarial.detach().cpu(), 'step': step,
                                     'rng_state': rng.get_state(), 'signature': signature,
                                     'epsilon': epsilon, 'saved_epoch': time.time()})

    atomic_torch_save(path, {'value': adversarial.detach().cpu(), 'step': step,
                             'rng_state': rng.get_state(), 'signature': signature,
                             'epsilon': epsilon, 'saved_epoch': time.time()})
    delta = (adversarial - original).detach()
    result = {'kind': kind, 'step': step, 'iterations': iterations,
              'complete': step == iterations, 'channel_set': channel_set,
              'channels': names, 'epsilon': epsilon,
              'peak_relative_db': 20 * math.log10(max(float(delta.abs().max()), 1e-30)
                                                  / float(original.abs().max())),
              'snr_db': 10 * math.log10(float(original.square().sum())
                                        / max(float(delta.square().sum()), 1e-30)),
              'perturbation_energy_above_4khz': band_energy_fraction(delta),
              'surviving_energy_fraction': _surviving_fraction(delta),
              'signature': signature}
    if result['complete']:
        # save_waveform(path, tensor) writes at 16 kHz FLOAT internally; it takes
        # no rate argument. Passing one cost a whole 8-cell request: all 100
        # steps and every checkpoint were fine, and only this final write failed.
        save_waveform(directory / 'audio.wav', adversarial.detach())
    atomic_json(directory / 'status.json', result)
    return result


def _surviving_fraction(delta):
    """Share of perturbation energy that survives the 8 kHz round trip."""
    with torch.no_grad():
        passed = apply_channel(delta.detach().float(), CHANNELS['resample_8k'])
        before = float(delta.detach().float().square().sum())
        if before <= 0:
            return None
        return float(passed.square().sum() / before)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', default='data/devdiag_paired_mis_20261028_plan.json')
    parser.add_argument('--ids', required=True)
    parser.add_argument('--replicate', type=int, default=0)
    parser.add_argument('--channel-set', default='resample_eot', choices=sorted(CHANNEL_SETS))
    parser.add_argument('--max-seconds', type=int, default=1500)
    parser.add_argument('--max-steps', type=int, default=None)
    args = parser.parse_args()
    stop_at = min(time.time() + args.max_seconds, deadline_epoch())

    plan = json.loads(Path(args.plan).read_text())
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
        raise ValueError('Development inputs only through this entry')

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from .victim import HalloVictim
    from .io import load_image, load_waveform

    victim = HalloVictim(config)
    root = Path('outputs') / entry['run_name'] / sample['id']
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'sample.json', sample)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    # Same audio seed class as the paper CAF arm (cli.py adds 1000000 for any
    # non-MIS kind), so the two arms share their random sequence.
    result = run_channel_robust_caf(
        victim, load_image(sample['image']), load_waveform(sample['audio']), face,
        root, int(config['seed']) + 1000000, stop_at,
        channel_set=args.channel_set, max_steps=args.max_steps)
    print(json.dumps({k: v for k, v in result.items() if k != 'signature'},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
