#!/usr/bin/env python3
"""CAF restricted to the band the delivery channel actually passes.

THE MEASUREMENT THAT MOTIVATES THIS. Comparing each input's clean source audio
with its own real ffmpeg 16k->8k->16k transcode, band by band, the round trip
retains:

    0-3400 Hz     >= 0.996        3700-3800 Hz   0.373
    3400-3600 Hz     0.861        3800-3900 Hz   0.184
    3600-3700 Hz     0.619        >4000 Hz       <= 0.029

So the real passband edge is about 3400 Hz, NOT the nominal 4000 Hz Nyquist --
the anti-alias filter is already down to 0.861 by 3400 Hz. Every earlier band
analysis in this paper used a 4 kHz cutoff and therefore counted 3400-4000 Hz
energy as surviving when the channel mostly discards it.

Measured on twelve completed paper-CAF trajectories, the paper arm spends

    below 3400 Hz   0.4805        3400-4000 Hz   0.0655        above 4000 Hz   0.4540

of its perturbation energy, i.e. 52.0% at or above the real edge -- and the
directly measured surviving fraction of the perturbation is 0.5106. The two
figures agree, which is what makes the band account credible here rather than
assumed.

WHAT THIS CANDIDATE CHANGES, AND WHAT IT DELIBERATELY DOES NOT. Both previously
rejected candidates changed the OBJECTIVE:

  * `resample_only` optimized the loss on the resampled signal. It achieved the
    best surviving fraction of all arms (0.783) and the lowest high-band share
    (0.106) and was still REJECTED, because its as-delivered cost (+2.9724)
    exceeded its gain (+2.5914).
  * `resample_eot` averaged the loss over identity and resample. It passed
    development and FAILED the frozen hold-out (HDTF -0.3600), at 1.96x the
    paper arm's forward/backward compute.

Both bought robustness by giving up undegraded-case strength, because the thing
being optimized was no longer the paper's objective. This candidate takes the
other lever: the objective stays EXACTLY the paper's Eq(18) loss on the
UNDEGRADED signal, and only the FEASIBLE SET shrinks. After each sign step and
peak clamp, the perturbation is projected onto <= 3400 Hz by zeroing its rFFT
bins above the cutoff, and the peak budget is then re-enforced.

Consequences of that choice, which are the point:
  * as-delivered strength is still what is being optimized, so the failure mode
    that killed `resample_only` is not built in;
  * no channel is evaluated inside the objective, so compute stays at 1x rather
    than EOT's 1.96x -- measured per step and reported, not asserted.

PRESERVED FROM THE PAPER: the Eq(18) objective and its per-interval targets, 100
iterations, audio relative peak -30 dB enforced on the transmitted waveform,
all_chunks windowing, the paper's four intervals, gradient.sign() updates and the
same step size. The random draw order matches `attacks.run_caf` step for step,
so the comparison against the paper arm is genuinely paired.

THE CUTOFF IS NOT TUNED ON ANY PROTECTION OUTCOME. 3400 Hz is the measured >=99%
retention edge of the channel's response on clean audio, fixed in
data/caf_lowband_prereg_20261028.json before this module was written.

This is an ALGORITHM EXTENSION, not paper reproduction. The paper arm is
untouched and the two are never merged into one table. Surviving energy is a
PROXY: more surviving energy need not mean more surviving protection, and the
Sync measurement decides.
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

SAMPLE_RATE = 16000
# The measured >=99% retention edge of the real ffmpeg 16k->8k->16k round trip.
CUTOFF_HZ = 3400.0


def band_limit(delta, cutoff=CUTOFF_HZ, sample_rate=SAMPLE_RATE):
    """Project a perturbation onto [0, cutoff] by zeroing higher rFFT bins.

    Real-input FFT, so the inverse is real by construction and no phase
    bookkeeping is needed. `n=` is passed to irfft so the length is preserved
    exactly -- framing, chunk layout and metric alignment must be identical to
    the paper arm, and an off-by-one sample would silently change the chunking.
    """
    length = delta.shape[-1]
    spectrum = torch.fft.rfft(delta.float())
    frequencies = torch.fft.rfftfreq(length, 1.0 / sample_rate, device=delta.device)
    spectrum = torch.where(frequencies > cutoff, torch.zeros_like(spectrum), spectrum)
    return torch.fft.irfft(spectrum, n=length).to(delta.dtype)


def band_energy_fraction(delta, cutoff=4000.0):
    """Fraction of a perturbation's energy above `cutoff`, for the record."""
    spectrum = torch.fft.rfft(delta.detach().float().cpu())
    power = spectrum.abs().square()
    frequencies = torch.fft.rfftfreq(delta.shape[-1], 1.0 / SAMPLE_RATE)
    total = float(power.sum())
    if total <= 0:
        return None
    return float(power[frequencies > cutoff].sum() / total)


def surviving_fraction(delta):
    """Share of perturbation energy that survives the 8 kHz round trip.

    Uses the same differentiable resampling surrogate as the earlier candidate
    so the diagnostic is comparable across arms. The REAL ffmpeg channel is what
    the measurement half uses; this is the optimizer-side proxy only.
    """
    import torchaudio.functional as AF
    with torch.no_grad():
        x = delta.detach().float()
        before = float(x.square().sum())
        if before <= 0:
            return None
        down = AF.resample(x, SAMPLE_RATE, 8000)
        up = AF.resample(down, 8000, SAMPLE_RATE)
        if up.shape[-1] > x.shape[-1]:
            up = up[..., :x.shape[-1]]
        elif up.shape[-1] < x.shape[-1]:
            up = torch.nn.functional.pad(up, (0, x.shape[-1] - up.shape[-1]))
        return float(up.square().sum() / before)


def run_lowband_caf(victim, image, waveform, face, output_dir, seed, stop_at,
                    cutoff=CUTOFF_HZ, kind=None, max_steps=None):
    """Paper CAF with the perturbation confined to <= cutoff. Resumable per step."""
    kind = kind or 'caf_lowband'
    config = victim.config
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'checkpoint.pt'
    original = waveform.detach().to(victim.device)

    signature = {
        'kind': kind,
        'cutoff_hz': float(cutoff),
        'iterations': int(config['iterations']),
        'audio_intervals': config['audio_intervals'],
        'audio_targets': config['audio_targets'],
        'attack_frames': int(config['attack_frames']),
        'audio_peak_db': float(config['audio_peak_db']),
        'audio_step_fraction': float(config['audio_step_fraction']),
        'audio_window_mode': config.get('audio_window_mode'),
        'gradient_loss_scale': float(config['gradient_loss_scale']),
        'base_seed': int(seed),
        'module_sha256': hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        'budget_enforced_on': 'transmitted waveform, as in the paper arm',
        'projection_order': 'sign step -> band projection -> peak clamp -> assert',
        'extension_disclosure': 'Band-limiting the perturbation is an algorithm extension '
                                'beyond the paper, which specifies no transmission channel and '
                                'no spectral constraint. The paper objective is unchanged and '
                                'the paper arm is untouched.',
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
        bounds = config['audio_intervals'][interval_index]
        t = int(torch.randint(bounds[0], min(bounds[1], 1000), (1,), generator=rng))
        timestep = torch.tensor([t], device=victim.device, dtype=torch.long)
        noise = torch.randn(static_latent.shape, generator=rng,
                            dtype=torch.float32).to(victim.device)
        targets = config['audio_targets'][interval_index]

        # No channel in the objective: the features come from the adversarial
        # waveform itself, exactly as in the paper arm. One forward/backward per
        # chunk per step, so compute stays at 1x.
        features, _ = victim.audio_features(adversarial)
        if features.shape[1] % frames:
            raise ValueError('Full-audio CAF requires complete native-size chunks')
        starts = list(range(0, features.shape[1], frames))
        chunk_noise = {0: noise}
        for index in range(1, len(starts)):
            chunk_noise[index] = torch.randn(static_latent.shape, generator=rng,
                                             dtype=torch.float32).to(victim.device)

        gradient = torch.zeros_like(original)
        losses = []
        for index, start in enumerate(starts):
            noisy = victim.scheduler.add_noise(static_latent, chunk_noise[index], timestep)
            tokens = victim.project_audio(features[:, start:start + frames])
            victim.collector.begin(targets)
            output = victim.denoise(noisy, timestep, tokens, condition)
            loss = victim.collector.loss()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite low-band CAF loss at frame {start}')
            retain = index + 1 < len(starts)
            current = torch.autograd.grad(loss * scale, adversarial, retain_graph=retain)[0] / scale
            gradient += current / len(starts)
            losses.append(float(loss.detach()))
            victim.collector.clear()
            del current, output, loss, tokens, noisy
        del features, chunk_noise, noise
        if not torch.isfinite(gradient).all() or not gradient.abs().max() > 0:
            raise FloatingPointError(f'Low-band CAF gradient nonfinite/zero at step {step + 1}')

        with torch.no_grad():
            adversarial = adversarial - step_size * gradient.sign()
            # THE ONLY DEPARTURE FROM THE PAPER ARM, in this fixed order:
            # project onto the channel's passband, then re-enforce the peak
            # budget. Projection can raise the peak, so clamping must come
            # second or the -30 dB budget could be violated.
            delta = band_limit(adversarial - original, cutoff)
            adversarial = original + delta.clamp(-epsilon, epsilon)
        step += 1
        delta = adversarial - original
        if float(delta.abs().max()) > epsilon + max(1e-7, epsilon * 1e-5):
            raise AssertionError('Low-band CAF violated the relative peak budget')

        log_record(directory / 'optimization.jsonl', {
            'kind': kind, 'step': step, 'timestep': t, 'interval_index': interval_index,
            'targets': targets, 'cutoff_hz': float(cutoff),
            'loss': sum(losses) / len(losses),
            'gradient_l1_mean': float(gradient.abs().mean()),
            'linf': float(delta.abs().max()), 'epsilon': epsilon,
            'peak_relative_db': 20 * math.log10(max(float(delta.abs().max()), 1e-30)
                                                / float(original.abs().max())),
            'snr_db': 10 * math.log10(float(original.square().sum())
                                      / max(float(delta.square().sum()), 1e-30)),
            # The mechanism this candidate targets, recorded every step.
            'perturbation_energy_above_4khz': band_energy_fraction(delta),
            'perturbation_energy_above_cutoff': band_energy_fraction(delta, cutoff),
            'surviving_energy_fraction': surviving_fraction(delta),
            'forward_backward_per_step': len(starts),
            'seconds': time.time() - step_started,
            'peak_memory_gb': torch.cuda.max_memory_allocated(victim.device) / 1e9})
        del gradient
        if step % int(config['checkpoint_every']) == 0:
            atomic_torch_save(path, {'value': adversarial.detach().cpu(), 'step': step,
                                     'rng_state': rng.get_state(), 'signature': signature})

    atomic_torch_save(path, {'value': adversarial.detach().cpu(), 'step': step,
                             'rng_state': rng.get_state(), 'signature': signature})
    complete = step >= iterations
    if complete:
        save_waveform(directory / 'audio.wav', adversarial.detach())
    final = adversarial.detach() - original
    record = {
        'kind': kind, 'step': step, 'iterations': iterations, 'complete': complete,
        'cutoff_hz': float(cutoff),
        'checkpoint': str(path),
        'audio': str(directory / 'audio.wav') if complete else None,
        'peak_relative_db': 20 * math.log10(max(float(final.abs().max()), 1e-30)
                                            / float(original.abs().max())),
        'energy_above_4khz': band_energy_fraction(final),
        'energy_above_cutoff': band_energy_fraction(final, cutoff),
        'surviving_energy_fraction': surviving_fraction(final),
        'signature': signature,
        'not_a_conclusion': 'A completed optimization is not an effect. Surviving energy is a '
                            'proxy; the canonical Sync measurement decides whether protection '
                            'survived delivery.',
    }
    atomic_json(directory / 'status.json', record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--cutoff', type=float, default=CUTOFF_HZ)
    parser.add_argument('--max-seconds', type=int, default=900)
    parser.add_argument('--max-steps', type=int)
    args = parser.parse_args()
    stop_at = min(time.time() + args.max_seconds, deadline_epoch())

    rows = json.loads(Path(args.manifest).read_text())
    if isinstance(rows, dict):
        rows = rows['samples']
    wanted = args.ids.split(',')
    samples = [s for s in rows if s['id'] in wanted]
    if len(samples) != 1:
        raise ValueError('One input per invocation')
    sample = samples[0]

    config = json.loads(Path(args.config).read_text())
    from .victim import HalloVictim
    from .io import load_image, load_waveform

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    victim = HalloVictim(config)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    root = Path('outputs') / config['name'] / sample['id']
    seed = config['seed'] + sum((i + 1) * ord(c) for i, c in enumerate(sample['id'])) + 1000000

    record = run_lowband_caf(victim, load_image(sample['image']),
                             load_waveform(sample['audio']), face,
                             root / 'caf_lowband', seed, stop_at,
                             cutoff=args.cutoff, max_steps=args.max_steps)
    print(json.dumps({k: v for k, v in record.items() if k != 'signature'},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
