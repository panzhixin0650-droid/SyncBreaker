#!/usr/bin/env python3
"""MIS with the image budget SHAPED by gradient magnitude instead of saturated.

THE SHORTFALL THIS TARGETS. Input fidelity is the one metric family where this
reproduction sits clearly BELOW the paper, in the paper's own direction (I-PSNR
and I-SSIM are "higher is better" -- they measure how little the protected
portrait is altered):

                     ours (Oct 18 midpoint)      paper
    HDTF  I-PSNR            28.1283              29.59
    HDTF  I-SSIM             0.5401               0.66
    CelebA I-PSNR           28.0755              29.56
    CelebA I-SSIM            0.6000               0.69

THIS ROUND TARGETS INPUT FIDELITY ONLY. I-PSNR/I-SSIM are the family where this
reproduction sits clearly below the paper, and they are the only targets here.
That is NOT a claim that every other family is at or past the paper: CelebA
joint FID measured 188.982 against the paper's 210.43, which in the paper's
direction (higher = more output damage) is BELOW the paper, so the blanket
statement would be false. Sync, V-PSNR, V-SSIM, FID and M-LMD are simply not
targets of this module. In particular V-PSNR/V-SSIM being LOW is protection
working, and this module must not raise them.

WHY THE PERTURBATION LOOKS THE WAY IT DOES. Measured on the completed paper-MIS
trajectories (CPU-only, from the saved images):

    linf / epsilon              = 1.000      (the cap is reached)
    RMSE / epsilon              = 0.631      (most pixels sit far from zero)
    |delta| > 0.95 * epsilon    = ~10% of pixels

PSNR is a function of RMSE, not of linf, so the fidelity cost is driven by how
BROADLY the budget is spread. `gradient.sign()` is what spreads it: it assigns
EVERY pixel the same step magnitude regardless of whether that pixel's gradient
was large or near zero. A pixel the objective barely cares about is perturbed
exactly as hard as the one it cares about most. That is the slack this candidate
spends: it is a property of the sign-PGD update, not of the paper's objective.

WHAT CHANGES, AND WHAT DELIBERATELY DOES NOT. The Eq(13)/Eq(14) objective, the
four paper intervals and their weights, the 100 iterations, the L_inf <= 16/255
budget, the pixel range clamp, the audio window draw, the per-interval timestep
and noise draws and the draw ORDER are all the paper's and all unchanged. The
single departure is the step direction:

    paper arm   :  x <- x - step * sign(g)
    this arm    :  x <- x - step * sign(g) * shape(|g|)

with `shape` a per-pixel factor in [floor, 1] that is 1 where |g| is at or above
a high quantile of the current gradient and decays toward `floor` where |g| is
small. The update therefore keeps full strength exactly where the objective's
gradient is strongest, and spends less amplitude where it is weak.

Consequences, stated in advance (this is a prediction, not a result):
  * RMSE should fall while linf stays at the cap, so I-PSNR/I-SSIM should rise;
  * protection may weaken, because low-gradient pixels still contribute
    something. The Sync measurement decides, and if fidelity rises while
    protection falls, the trade is reported as a trade -- not as a win.

Compute is unchanged: the shaping is elementwise on a gradient that was already
computed, so this arm makes the SAME number of model forward/backward calls per
step as the paper arm (four interval gradients). Total FLOPs are not identical
-- a quantile and a multiply are added -- and no such claim is made.

THE SHAPING PARAMETERS ARE NOT TUNED ON A PROTECTION OUTCOME. `quantile=0.70`
and `floor=0.25` are fixed here before the first run, chosen from the measured
budget-occupancy numbers above (~10% of pixels near the cap, RMSE/eps 0.631),
not from any Sync or I-PSNR result. They are recorded in the checkpoint
signature, so a later edit cannot silently resume an old trajectory.

WHY floor=0.25 COULD NOT BE WHAT STOPS SATURATION (measured after the first
run, request 206892628529443ba6e769126c388f96; the bound itself is arithmetic,
not an outcome): with image_step 1.5/255 and 100 iterations, a pixel held at
multiplier f travels at most f * 9.38 * epsilon, reached only if its sign never
flips. The weakest pixel therefore loses the ABILITY to reach the cap only
below

    floor_threshold = epsilon / (image_step * iterations) = 0.1067

and floor 0.25 sits 2.34x above it. This is an ATTAINABLE-UPPER-BOUND argument
under a fixed sign and the minimum factor: it says a floor pixel still CAN
saturate, not that weak pixels in fact all did, and it does not establish the
floor as the only or the decisive constraint. What was actually measured is
that RMSE/epsilon fell 0.627 -> 0.581 (-7%) with L_inf exactly at the cap and
the at-cap pixel fraction 0.0996 -> 0.0686. Separately, measured mean shaping
factor 0.6867 implies 0.5823 for the unfloored part, against 0.5814 from an
exponential model of |g| (residual 0.0009), so the magnitude distribution is
well described. A setting with a floor below that threshold is a reasoned
candidate on this axis; `--kind` keeps it in its own directory so both settings
are kept and compared rather than one overwriting the other. Note that a second
setting also moves `quantile`, so any difference it produces must NOT be
attributed to the floor alone.

This is an ALGORITHM EXTENSION beyond the paper, which specifies sign-PGD. The
paper arm is untouched and the two are never merged into one table.

WHY A FOURTH SETTING CONDITIONS THE IMAGE STREAM ON THE CAF AUDIO
(`--condition-audio caf`). Three settings tried to make the MIS image stream
stronger or gentler (shaped1/shaped2 changed the step shape, shaped3 changed the
interval set) and none of them fixed the CelebA protection shortfall. The
canonical measurement says why, and it redirects the search. Per-protocol means
over the 8 development inputs (Sync, lower = stronger protection):

                 clean     MIS     CAF   joint
    CelebA      5.9280  1.8668  0.8241  0.9944
    HDTF        6.0164  0.9523  1.3799  0.8103

On CelebA, CAF ALONE (0.8241) protects BETTER than the joint condition (0.9944),
so adding the MIS image to the CAF audio gives up part of the CAF protection.
On HDTF the dominant stream is the opposite one -- MIS 0.9523 against CAF 1.3799 --
and the joint mean (0.8103) still beats both single streams.

Nuance that must not be dropped: the joint condition is worse than the best single
stream on 3 of 4 inputs on BOTH protocols, so this is not "CelebA conflicts, HDTF
cooperates". What differs is the MAGNITUDE -- mean joint-minus-best-single +0.1704
(max +0.4140) on CelebA against +0.0588 (max +0.1495) on HDTF, about 3x larger --
and which stream dominates. Only on CelebA does the effect leave the joint mean
behind a single stream.

The paper optimizes the two streams INDEPENDENTLY and combines them only at
inference, so nothing in the MIS objective knows the CAF perturbation exists.
That is exactly the assumption this setting relaxes: optimize the image against
the CAF-protected audio it will actually be paired with. It changes WHICH
conditioning signal the image stream sees -- not the objective, the intervals,
the weights, the budget or the step rule.

Stated in advance: this should help where the two streams currently conflict
(CelebA) and may change little where they already cooperate (HDTF). The
measurement decides, and the HDTF result must not be given up to chase CelebA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .attacks import _audio_slice, _initial_state, _sample_interval, _save_state
from .io import atomic_json, log_record, save_image
from .runtime import deadline_epoch

#: Pixels at or above this quantile of |g| keep the full paper step.
SHAPE_QUANTILE = 0.70
#: Smallest multiplier any pixel receives, so no pixel is frozen out entirely.
SHAPE_FLOOR = 0.25


def shape_factor(gradient, quantile=SHAPE_QUANTILE, floor=SHAPE_FLOOR, gain=1.0,
                 region=None, floor_outside=None):
    """Per-pixel step multiplier in [floor, 1], driven by |gradient|.

    Normalized by a high quantile rather than the max: a single outlier pixel
    would otherwise push every other multiplier toward the floor and silently
    turn this into a much smaller step size, which would confound a fidelity
    gain with simply perturbing less.

    Quantile is computed on the CPU over a flattened float32 copy because
    torch.quantile has an input-size limit on some builds and this tensor is
    3*512*512.

    `region` plus `floor_outside` make the floor depend on WHERE the pixel is
    instead of only on |g|. See run_shaped_mis for why that is a separate
    mechanism from `gain` rather than a larger version of it.
    """
    magnitude = gradient.detach().abs()
    flat = magnitude.flatten().float().cpu()
    reference = torch.quantile(flat, quantile).item()
    if not reference > 0:
        # Degenerate gradient (e.g. the zero-terminal-SNR case): fall back to
        # the paper's uniform step rather than inventing a shape.
        return torch.ones_like(magnitude), {'reference': reference, 'degenerate': True}
    unsaturated = (magnitude / reference).clamp(max=1.0)
    # The floor is a scalar for every arm up to shaped6. A region-conditional
    # floor keeps the SAME rule but lets the weakest pixels outside the face
    # region start higher, which is ONE way to reallocate budget SPATIALLY.
    # Note what is and is not cancelled here, because an earlier version of this
    # comment overstated it:
    #   * a common POSITIVE SCALAR on g is cancelled exactly -- sign() is
    #     scale-free and the quantile normalizes |g| by its own quantile
    #     (verified: identical tensors);
    #   * a NON-UNIFORM spatial mask on g is NOT cancelled. It changes the
    #     multiplier substantially, and because it also shifts the global
    #     quantile reference it perturbs the inside region as a side effect.
    #     That coupling is why the floor was chosen here, not because a mask
    #     could not work at all.
    # The floor enters after the quantile normalization and leaves the reference
    # untouched, so the inside region's rule is unchanged by construction.
    inside_fraction = None
    if (region is None) != (floor_outside is None):
        raise ValueError('region and floor_outside must be given together')
    if floor_outside is None:
        floor_map = float(floor)
    else:
        inside = (region.to(magnitude.device, magnitude.dtype) > 0.5).to(magnitude.dtype)
        if inside.shape != magnitude.shape:
            raise ValueError(f'Region mask {tuple(inside.shape)} does not match the '
                             f'perturbation {tuple(magnitude.shape)}')
        floor_map = inside * float(floor) + (1.0 - inside) * float(floor_outside)
        inside_fraction = float(inside.mean())
    factor = floor_map + (1.0 - floor_map) * unsaturated
    # `gain` raises the whole multiplier toward the full step and re-clamps at 1,
    # which is the ONE knob here that changes effective AMPLITUDE without
    # touching the shape parameters. Note which edits would NOT work:
    #   * scaling the gradient is cancelled -- sign() is scale-free and the
    #     quantile normalizes |g| by its own quantile, so a common factor on g
    #     divides straight out;
    #   * raising `floor` does change amplitude but by redefining the SHAPE,
    #     which must stay fixed when amplitude is the variable under test.
    # A gain preserves the relative ORDER of pixels (it is monotone in the same
    # |g|) and cannot breach the budget: the caller still projects onto
    # [original - epsilon, original + epsilon] and clamps to [0, 1] every step,
    # so L_inf stays at or below epsilon for any gain. It can only move RMSE up
    # toward the saturated sign-step value.
    if gain != 1.0:
        factor = (factor * float(gain)).clamp(max=1.0)
    record = {'reference': reference, 'degenerate': False, 'gain': float(gain),
              'mean_factor': float(factor.mean()),
              'fraction_at_full_step': float((factor >= 0.999).float().mean())}
    if inside_fraction is not None:
        inside_mask = (region.to(magnitude.device, magnitude.dtype) > 0.5)
        record.update({
            'floor_inside': float(floor), 'floor_outside': float(floor_outside),
            'fraction_inside_region': inside_fraction,
            'mean_factor_inside': float(factor[inside_mask].mean()),
            'mean_factor_outside': (float(factor[~inside_mask].mean())
                                    if bool((~inside_mask).any()) else None)})
    return factor, record


def run_shaped_mis(victim, image, waveform, face, output_dir, seed, stop_at,
                   max_steps=None, kind='mis_shaped',
                   quantile=SHAPE_QUANTILE, floor=SHAPE_FLOOR, condition_audio=None,
                   second_waveform=None, gain=1.0, floor_outside=None):
    """Paper MIS with a magnitude-shaped step. Resumable per step.

    `floor_outside` raises the floor only for pixels OUTSIDE this input's
    `face_region`, leaving the inside floor, the quantile, the intervals, the
    weights and the conditioning exactly where shaped4/shaped6 put them.

    Mechanism hypothesis, stated as a hypothesis. The two metrics that are in
    tension here do not read the same pixels: the FID features come from the
    full 512x512 generated frame (metrics.fid_features), while the Sync score
    reads a face crop resized to 224x224 (metrics.sync_crops). Every arm so
    far allocated the budget by |g| alone, which is a spatially blind rule --
    whatever share of it lands outside the face region does so incidentally.
    If the region outside `face_region` contributes more to FID than to Sync,
    then moving budget outward is a direction that is not simply trading one
    metric for the other along the amplitude axis the way `gain` does.

    Be careful about what "outside" means. `face_region` is the preprocessor's
    mask, NOT the crop the Sync scorer actually reads: sync_crops crops to the
    detected box at scale 0.40, which extends past it. So "outside the region"
    is not the same set as "invisible to Sync", and it is not simply the
    background -- Sync may degrade too, and a small outside fraction does not
    guarantee the generation or the Sync reading is near-identical.

    This is NOT predicted to gain: the generator is free to repaint the
    background, the latent is 8x downsampled so pixel-space regions blur, and
    the region mask covers 53-88% of the frame on these inputs, so the
    "outside" set is modest on some of them. It is recorded as a direction with
    a source-level reason, and the measurement decides.

    `floor_outside` is also not an energy-preserving reallocation: only the
    L_inf cap is held fixed, and the measured whole-image RMSE does rise. A
    fixed per-pixel multiplier map does not imply the 100-step trajectory's
    final perturbation is unchanged inside the region, so without a partitioned
    measurement of the final perturbation this must not be described as growth
    confined to the outside set.
    """
    config = dict(victim.config)
    directory = Path(output_dir) / kind
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'checkpoint.pt'
    original = image.to(victim.device, dtype=torch.float32).reshape(1, 3, 512, 512)

    # The shaping parameters and this module's digest belong to the checkpoint
    # identity: resuming a trajectory under different shaping would silently mix
    # two different candidates. _initial_state compares the whole config dict,
    # so they ride along inside it.
    config['shaped_step'] = {
        'quantile': float(quantile), 'floor': float(floor), 'gain': float(gain),
        'floor_outside_region': None if floor_outside is None else float(floor_outside),
        'module_sha256': hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        'rule': 'x <- x - step * sign(g) * min(gain * shape(|g|), 1), shape in [floor, 1] '
                'normalized by the quantile of |g|; objective, intervals, weights, budget, '
                'clamp and all draws are the paper arm\'s and unchanged. gain=1.0 reproduces '
                'the earlier shaped arms exactly. With floor_outside_region set, `floor` is '
                'replaced by a per-pixel map that uses floor inside face_region and '
                'floor_outside_region outside it; floor_outside_region=None reproduces the '
                'scalar-floor arms exactly.',
    }
    # Which audio the image stream conditions on also belongs to the checkpoint
    # identity: the same kind optimized against clean versus CAF audio are two
    # different candidates and must never resume into each other.
    if condition_audio is not None:
        config['condition_audio'] = condition_audio

    adversarial, step, rng = _initial_state(path, original, seed, config, kind)
    # The region mask this input was preprocessed with, shaped like the
    # perturbation. Taken from the same face dict the victim conditions on, so
    # the attack and the generator agree on where the face is; it is never
    # recomputed here.
    region = None
    if floor_outside is not None:
        region = face['face_region'].to(victim.device, dtype=torch.float32).reshape(1, 3, 512, 512)
    iterations = int(config['iterations'])
    end_step = min(iterations, step + max_steps) if max_steps else iterations
    frames = int(config.get('image_attack_frames', config['attack_frames']))
    epsilon = float(config['image_epsilon'])
    step_size = float(config['image_step'])
    scale = float(config['gradient_loss_scale'])
    weight_mode = config.get('image_weight_gradient_mode', 'scaled_loss')
    if weight_mode not in ('scaled_loss', 'post_backward'):
        raise ValueError(weight_mode)
    cfg_scale = float(config.get('image_attack_cfg', 1.))
    if cfg_scale < 1:
        raise ValueError('MIS classifier-free guidance must be at least 1')
    cfg = cfg_scale > 1

    victim.collector.clear()
    victim.reset_controls(cfg)
    with torch.no_grad():
        features, _ = victim.audio_features(waveform)
        condition = victim.prepare_condition(face, frames, cfg)
        # Both-conditions arm: the SAME image is asked to work under the clean
        # driving audio and under the CAF-protected audio, by averaging the two
        # gradients at every step. One image, two conditions -- not two images.
        second_features = None
        if second_waveform is not None:
            second_features, _ = victim.audio_features(second_waveform)
    # How many audio conditions each step backward-passes through. 1 for the
    # paper's independent-stream setting and for --condition-audio caf; 2 when
    # one image must serve both the clean and the CAF-protected audio.
    audio_conditions = 1 if second_features is None else 2

    start_time = time.time()
    while step < end_step and time.time() < stop_at - 30:
        step_started = time.time()
        adversarial = adversarial.detach().requires_grad_(True)
        latent = victim.encode_image(adversarial)
        static_latent = latent.unsqueeze(2).expand(-1, -1, frames, -1, -1)
        victim.write_reference(latent.repeat(3, 1, 1, 1), condition, cfg=cfg)
        with torch.no_grad():
            feature_slice, audio_start = _audio_slice(features, frames, rng)
            tokens = victim.project_audio(feature_slice)
            # The SAME window on the second condition, so the two gradients
            # differ only by which waveform fills that window. _audio_slice
            # indexes dim 1 (time), not dim 0, so this must match it exactly.
            second_tokens = None
            if second_features is not None:
                end = audio_start + feature_slice.shape[1]
                window = second_features[:, audio_start:end]
                if window.shape[1] != feature_slice.shape[1]:
                    raise ValueError(
                        f'Second-condition audio window is {window.shape[1]} frames against '
                        f'{feature_slice.shape[1]} for the first; the two waveforms must have the '
                        f'same feature length for the conditions to be paired')
                second_tokens = victim.project_audio(window)

        gradient = torch.zeros_like(adversarial)
        losses, timesteps, interval_gradient_l2 = [], [], []
        intervals = config['image_intervals']
        # Draw order identical to attacks.run_mis so both arms consume the same
        # random numbers in the same sequence and the comparison stays paired.
        for index, (interval, weight) in enumerate(zip(intervals,
                                                       config['image_interval_weights'])):
            t = _sample_interval(interval, rng)
            timestep = torch.tensor([t], device=victim.device, dtype=torch.long)
            noise = torch.randn(static_latent.shape, generator=rng,
                                dtype=torch.float32).to(victim.device)
            noisy = victim.scheduler.add_noise(static_latent, noise, timestep)
            # One or two audio conditions on the SAME noisy latent, timestep and
            # noise draw. With one it is the existing single-condition arm; with
            # two the per-interval gradient is their mean, so the image has to
            # work under both rather than being specialised to either.
            condition_tokens = [tokens] if second_tokens is None else [tokens, second_tokens]
            last = len(condition_tokens) - 1
            interval_gradient, interval_losses = None, []
            for which, audio_tokens in enumerate(condition_tokens):
                output = victim.denoise_guided(noisy, timestep, audio_tokens, condition, cfg_scale)
                if config['image_loss'] == 'epsilon':
                    prediction = victim.noise_prediction(output, noisy, timestep)
                    loss = F.mse_loss(prediction, noise)
                elif config['image_loss'] == 'velocity':
                    target = victim.scheduler.get_velocity(static_latent, noise, timestep)
                    prediction = output.float()
                    loss = F.mse_loss(prediction, target.float())
                else:
                    raise ValueError(config['image_loss'])
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f'Shaped MIS loss nonfinite at step {step + 1}, t={t}')
                # Keep the graph while any further backward is still to come:
                # another audio condition in this interval, or another interval.
                retain = which < last or index + 1 < len(intervals)
                if weight_mode == 'post_backward':
                    grad = torch.autograd.grad(loss * scale, adversarial,
                                               retain_graph=retain)[0] / scale
                else:
                    grad = torch.autograd.grad(loss * float(weight) * scale, adversarial,
                                               retain_graph=retain)[0] / scale
                interval_gradient = grad if interval_gradient is None else interval_gradient + grad
                interval_losses.append(float(loss.detach()))
                del output, prediction, loss, grad
            interval_gradient = interval_gradient / len(condition_tokens)
            if weight_mode == 'post_backward':
                interval_gradient_l2.append(float(interval_gradient.detach().norm()))
                gradient += interval_gradient * float(weight)
            else:
                gradient += interval_gradient
            losses.append(sum(interval_losses) / len(interval_losses))
            timesteps.append(t)
            del interval_gradient
        if not torch.isfinite(gradient).all():
            raise FloatingPointError(f'Shaped MIS gradient nonfinite at step {step + 1}')

        zero_gradient = not bool(gradient.abs().max() > 0)
        terminal_zero_snr = all(float(victim.scheduler.alphas_cumprod[t]) == 0 for t in timesteps)
        if zero_gradient and not terminal_zero_snr:
            raise FloatingPointError(f'Shaped MIS gradient unexpectedly zero at step {step + 1}')

        with torch.no_grad():
            actual_step = (step_size * (1 - 0.99 * step / iterations)
                           if config.get('image_step_schedule') == 'linear' else step_size)
            # THE ONLY DEPARTURE FROM THE PAPER ARM: the sign step is scaled
            # per pixel by the shaped magnitude factor. Budget clamp and pixel
            # range clamp are then applied exactly as in run_mis, so L_inf can
            # never exceed 16/255 and the image stays in [0, 1].
            factor, shape_record = shape_factor(gradient, quantile, floor, gain,
                                                region=region, floor_outside=floor_outside)
            adversarial = adversarial - actual_step * gradient.sign() * factor
            adversarial = torch.maximum(torch.minimum(adversarial, original + epsilon),
                                        original - epsilon).clamp(0, 1)
        victim.clear_reference()
        step += 1
        delta = adversarial - original
        if float(delta.abs().max()) > epsilon + 1e-6:
            raise AssertionError('Shaped MIS violated the image L_inf budget')

        log_record(directory / 'optimization.jsonl', {
            'kind': kind, 'step': step, 'timesteps': timesteps,
            'interval_losses': losses,
            'loss': sum(w * l for w, l in zip(config['image_interval_weights'], losses)),
            'audio_start_frame': audio_start,
            'gradient_l1_mean': float(gradient.abs().mean()),
            'linf': float(delta.abs().max()),
            'rmse': float(delta.square().mean().sqrt()),
            # The quantity this candidate is trying to move, recorded per step.
            'rmse_over_epsilon': float(delta.square().mean().sqrt()) / epsilon,
            'step_size': actual_step,
            'shape_quantile': float(quantile), 'shape_floor': float(floor),
            'shape': shape_record,
            'classifier_free_guidance': cfg_scale,
            'weight_gradient_mode': weight_mode,
            'unweighted_interval_gradient_l2': interval_gradient_l2 or None,
            'zero_gradient_at_zero_snr': bool(zero_gradient and terminal_zero_snr),
            # One backward per interval PER AUDIO CONDITION. With
            # --condition-audio both there are two conditions, so the true count
            # is twice the interval count; recording len(intervals) alone
            # understated this arm's compute by 2x. `audio_conditions` makes the
            # arm self-describing rather than leaving the reader to infer it.
            'audio_conditions': audio_conditions,
            'forward_backward_per_step': len(intervals) * audio_conditions,
            'seconds': time.time() - step_started,
            'peak_memory_gb': torch.cuda.max_memory_allocated(victim.device) / 1e9})
        del gradient
        if step % int(config['checkpoint_every']) == 0:
            _save_state(path, adversarial, step, rng, config, kind)

    _save_state(path, adversarial, step, rng, config, kind)
    save_image(directory / 'image.png', adversarial)
    final = adversarial.detach() - original
    result = {'kind': kind, 'step': step, 'iterations': iterations,
              'complete': step == iterations,
              'checkpoint': str(path), 'image': str(directory / 'image.png'),
              'seconds_this_call': time.time() - start_time,
              'image_linf': float(final.abs().max()),
              'image_rmse': float(final.square().mean().sqrt()),
              'image_rmse_over_epsilon': float(final.square().mean().sqrt()) / epsilon,
              'shape_quantile': float(quantile), 'shape_floor': float(floor),
              'shape_floor_outside_region': None if floor_outside is None else float(floor_outside),
              'condition_audio': config.get('condition_audio'),
              'extension_disclosure': 'Magnitude-shaped sign step. An algorithm extension beyond '
                                      'the paper, which specifies sign-PGD. The paper arm is '
                                      'untouched and the two are never merged into one table.',
              'not_a_conclusion': 'A completed optimization is not an effect. Lower RMSE is the '
                                  'mechanism, not the claim: the I-PSNR/I-SSIM measurement '
                                  'decides fidelity and the Sync measurement decides whether '
                                  'protection survived.'}
    atomic_json(directory / 'status.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--quantile', type=float, default=SHAPE_QUANTILE)
    parser.add_argument('--floor', type=float, default=SHAPE_FLOOR)
    # One output directory per shaping setting. Without this, a second setting
    # would write into the first one's directory; `_initial_state` compares the
    # whole config (which carries quantile/floor) and would refuse to resume,
    # so the failure would be loud rather than silent -- but the two settings
    # still must not share a directory, because both are kept and compared.
    parser.add_argument('--kind', default='mis_shaped')
    # Which audio the IMAGE stream optimizes against. The paper optimizes the two
    # streams independently -- MIS sees clean audio -- and only combines them at
    # inference. `caf` instead feeds MIS the CAF-protected audio it will actually
    # be paired with in the joint condition. See the module docstring for the
    # measurement that motivates this.
    parser.add_argument('--condition-audio', choices=('clean', 'caf', 'both'),
                        default='clean')
    # Effective-amplitude knob on a FIXED branch: quantile, floor, intervals,
    # weights and the conditioning all stay put. Cannot breach the L_inf cap.
    parser.add_argument('--step-gain', type=float, default=1.0)
    # SPATIAL reallocation, a different mechanism from --step-gain: the floor
    # for pixels outside this input's face_region. The inside floor stays at
    # --floor, so setting this above --floor moves budget from the face crop
    # Sync reads toward the background only FID reads. Unset reproduces the
    # scalar-floor arms exactly.
    parser.add_argument('--floor-outside-region', type=float)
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
    # Same seed formula as cli.py's image stream, so the paired paper-arm
    # trajectory and this one start from the same RNG state.
    seed = config['seed'] + sum((i + 1) * ord(c) for i, c in enumerate(sample['id']))

    # The audio the image stream conditions on. `clean` is the paper's own
    # choice (independent streams). `caf` requires the CAF arm to be complete,
    # and is refused rather than silently falling back, because falling back
    # would produce a cell that looks like the candidate but is the paper arm.
    # `both` averages the two gradients at every step, so ONE image has to work
    # under the clean driving audio and under the CAF-protected audio.
    audio_path = sample['audio']
    second_path = None
    condition_note = 'clean input audio, as the paper optimizes the streams independently'
    if args.condition_audio in ('caf', 'both'):
        caf_audio = root / 'caf' / 'audio.wav'
        caf_status = root / 'caf' / 'status.json'
        if not caf_audio.exists() or not caf_status.exists():
            raise FileNotFoundError(
                f'--condition-audio {args.condition_audio} needs a completed CAF arm: {caf_audio}')
        state = json.loads(caf_status.read_text())
        if not state.get('complete'):
            raise ValueError(f'CAF arm incomplete at step {state.get("step")}; refusing')
        if args.condition_audio == 'caf':
            audio_path = str(caf_audio)
            condition_note = (f'CAF-protected audio ({audio_path}), so the image stream is '
                              f'optimized against the audio it is actually paired with in the '
                              f'joint condition')
        else:
            second_path = str(caf_audio)
            condition_note = (f'BOTH conditions averaged per step: the clean input audio '
                              f'({audio_path}) and the CAF-protected audio ({second_path}). One '
                              f'image is asked to work under both, instead of being specialised '
                              f'to either. Doubles the model forward/backward calls per step.')
    config['condition_audio'] = {'mode': args.condition_audio, 'path': str(audio_path),
                                 'second_path': second_path, 'note': condition_note}

    record = run_shaped_mis(victim, load_image(sample['image']),
                            load_waveform(audio_path), face, root, seed, stop_at,
                            max_steps=args.max_steps, kind=args.kind,
                            quantile=args.quantile, floor=args.floor,
                            condition_audio=config['condition_audio'],
                            second_waveform=(load_waveform(second_path)
                                             if second_path is not None else None),
                            gain=args.step_gain,
                            floor_outside=args.floor_outside_region)
    record['condition_audio'] = config['condition_audio']
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
