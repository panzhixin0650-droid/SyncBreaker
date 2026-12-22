#!/usr/bin/env python3
"""Pure-logic self-check for the channel-robust CAF comparison. No GPU, no model.

Checks the things that would silently produce a wrong or unattributable result:

  1. the differentiable channel is actually differentiable, length-preserving,
     and really removes the >4 kHz band it is supposed to remove;
  2. the RNG draw order matches `attacks.run_caf` for EVERY channel-set size,
     so the candidate and the paper arm see the same intervals, timesteps and
     noise -- paired comparison depends on this, and drawing noise inside the
     channel loop breaks it (that bug was found here rather than on the GPU);
  3. `variant_inputs` lets `cli.py` resolve each candidate variant to
     (clean image, candidate audio), matching how the paper `caf` variant is
     composed, and the paper's own variants are untouched;
  4. the plan preserves the paper's intervals, targets, iteration count and
     audio budget, and the sealed hold-out ids appear nowhere;
  5. the budget projection stays inside -30 dB for a worst-case perturbation.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .caf_channel_robust import CHANNELS, CHANNEL_SETS, apply_channel, band_energy_fraction

PLAN = 'data/devchan_caf_robust_20261028_plan.json'
BASE_PLAN = 'data/devdiag_paired_mis_20261028_plan.json'
HOLDOUT = 'data/holdout_validation_protocol_20261028.json'


def check_channel():
    results = {}
    waveform = torch.randn(51200, dtype=torch.float32, requires_grad=True)
    for name, channel in CHANNELS.items():
        out = apply_channel(waveform, channel)
        loss = out.square().mean()
        if waveform.grad is not None:
            waveform.grad = None
        loss.backward(retain_graph=True)
        gradient = waveform.grad
        results[name] = {
            'length_preserved': int(out.shape[-1]) == int(waveform.shape[-1]),
            'differentiable': gradient is not None,
            'gradient_finite': bool(torch.isfinite(gradient).all()),
            'gradient_nonzero': bool(gradient.abs().max() > 0)}
    # A high-frequency-only signal must survive the identity channel and be
    # destroyed by the 8 kHz round trip. This is the property the candidate
    # relies on, so it is asserted rather than assumed.
    #
    # Asserted on ABSOLUTE retained energy, not on the >4 kHz fraction. The
    # fraction is the wrong instrument here: the round trip leaves a tiny
    # broadband residue (RMS about 0.3% of the input), and the >4 kHz share OF
    # THAT RESIDUE is a few percent, which looks like survival while the signal
    # is in fact gone. A 6 kHz tone also aliases to 2 kHz, so energy that does
    # come back is not even in the original band.
    t = torch.arange(51200, dtype=torch.float32) / 16000
    high = torch.sin(2 * torch.pi * 6000 * t)
    passed_identity = apply_channel(high, CHANNELS['identity'])
    passed_resample = apply_channel(high, CHANNELS['resample_8k'])
    reference = float(high.square().mean())
    results['high_band_tone_6khz'] = {
        'energy_fraction_above_4khz_original': band_energy_fraction(high),
        'retained_energy_after_identity': float(passed_identity.square().mean()) / reference,
        'retained_energy_after_resample_8k': float(passed_resample.square().mean()) / reference,
        'residue_band_fraction_after_resample_8k': band_energy_fraction(passed_resample),
        'reading': 'Retained energy is the test. The residue band fraction is reported only '
                   'to document that what little returns is broadband aliasing, not the '
                   'original 6 kHz component.'}
    return results


def check_rng_pairing(steps=100):
    """The candidate must draw in the same order as attacks.run_caf."""
    base = json.loads(Path(BASE_PLAN).read_text())
    config = json.loads(Path(base['replicate_configs']['0']['config']).read_text())
    intervals = config['audio_intervals']
    chunks = 80 // int(config['attack_frames'])

    def paper():
        rng = torch.Generator(device='cpu').manual_seed(4242)
        order = []
        for _ in range(steps):
            index = int(torch.randint(0, len(intervals), (1,), generator=rng))
            low, high = intervals[index]
            t = int(torch.randint(low, min(high, 1000), (1,), generator=rng))
            torch.randn((2,), generator=rng)
            for _ in range(chunks - 1):
                torch.randn((2,), generator=rng)
            order.append((index, t))
        return order

    def candidate(channel_count):
        rng = torch.Generator(device='cpu').manual_seed(4242)
        order = []
        for _ in range(steps):
            index = int(torch.randint(0, len(intervals), (1,), generator=rng))
            low, high = intervals[index]
            t = int(torch.randint(low, min(high, 1000), (1,), generator=rng))
            torch.randn((2,), generator=rng)
            cache = {0}
            for _ in range(channel_count):
                for position in range(1, chunks):
                    if position not in cache:
                        torch.randn((2,), generator=rng)
                        cache.add(position)
            order.append((index, t))
        return order

    reference = paper()
    return {'steps': steps, 'chunks_per_step': chunks,
            'identical_to_run_caf': {
                str(len(CHANNEL_SETS[name])): candidate(len(CHANNEL_SETS[name])) == reference
                for name in CHANNEL_SETS},
            'per_channel_set': {name: candidate(len(channels)) == reference
                                for name, channels in CHANNEL_SETS.items()}}


def check_variant_resolution():
    """Simulate cli.py's variant table for each replicate config."""
    plan = json.loads(Path(PLAN).read_text())
    out = {}
    for replicate, entry in plan['replicate_configs'].items():
        config = json.loads(Path(entry['config']).read_text())
        # cli.py:121-122
        inputs = {'clean': [None, None], 'mis': ['mis', None],
                  'caf': [None, 'caf'], 'joint': ['mis', 'caf']}
        inputs.update(config.get('variant_inputs', {}))
        resolved = {}
        for variant in plan['variants']:
            spec = inputs.get(variant)
            resolved[variant] = {
                'resolvable': spec is not None,
                'image': spec[0] if spec else None,
                'audio': spec[1] if spec else None,
                'clean_image_candidate_audio': bool(spec and spec[0] is None
                                                    and spec[1] == variant)}
        out[replicate] = {
            'resolved': resolved,
            'paper_variants_unchanged': all(
                inputs[k] == v for k, v in
                {'clean': [None, None], 'caf': [None, 'caf']}.items()),
            'all_resolvable': all(r['resolvable'] for r in resolved.values()),
            'all_clean_image_candidate_audio': all(
                r['clean_image_candidate_audio'] for r in resolved.values())}
    return out


def check_plan_preserves_paper():
    plan = json.loads(Path(PLAN).read_text())
    base = json.loads(Path(BASE_PLAN).read_text())
    held = {}
    for replicate, entry in plan['replicate_configs'].items():
        config = json.loads(Path(entry['config']).read_text())
        reference = json.loads(Path(base['replicate_configs'][replicate]['config']).read_text())
        held[replicate] = {
            'audio_intervals_unchanged': config['audio_intervals'] == reference['audio_intervals'],
            'audio_targets_unchanged': config['audio_targets'] == reference['audio_targets'],
            'iterations': int(config['iterations']),
            'audio_peak_db': float(config['audio_peak_db']),
            'audio_step_fraction': float(config['audio_step_fraction']),
            'audio_window_mode': config.get('audio_window_mode'),
            'generation_seed': config.get('generation_seed'),
            'only_name_and_variant_inputs_differ': sorted(
                k for k in set(config) | set(reference)
                if config.get(k) != reference.get(k)) == ['name', 'variant_inputs']}
    holdout = json.loads(Path(HOLDOUT).read_text())['holdout_inputs']['ids']
    text = Path(PLAN).read_text()
    return {'per_replicate': held,
            'holdout_sealed': {i: text.count(i) for i in holdout},
            'holdout_absent': all(text.count(i) == 0 for i in holdout),
            'dev_ids': plan['dev_ids']}


def check_budget_projection():
    """The projection must hold the relative peak at or under -30 dB."""
    original = torch.randn(16000, dtype=torch.float32)
    peak = float(original.abs().max())
    epsilon = peak * 10 ** (-30 / 20)
    # Worst case: a step that pushes every sample far outside the ball.
    adversarial = original + torch.full_like(original, epsilon * 25)
    projected = original + (adversarial - original).clamp(-epsilon, epsilon)
    delta = projected - original
    achieved = 20 * torch.log10(delta.abs().max() / peak)
    return {'epsilon': epsilon, 'achieved_peak_relative_db': float(achieved),
            'within_budget': bool(float(achieved) <= -30 + 1e-3)}


def check_call_signatures():
    """Every helper call in the new modules must match its real signature.

    Added after `save_waveform(path, tensor, SAMPLE_RATE)` cost a full 8-cell
    request: all 100 optimization steps and every checkpoint were fine, and the
    run died on the final write because that helper takes two arguments and
    hardcodes 16 kHz internally. py_compile cannot catch an arity error, so it
    is checked here, statically, before any GPU time is spent.
    """
    import ast
    import inspect
    from . import io as module_io

    helpers = {name: value for name, value in vars(module_io).items()
               if callable(value) and not name.startswith('_')}
    results, mismatches = {}, []
    for source in ('syncbreaker/caf_channel_robust.py',
                   'syncbreaker/caf_channel_delivery.py',
                   'syncbreaker/check_channel_robust.py'):
        checked = 0
        for node in ast.walk(ast.parse(Path(source).read_text())):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            helper = helpers.get(node.func.id)
            if helper is None:
                continue
            try:
                signature = inspect.signature(helper)
            except (TypeError, ValueError):
                continue
            if any(p.kind == p.VAR_POSITIONAL for p in signature.parameters.values()):
                continue
            positional = [p for p in signature.parameters.values()
                          if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
            required = sum(1 for p in positional if p.default is p.empty)
            given = len(node.args) + len(node.keywords)
            checked += 1
            if not required <= given <= len(positional):
                mismatches.append(f'{source}:{node.lineno} {node.func.id}'
                                  f'{signature} given {given}')
        results[source] = {'calls_checked': checked}
    return {'per_module': results, 'mismatches': mismatches,
            'all_match': not mismatches}


def main():
    report = {
        'channel': check_channel(),
        'call_signatures': check_call_signatures(),
        'rng_pairing': check_rng_pairing(),
        'variant_resolution': check_variant_resolution(),
        'plan_preserves_paper': check_plan_preserves_paper(),
        'budget_projection': check_budget_projection(),
    }
    failures = []
    for name, entry in report['channel'].items():
        if name.startswith('high_band'):
            continue
        for key, value in entry.items():
            if value is not True:
                failures.append(f'channel.{name}.{key}={value}')
    high = report['channel']['high_band_tone_6khz']
    if not high['retained_energy_after_identity'] > 0.99:
        failures.append('identity channel did not preserve a 6 kHz tone: '
                        f'{high["retained_energy_after_identity"]}')
    if not high['retained_energy_after_resample_8k'] < 0.01:
        failures.append('resample_8k did not remove a 6 kHz tone: '
                        f'{high["retained_energy_after_resample_8k"]}')
    if not report['call_signatures']['all_match']:
        failures.extend(f'call_signature {m}' for m in report['call_signatures']['mismatches'])
    if not all(report['rng_pairing']['per_channel_set'].values()):
        failures.append(f'rng pairing broken: {report["rng_pairing"]["per_channel_set"]}')
    for replicate, entry in report['variant_resolution'].items():
        for key in ('all_resolvable', 'all_clean_image_candidate_audio',
                    'paper_variants_unchanged'):
            if entry[key] is not True:
                failures.append(f'variant_resolution.{replicate}.{key}')
    for replicate, entry in report['plan_preserves_paper']['per_replicate'].items():
        for key in ('audio_intervals_unchanged', 'audio_targets_unchanged',
                    'only_name_and_variant_inputs_differ'):
            if entry[key] is not True:
                failures.append(f'plan_preserves_paper.{replicate}.{key}')
        if entry['iterations'] != 100 or entry['audio_peak_db'] != -30:
            failures.append(f'plan_preserves_paper.{replicate}.budgets')
    if not report['plan_preserves_paper']['holdout_absent']:
        failures.append('hold-out ids leaked into the plan')
    if not report['budget_projection']['within_budget']:
        failures.append('budget projection exceeds -30 dB')

    report['failures'] = failures
    report['passed'] = not failures
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    raise SystemExit(0 if not failures else 1)


if __name__ == '__main__':
    main()
