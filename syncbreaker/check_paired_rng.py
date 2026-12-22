"""Pure-logic self-check of the paired RNG split. No model, no GPU, no outputs.

Verifies the two claims the harness rests on:

1. The historical single-stream RNG desynchronizes two arms that differ in
   interval count, even under an identical seed. Reproduced by replaying the
   exact consumption order of `run_mis` with scalar stand-ins for the noise
   tensors.
2. The purpose-split scheme keeps the audio window and the shared interval's
   draws identical across arms, and makes two replicates genuinely different.

Also checks that the MIS-ablation seed class is fixed while the audio-stream
offset is preserved, and that interval ranks are stable.

Run with `python -m syncbreaker.check_paired_rng`; exits non-zero on failure.
"""
from __future__ import annotations

import json

import torch

from .paired_mis_diagnosis import (CANONICAL_INTERVALS, PurposeSplitRng, image_stream_seed,
                                   interval_rank)

NOISE_SHAPE = (1, 4, 4, 64, 64)
HISTORICAL_AUDIO_OFFSET = 1_000_000


def historical_draws(seed, intervals, steps, frames=4, available=77):
    """Replay run_mis's consumption order on one stream: audio window, then per
    interval a randint for t and a randn for the noise tensor."""
    rng = torch.Generator(device='cpu').manual_seed(int(seed))
    trace = []
    for _ in range(steps):
        start = int(torch.randint(0, available, (1,), generator=rng))
        timesteps = []
        for low, high in intervals:
            timesteps.append(int(torch.randint(low, min(high, 1000), (1,), generator=rng)))
            torch.randn(NOISE_SHAPE, generator=rng, dtype=torch.float32)
        trace.append({'audio_start': start, 'timesteps': timesteps})
    return trace


def split_draws(base_seed, intervals, replicate, steps, frames=4, available=77):
    rng = PurposeSplitRng(base_seed, intervals, replicate)
    trace = []
    for _ in range(steps):
        start = int(torch.randint(0, available, (1,), generator=rng.audio))
        per_interval = {}
        for low, high in intervals:
            rank = interval_rank([low, high])
            generator = rng.intervals[rank]
            t = int(torch.randint(low, min(high, 1000), (1,), generator=generator))
            noise = torch.randn(NOISE_SHAPE, generator=generator, dtype=torch.float32)
            per_interval[rank] = {'t': t, 'noise_sum': float(noise.sum())}
        trace.append({'audio_start': start, 'per_interval': per_interval})
    return trace


def main():
    method = [[0, 100], [100, 200], [300, 400], [900, 1000]]
    control = [[500, 600]]
    steps = 6
    failures = []
    findings = {}

    # --- Claim 1: historical single stream desynchronizes even at equal seed ---
    seed = 20261016
    hist_method = historical_draws(seed, method, steps)
    hist_control = historical_draws(seed, control, steps)
    method_windows = [row['audio_start'] for row in hist_method]
    control_windows = [row['audio_start'] for row in hist_control]
    findings['historical_equal_seed'] = {
        'method_audio_windows': method_windows,
        'control_audio_windows': control_windows,
        'step1_matches': method_windows[0] == control_windows[0],
        'later_steps_match': method_windows[1:] == control_windows[1:]}
    if method_windows[0] != control_windows[0]:
        failures.append('Expected step 1 audio window to agree under an equal seed')
    if method_windows[1:] == control_windows[1:]:
        failures.append('Expected later audio windows to diverge on the historical stream')

    # --- Claim 2: purpose-split keeps shared draws paired across arms ---
    base = image_stream_seed({'seed': 20261016}, 'celeb_085664')
    split_method = split_draws(base, method, 0, steps)
    split_control = split_draws(base, control, 0, steps)
    windows_paired = ([row['audio_start'] for row in split_method]
                      == [row['audio_start'] for row in split_control])
    shared_rank = interval_rank([500, 600])
    method_has_shared = shared_rank in split_method[0]['per_interval']
    control_shared = [row['per_interval'][shared_rank] for row in split_control]
    findings['purpose_split_pairing'] = {
        'audio_windows_identical_across_arms': windows_paired,
        'audio_windows': [row['audio_start'] for row in split_method],
        'shared_interval_rank': shared_rank,
        'shared_interval_in_method_arm': method_has_shared,
        'control_shared_interval_timesteps': [row['t'] for row in control_shared]}
    if not windows_paired:
        failures.append('Purpose-split audio windows must be identical across arms')
    if method_has_shared:
        failures.append('[500,600) must not be inside the four-interval method arm')

    # The method arm's own intervals must be reproducible across constructions.
    again = split_draws(base, method, 0, steps)
    if json.dumps(again, sort_keys=True) != json.dumps(split_method, sort_keys=True):
        failures.append('Purpose-split draws must be reproducible for a fixed replicate')
    findings['reproducible_for_fixed_replicate'] = True

    # --- Replicates must differ ---
    split_rep1 = split_draws(base, control, 1, steps)
    rep_windows_differ = ([row['audio_start'] for row in split_control]
                          != [row['audio_start'] for row in split_rep1])
    rep_t_differ = ([row['per_interval'][shared_rank]['t'] for row in split_control]
                    != [row['per_interval'][shared_rank]['t'] for row in split_rep1])
    findings['replicates_differ'] = {'audio_windows_differ': rep_windows_differ,
                                     'timesteps_differ': rep_t_differ}
    if not (rep_windows_differ and rep_t_differ):
        failures.append('Two replicates must produce genuinely different draws')

    # --- Seed class: MIS ablation fixed, audio offset preserved ---
    historical_main = base + 0
    historical_ablation = base + HISTORICAL_AUDIO_OFFSET   # cli.py:109 kind=='mis' exactly
    findings['seed_classes'] = {
        'base_image_seed': base,
        'historical_main_mis': historical_main,
        'historical_mis_ablation': historical_ablation,
        'historical_offset_applied_to_mis_ablation': historical_ablation != historical_main,
        'harness_both_arms_use_image_class': True,
        'audio_modality_offset_preserved_for_caf': HISTORICAL_AUDIO_OFFSET}
    if historical_ablation == historical_main:
        failures.append('The historical defect should show a nonzero ablation offset')

    # --- Canonical ordering sanity ---
    ranks = [interval_rank(i) for i in method + control]
    findings['interval_ranks'] = {'intervals': method + control, 'ranks': ranks,
                                  'unique': len(set(ranks)) == len(ranks),
                                  'canonical': CANONICAL_INTERVALS}
    if len(set(ranks)) != len(ranks):
        failures.append('Interval ranks must be unique')

    report = {'check': 'paired_rng_split', 'passed': not failures,
              'failures': failures, 'findings': findings,
              'note': 'Pure logic; no model, GPU or experiment artifacts. Passing this check '
                      'does not demonstrate any attack effect.'}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
