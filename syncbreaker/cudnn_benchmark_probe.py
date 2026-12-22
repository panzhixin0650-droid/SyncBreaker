#!/usr/bin/env python3
"""Does cuDNN autotuning under concurrency explain the irreproducible Sync scores?

Standing problem: 14 of 120 development Sync records could not be reproduced
from the frames, boxes and audio stored beside them. Six candidate causes were
excluded by experiment (scorer RNG -- `sync_score` draws no random numbers;
a flat distance curve; GPU-dependent boxes; in-process state carry-over; CPU
thread count; and a write-order race, for which mtime ordering was only weak
evidence and never sufficient).

The resampling batch then produced a decisive observation: for
`hdtf_Radio31_001` the two replicates hold BIT-IDENTICAL audio, frames and
boxes (element-wise `np.array_equal`, not just equal digests), yet their stored
scores differ (2.3058 vs 2.3784) while single-process canonical re-scoring
returns 2.3784 both times. Identical bytes, identical code, identical weights,
two different answers -- so the nondeterminism is inside the scoring
computation, not the inputs and not the RNG.

Located mechanism, by code inspection: `face_alignment` executes
`torch.backends.cudnn.benchmark = True` unconditionally, both in
`FaceAlignment.__init__` (api.py:98) and again in `batch_detect`
(detection/sfd/detect.py:27). `metrics.Evaluator.__init__` constructs
`FaceAlignment`, so every evaluation process has cuDNN autotuning silently
enabled before SyncNet's convolutions ever run, and `evaluate.py` never pins
the flag. Autotuning selects a convolution algorithm by measured wall-clock
time; under 8-way GPU contention the fastest candidate can differ between
processes, and different algorithms reduce in different orders, so the float
results differ.

That is consistent with every observation above, but consistency is not proof,
so this module tries to FALSIFY it. The prediction is specific and directional:

  * benchmark left at the library default (True), many concurrent workers
      -> repeated scoring of ONE fixed video disagrees across workers.
  * benchmark explicitly pinned False, same concurrency, same video
      -> every worker returns the same value.

If the pinned-off arm also disagrees, the hypothesis is WRONG and autotuning is
not the cause. If both arms agree, this probe reproduced nothing and decides
nothing -- that outcome is reported as inconclusive, not as support.

Read-only with respect to every existing artifact: inputs are opened for
reading, `metrics_v2.json` and `sync_canonical.json` are never touched, and all
output goes to the directory given by `--out`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .io import atomic_json
from .runtime import deadline_epoch


def score_once(video, audio, repeats, benchmark):
    """Score one video `repeats` times in this process under a fixed flag."""
    from .metrics import Evaluator
    from .io import load_waveform

    torch.set_num_threads(1)
    # Evaluator construction is what pulls in face_alignment, which flips the
    # flag. Build it FIRST, then set the flag, so the arm is what it claims to
    # be rather than being silently overwritten by the library.
    evaluator = Evaluator()
    torch.backends.cudnn.benchmark = bool(benchmark)
    observed_after_build = bool(torch.backends.cudnn.benchmark)

    frames = np.load(Path(video) / 'frames.npy', mmap_mode='r')
    boxes = np.load(Path(video) / 'boxes.npy')
    waveform = load_waveform(str(audio)).numpy()

    values = []
    for _ in range(repeats):
        crops, info = evaluator.sync_crops(frames, boxes)
        if crops is None:
            values.append({'error': info.get('sync_error')})
            continue
        # The face detector re-enables benchmark inside batch_detect, so reassert
        # the flag immediately before the convolutions being measured.
        torch.backends.cudnn.benchmark = bool(benchmark)
        score = evaluator.sync_score(crops, waveform)
        values.append({'confidence': score['confidence'], 'distance': score['distance'],
                       'offset_frames': score['offset_frames'], 'windows': score['windows']})
    return {'benchmark_requested': bool(benchmark),
            'benchmark_observed': observed_after_build,
            'values': values}


def summarize(arm, records):
    """Collapse one arm's worker results into agreement/disagreement."""
    confidences = [v['confidence'] for r in records for v in r['values']
                   if 'confidence' in v]
    distinct = sorted({round(c, 9) for c in confidences})
    return {'arm': arm,
            'workers': len(records),
            'scores_collected': len(confidences),
            'distinct_values': len(distinct),
            'spread': (max(confidences) - min(confidences)) if confidences else None,
            'values_seen': distinct[:12],
            'reproducible': len(distinct) <= 1 if confidences else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True,
                        help='Directory holding frames.npy and boxes.npy (read-only)')
    parser.add_argument('--audio', required=True, help='Driving audio (read-only)')
    parser.add_argument('--workers', type=int, default=8,
                        help='Concurrent processes, one per authorized GPU')
    parser.add_argument('--repeats', type=int, default=3, help='Scorings per worker')
    parser.add_argument('--max-seconds', type=int, default=900)
    parser.add_argument('--out', default='outputs/cudnn_benchmark_probe_20261028')
    parser.add_argument('--run-worker', help='Internal: JSON spec for one worker')
    args = parser.parse_args()

    if args.run_worker:
        spec = json.loads(args.run_worker)
        result = score_once(spec['video'], spec['audio'], spec['repeats'], spec['benchmark'])
        Path(spec['handoff']).write_text(json.dumps(result) + '\n')
        return

    stop_at = min(time.time() + args.max_seconds, deadline_epoch())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    arms = {}
    for arm, benchmark in (('benchmark_default_true', True), ('benchmark_pinned_false', False)):
        if time.time() > stop_at - 120:
            arms[arm] = {'skipped': 'budget'}
            continue
        children = []
        for index in range(args.workers):
            handoff = out / f'{arm}_worker{index}.json'
            spec = {'video': args.video, 'audio': args.audio, 'repeats': args.repeats,
                    'benchmark': benchmark, 'handoff': str(handoff)}
            children.append((subprocess.Popen(
                [sys.executable, '-m', 'syncbreaker.cudnn_benchmark_probe',
                 '--video', args.video, '--audio', args.audio,
                 '--run-worker', json.dumps(spec)],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(index % 8)),
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE), handoff, index))
        records = []
        for child, handoff, index in children:
            _, errors = child.communicate()
            if handoff.exists():
                records.append(json.loads(handoff.read_text()))
            else:
                records.append({'worker': index, 'failed': True,
                                'returncode': child.returncode,
                                'stderr': errors.decode()[-600:]})
        arms[arm] = {'summary': summarize(arm, [r for r in records if 'values' in r]),
                     'failed_workers': [r for r in records if 'values' not in r]}

    default_arm = arms.get('benchmark_default_true', {}).get('summary') or {}
    pinned_arm = arms.get('benchmark_pinned_false', {}).get('summary') or {}
    default_split = default_arm.get('reproducible') is False
    pinned_stable = pinned_arm.get('reproducible') is True
    if default_split and pinned_stable:
        verdict = ('SUPPORTED: concurrent scoring disagreed with autotuning enabled and '
                   'agreed with it pinned off. cuDNN algorithm selection is a sufficient '
                   'explanation for the irreproducible records.')
    elif default_split and pinned_arm.get('reproducible') is False:
        verdict = ('REFUTED: scoring disagreed in BOTH arms, so pinning cudnn.benchmark off '
                   'does not remove the nondeterminism and autotuning is not the cause. '
                   'Another mechanism is at work and remains unidentified.')
    elif default_arm.get('reproducible') is True:
        verdict = ('INCONCLUSIVE: this probe did not reproduce any disagreement even with '
                   'autotuning enabled, so it neither supports nor refutes the hypothesis. '
                   'The original disagreements arose under a full 8-way optimize/generate/'
                   'evaluate load, which this scoring-only probe does not recreate.')
    else:
        verdict = 'INCONCLUSIVE: insufficient successful workers to compare the two arms.'

    report = {
        'video': args.video, 'audio': args.audio,
        'workers': args.workers, 'repeats_per_worker': args.repeats,
        'arms': arms,
        'verdict': verdict,
        'hypothesis': 'face_alignment sets torch.backends.cudnn.benchmark = True globally '
                      '(api.py:98 and detection/sfd/detect.py:27); Evaluator builds '
                      'FaceAlignment, so evaluation runs with autotuning on and never pins '
                      'it. Under contention the timed algorithm choice can differ between '
                      'processes, and different algorithms reduce in different orders.',
        'falsification_rule': 'Disagreement in the pinned-off arm refutes the hypothesis. '
                              'Agreement in both arms reproduces nothing and decides nothing.',
        'read_only': 'No existing artifact is modified. metrics_v2.json and '
                     'sync_canonical.json files are not written, and all output stays under '
                     '--out.',
        'limits': 'One video. A scoring-only probe does not reproduce the original mixed '
                  'optimize/generate/evaluate contention, so a negative result here does '
                  'not prove the production path is deterministic.',
    }
    atomic_json(out / 'report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
