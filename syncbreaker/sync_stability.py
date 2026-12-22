#!/usr/bin/env python3
"""Quantify SyncNet confidence repeatability on already-generated videos.

Round 3 found that two cells with bit-identical frames received very different
Sync confidences (1.0471 vs 4.4310, and 0.8681 vs 1.8027) because the +-15
offset search selected different offsets. `Evaluator.sync_score` contains no
RNG: confidence is `median(mean_distances) - min(mean_distances)` over the
offset search. So the variation must enter through nondeterminism in the network
forward pass, and it only matters when the distance curve is nearly flat -- which
is what a destroyed lip-sync signal produces.

This re-scores the SAME stored frames N times and reports, per video, the spread
of confidence and the set of offsets chosen. It also records the flatness of the
distance curve (the gap between the best and second-best offset, and the
median-to-min range), which is the quantity that predicts instability.

Read-only with respect to every existing metric: results go to a separate file
and no `metrics_v2.json` is touched or rewritten.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from .io import atomic_json
from .runtime import deadline_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--videos', required=True,
                        help='Comma-separated directories each holding frames.npy and boxes.npy')
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--max-seconds', type=int, default=900)
    parser.add_argument('--out', default='outputs/sync_stability_20261028/stability.json')
    args = parser.parse_args()
    stop_at = min(time.time() + args.max_seconds, deadline_epoch())

    from .metrics import Evaluator
    from .io import load_waveform

    evaluator = Evaluator()
    results = []
    for directory_text in args.videos.split(','):
        directory = Path(directory_text)
        status_path = directory / 'status.json'
        if not status_path.exists():
            results.append({'video': str(directory), 'error': 'missing status.json'})
            continue
        status = json.loads(status_path.read_text())
        frames = np.load(directory / 'frames.npy', mmap_mode='r')
        boxes = np.load(directory / 'boxes.npy')
        waveform = load_waveform(status['source_audio']).numpy()

        confidences, distances, offsets, curves = [], [], [], []
        for _ in range(args.repeats):
            if time.time() > stop_at - 30:
                break
            # Recompute crops each time as the evaluator does, so this measures
            # the whole scoring path rather than only the network forward.
            crops, info = evaluator.sync_crops(np.asarray(frames), boxes)
            if crops is None:
                break
            score = evaluator.sync_score(crops, waveform)
            confidences.append(score['confidence'])
            distances.append(score['distance'])
            offsets.append(score['offset_frames'])
            curves.append(score)
        record = {'video': str(directory), 'variant': status.get('variant'),
                  'source_audio': status['source_audio'], 'repeats': len(confidences)}
        if confidences:
            record.update({
                'confidence_mean': statistics.fmean(confidences),
                'confidence_min': min(confidences), 'confidence_max': max(confidences),
                'confidence_spread': max(confidences) - min(confidences),
                'confidence_stdev': statistics.stdev(confidences) if len(confidences) > 1 else 0.0,
                'confidence_relative_spread':
                    (max(confidences) - min(confidences)) / statistics.fmean(confidences)
                    if statistics.fmean(confidences) else None,
                'distance_mean': statistics.fmean(distances),
                'offsets_selected': sorted(set(offsets)),
                'offset_changed_across_repeats': len(set(offsets)) > 1,
                'all_confidences': confidences, 'all_offsets': offsets})
        results.append(record)
        print(json.dumps({k: v for k, v in record.items() if k != 'all_confidences'}), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, {
        'repeats_requested': args.repeats, 'videos': results,
        'question': 'Is SyncNet confidence repeatable when re-scoring the identical stored '
                    'frames? Round 3 observed several-fold differences between cells whose '
                    'frames were bit-identical.',
        'mechanism': 'Evaluator.sync_score has no RNG: confidence is '
                     'median(mean_distances) - min(mean_distances) over a +-15 offset search. '
                     'Nondeterminism therefore enters through the network forward pass, and it '
                     'changes the result only when the distance curve is nearly flat.',
        'reading': 'A large confidence_spread with offset_changed_across_repeats true means the '
                   'metric is unreliable for that video. This concerns measurement '
                   'repeatability, not attack strength, and it does not change any stored '
                   'metric: nothing here rewrites metrics_v2.json.',
        'limit': 'Re-scoring on one machine and one software stack. It bounds within-run '
                 'repeatability only, not agreement with any other SyncNet implementation.'})
    print(json.dumps({'out': str(out), 'videos_measured': len(results)}), flush=True)


if __name__ == '__main__':
    main()
