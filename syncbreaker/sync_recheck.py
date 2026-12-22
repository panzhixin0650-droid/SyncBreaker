#!/usr/bin/env python3
"""Verify that stored Sync metrics can be reproduced from their own artifacts.

Round 3 produced one metric record that could not be reproduced from the frames,
boxes and audio stored beside it: `celeb_167870` rep0 held
confidence 1.0471 / offset -15, while re-scoring that directory -- with either
replicate's boxes -- yields 4.4312 / offset -2 every time. The scoring function
itself is deterministic (8/8 repeats, spread 0.0, including the most heavily
attacked video), and the per-offset distance curve for that video has a clear
optimum with a 1.10 margin, so neither a flat curve nor the 0.0016-pixel box
difference explains it. The cause of that one record is unlocated.

Rather than trust every stored number, this check re-scores each video from its
own saved artifacts and reports disagreements. It is read-only: nothing is
rewritten, so a disagreement is surfaced for judgement instead of being quietly
repaired. Use it to decide which records are safe to report.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .io import atomic_json
from .runtime import deadline_epoch

# A Sync confidence difference below this is treated as benign numerical drift.
TOLERANCE = 1e-3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--roots', required=True,
                        help='Comma-separated run roots, e.g. outputs/foo,outputs/bar')
    parser.add_argument('--variants', default='',
                        help='Optional comma-separated variant filter')
    parser.add_argument('--version', default='metrics_v2')
    parser.add_argument('--max-seconds', type=int, default=900)
    parser.add_argument('--out', default='outputs/sync_recheck_20261028/recheck.json')
    args = parser.parse_args()
    stop_at = min(time.time() + args.max_seconds, deadline_epoch())
    wanted = set(args.variants.split(',')) if args.variants else None

    from .metrics import Evaluator
    from .io import load_waveform

    evaluator = Evaluator()
    checked, mismatched, skipped = [], [], []
    for root_text in args.roots.split(','):
        # Run roots nest differently: a per-replicate run is
        # `<root>/<id>/generated/<variant>/`, while the transmission root adds a
        # replicate level, `<root>/rep<k>/<id>/generated/<variant>/`. Match both
        # depths and de-duplicate, so no record is silently skipped.
        root = Path(root_text)
        found = sorted(set(root.glob('*/generated/*/' + args.version + '.json'))
                       | set(root.glob('*/*/generated/*/' + args.version + '.json')))
        for metrics_path in found:
            if time.time() > stop_at - 30:
                skipped.append({'metrics': str(metrics_path), 'reason': 'budget'})
                continue
            directory = metrics_path.parent
            if wanted is not None and directory.name not in wanted:
                continue
            stored = json.loads(metrics_path.read_text())
            recorded = stored.get('sync_driving_audio')
            if not isinstance(recorded, dict) or recorded.get('confidence') is None:
                skipped.append({'metrics': str(metrics_path), 'reason': 'no stored sync score'})
                continue
            if not (directory / 'frames.npy').exists() or not (directory / 'boxes.npy').exists():
                skipped.append({'metrics': str(metrics_path), 'reason': 'missing frames or boxes'})
                continue
            frames = np.load(directory / 'frames.npy', mmap_mode='r')
            boxes = np.load(directory / 'boxes.npy')
            crops, _ = evaluator.sync_crops(np.asarray(frames), boxes)
            if crops is None:
                skipped.append({'metrics': str(metrics_path), 'reason': 'no sync crops'})
                continue
            fresh = evaluator.sync_score(crops, load_waveform(stored['source_audio']).numpy())
            delta = abs(fresh['confidence'] - recorded['confidence'])
            row = {'metrics': str(metrics_path), 'variant': stored.get('variant'),
                   'id': stored.get('id'),
                   'stored_confidence': recorded['confidence'],
                   'fresh_confidence': fresh['confidence'],
                   'confidence_delta': delta,
                   'stored_offset': recorded.get('offset_frames'),
                   'fresh_offset': fresh['offset_frames'],
                   'reproducible': delta <= TOLERANCE}
            checked.append(row)
            if not row['reproducible']:
                mismatched.append(row)
                print(json.dumps({'MISMATCH': row}, ensure_ascii=False), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, {
        'tolerance': TOLERANCE, 'videos_checked': len(checked),
        'mismatched': len(mismatched), 'skipped': len(skipped),
        'mismatches': mismatched, 'skipped_detail': skipped, 'all': checked,
        'purpose': 'Surface stored Sync records that cannot be reproduced from the frames, '
                   'boxes and audio saved beside them.',
        'read_only': 'No metrics file is rewritten. A mismatch is reported for judgement, '
                     'not silently corrected.',
        'reading': 'reproducible false means the stored number should not be reported without '
                   'investigation. It does not by itself say which value is right.'})
    print(json.dumps({'videos_checked': len(checked), 'mismatched': len(mismatched),
                      'skipped': len(skipped), 'out': str(out)}), flush=True)
    # A mismatch is a finding, not a crash: exit 0 so a batch keeps going.


if __name__ == '__main__':
    main()
