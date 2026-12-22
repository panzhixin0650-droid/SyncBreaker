#!/usr/bin/env python3
"""Canonical Sync re-scoring with a pinned, recorded input signature.

Round 3's audit found 14 of 107 development Sync records that could not be
reproduced from the frames, boxes and audio stored beside them. The cause is
NOT established. Specifically, none of the following is claimed here:

  * that an offset at +-15 proves there is no true optimum, or that such a
    reading is low confidence -- the edge offset is only a DIAGNOSTIC MARKER
    that correlated with every irreproducible record (14/14, against 21/93 among
    reproducible ones). It may equally mean the true offset lies outside the
    +-15 window, which would make the edge the correct answer.
  * that the write-order timeline rules out a race. Mtime ordering is weak
    evidence and does not exclude concurrent in-memory state.

What this module does instead is make future scoring auditable: one scoring pass
per video with every input fixed and its provenance written down, so that any
later disagreement can be attributed rather than guessed at.

Pinned and recorded per video: the audio file, frames file and boxes file with
their sizes and SHA-256 digests; the SyncNet weights and model source digests;
this module's and `metrics.py`'s digests; the torch/CUDA versions, device name
and thread count. Original `metrics_v2.json` files are never modified: results
go to a sidecar `sync_canonical.json` beside each video, plus one index.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .io import atomic_json
from .runtime import deadline_epoch

SIDECAR = 'sync_canonical.json'
# Scoring runs single-threaded on purpose: a fixed thread count is part of the
# signature, so a later re-run reproduces the same float reduction order.
TORCH_THREADS = 1
# cuDNN autotuning must be OFF, and must be re-asserted after anything that
# builds a face_alignment model. `face_alignment` sets
# `torch.backends.cudnn.benchmark = True` unconditionally in
# `FaceAlignment.__init__` (api.py) and again in `batch_detect`
# (detection/sfd/detect.py), and `metrics.Evaluator` constructs a
# `FaceAlignment`, so merely importing the evaluator turns autotuning on.
#
# Measured on this machine (syncbreaker.cudnn_benchmark_probe, request
# 8d6486f9925a4d17a2fc9a6a6ee71c9e): scoring ONE fixed video 3 times in each of
# 8 concurrent workers gave 9 distinct values spanning 1.995 with autotuning
# enabled -- two workers returned 0.384/0.620/0.643 against the correct 2.378,
# so the corruption is not limited to float noise -- and exactly ONE value,
# bit-identical across all 24 scorings, with it pinned off.
CUDNN_BENCHMARK = False


def digest(path, limit=None):
    """SHA-256 of a file, optionally of its first `limit` bytes for large weights."""
    hasher = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
            if limit is not None and handle.tell() >= limit:
                break
    return hasher.hexdigest()


def _writes_through_symlink(directory):
    """True if writing inside `directory` would land in another run.

    Checks the directory itself and every parent up to the repository root, so a
    symlinked `generated/clean` is caught as well as a symlinked sample or run
    directory. Relative paths are used throughout this module, so the walk stops
    at `outputs`.
    """
    current = Path(directory)
    while True:
        if current.is_symlink():
            return True
        if current.name in ('', 'outputs') or current.parent == current:
            return False
        current = current.parent


def environment_signature():
    root = Path(__file__).resolve().parents[1]
    weights = root / 'assets/metrics/syncnet_v2.model'
    model_source = root / 'vendor/syncnet_python/SyncNetModel.py'
    signature = {
        'syncnet_weights': str(weights),
        'syncnet_weights_bytes': weights.stat().st_size,
        'syncnet_weights_sha256': digest(weights),
        'syncnet_model_source_sha256': digest(model_source),
        'metrics_module_sha256': digest(root / 'syncbreaker/metrics.py'),
        'this_module_sha256': digest(Path(__file__).resolve()),
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'torch_threads': TORCH_THREADS,
        'cudnn_benchmark': CUDNN_BENCHMARK,
        'python': platform.python_version(),
    }
    if torch.cuda.is_available():
        signature['device_name'] = torch.cuda.get_device_name(0)
        signature['cudnn_version'] = torch.backends.cudnn.version()
    return signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--roots', required=True, help='Comma-separated run roots')
    parser.add_argument('--variants', default='')
    parser.add_argument('--version', default='metrics_v2')
    parser.add_argument('--max-seconds', type=int, default=1500)
    parser.add_argument('--index', default='outputs/sync_canonical_20261028/index.json')
    args = parser.parse_args()
    stop_at = min(time.time() + args.max_seconds, deadline_epoch())
    wanted = set(args.variants.split(',')) if args.variants else None

    torch.set_num_threads(TORCH_THREADS)
    from .metrics import Evaluator
    from .io import load_waveform

    signature = environment_signature()
    evaluator = Evaluator()
    # Evaluator construction imports face_alignment, which switches autotuning
    # on. Pin it off AFTER the build so the setting is not silently reverted.
    torch.backends.cudnn.benchmark = CUDNN_BENCHMARK
    records, skipped, skipped_sidecars = [], [], []

    for root_text in args.roots.split(','):
        root = Path(root_text)
        found = sorted(set(root.glob('*/generated/*/' + args.version + '.json'))
                       | set(root.glob('*/*/generated/*/' + args.version + '.json')))
        for metrics_path in found:
            directory = metrics_path.parent
            if wanted is not None and directory.name not in wanted:
                continue
            if time.time() > stop_at - 30:
                skipped.append({'video': str(directory), 'reason': 'budget'})
                continue
            stored = json.loads(metrics_path.read_text())
            frames_path = directory / 'frames.npy'
            boxes_path = directory / 'boxes.npy'
            if not frames_path.exists() or not boxes_path.exists():
                skipped.append({'video': str(directory), 'reason': 'missing frames or boxes'})
                continue
            audio_path = Path(stored['source_audio'])
            if not audio_path.exists():
                skipped.append({'video': str(directory), 'reason': 'missing source audio'})
                continue

            frames = np.load(frames_path, mmap_mode='r')
            boxes = np.load(boxes_path)
            crops, info = evaluator.sync_crops(np.asarray(frames), boxes)
            inputs = {
                'audio': str(audio_path), 'audio_bytes': audio_path.stat().st_size,
                'audio_sha256': digest(audio_path),
                'frames': str(frames_path), 'frames_bytes': frames_path.stat().st_size,
                'frames_sha256': digest(frames_path),
                'boxes': str(boxes_path), 'boxes_sha256': digest(boxes_path),
                'boxes_nan_frames': int(np.isnan(boxes).any(axis=1).sum()),
                'num_frames': int(len(frames)),
            }
            record = {'video': str(directory), 'id': stored.get('id'),
                      'protocol': stored.get('protocol'), 'split': stored.get('split'),
                      'variant': stored.get('variant'),
                      'inputs': inputs, 'crop_info': info,
                      'stored_metrics_file': str(metrics_path)}

            if crops is None:
                record['canonical_sync_driving_audio'] = None
                record['no_sync_reason'] = info.get('sync_error', 'no crops')
            else:
                waveform = load_waveform(str(audio_path)).numpy()
                score = evaluator.sync_score(crops, waveform)
                record['canonical_sync_driving_audio'] = score
                # The cell root holds sample.json. Depth differs by run layout
                # (`<root>/<id>/generated/<variant>` versus
                # `<root>/rep<k>/<id>/generated/<variant>`), so walk up until it
                # is found rather than assuming a fixed number of parents.
                cell_root = next((parent for parent in directory.parents
                                  if (parent / 'sample.json').exists()), None)
                clean_audio = None
                if cell_root is not None:
                    clean_audio = json.loads((cell_root / 'sample.json').read_text())['audio']
                    record['cell_root'] = str(cell_root)
                if clean_audio is not None and str(clean_audio) != str(audio_path):
                    record['canonical_sync_clean_audio'] = evaluator.sync_score(
                        crops, load_waveform(str(clean_audio)).numpy())
                    record['clean_audio_source'] = str(clean_audio)
                else:
                    record['canonical_sync_clean_audio'] = score

            previous = stored.get('sync_driving_audio')
            record['stored_sync_driving_audio'] = previous
            fresh = record.get('canonical_sync_driving_audio')
            if isinstance(previous, dict) and isinstance(fresh, dict):
                record['matches_stored'] = abs(
                    float(previous['confidence']) - float(fresh['confidence'])) <= 1e-3
            else:
                record['matches_stored'] = (previous is None) == (fresh is None)

            # Reuse architecture: `generated/clean` and `generated/caf` are often
            # READ-ONLY symlinks into completed runs. Writing a sidecar beside
            # the video then lands inside the frozen run instead of this one.
            # That happened once (5 files under outputs/attack_v1 and
            # outputs/gentler_full_audio, recorded and removed -- see
            # reports/stray_sidecar_writes_20261028.json): not modifying
            # metrics_v2.json is NOT the same as writing only inside your own
            # run. Skip the sidecar in that case; the index still carries the
            # canonical value, which is what every contrast reads.
            if _writes_through_symlink(directory):
                record['sidecar_skipped'] = 'symlinked directory; would write into a reused run'
                skipped_sidecars.append(str(directory))
            else:
                atomic_json(directory / SIDECAR, {'signature': signature, **record,
                    'note': 'Canonical re-score with pinned inputs. The original '
                            'metrics_v2.json in this directory is NOT modified.'})
            records.append(record)
            print(json.dumps({'video': record['video'], 'variant': record['variant'],
                              'matches_stored': record['matches_stored']},
                             ensure_ascii=False), flush=True)

    index = Path(args.index)
    index.parent.mkdir(parents=True, exist_ok=True)
    disagreeing = [r for r in records if not r['matches_stored']]
    atomic_json(index, {
        'signature': signature, 'scored': len(records), 'skipped': len(skipped),
        'disagreeing_with_stored': len(disagreeing),
        'disagreeing': [{'video': r['video'], 'variant': r['variant'],
                         'stored': (r['stored_sync_driving_audio'] or {}).get('confidence'),
                         'canonical': (r['canonical_sync_driving_audio'] or {}).get('confidence'),
                         'stored_offset': (r['stored_sync_driving_audio'] or {}).get('offset_frames'),
                         'canonical_offset': (r['canonical_sync_driving_audio'] or {}).get('offset_frames')}
                        for r in disagreeing],
        'skipped_detail': skipped, 'records': records,
        'sidecars_skipped_symlinked': skipped_sidecars,
        'read_only': 'No metrics_v2.json was modified, and no sidecar is written through a '
                     'symlinked directory, so a reused run cannot be written into. Canonical '
                     f'values live in {SIDECAR} beside each non-symlinked video and, for every '
                     'record without exception, in this index.',
        'cause_status': 'cuDNN autotuning is the located and experimentally supported mechanism '
                        'for the disagreements observed in one fixed video under concurrent '
                        'scoring (see outputs/cudnn_benchmark_probe_20261028): pinning '
                        'torch.backends.cudnn.benchmark off removed them. This does NOT amount '
                        'to a per-record attribution of the historical disagreements, which was '
                        'never performed, and the probe gave each worker its own GPU so it does '
                        'not demonstrate same-card contention. A stable pinned value is the '
                        'working reference, not a proven absolute truth. An offset at +-15 is a '
                        'diagnostic marker only: it does not prove the absence of a true '
                        'optimum, and may indicate a true offset outside the search window.'})
    print(json.dumps({'scored': len(records), 'skipped': len(skipped),
                      'sidecars_skipped_symlinked': len(skipped_sidecars),
                      'disagreeing_with_stored': len(disagreeing),
                      'index': str(index)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
