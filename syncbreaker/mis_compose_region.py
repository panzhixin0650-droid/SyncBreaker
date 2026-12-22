"""mis_shaped8: deterministic region-wise composition of two FINISHED perturbations.

Takes this input's completed mis_shaped4 and mis_shaped7 100-step checkpoints and
writes one new protected image per input:

    inside  face_region  -> shaped4's pixel
    outside face_region  -> shaped7's pixel

No optimization, no PGD, no model forward. This is 8 deterministic transforms and
ZERO new 100-step trajectories; the reused 100-step work is named as reused.

The hypothesis, stated as a hypothesis. shaped4 holds the best CelebA joint Sync
of any arm (0.861178) and shaped7 holds the best CelebA joint FID (249.629716,
above the paper arm). The two differ ONLY in the outside-region step floor, yet
the 100-step trajectory is nonlinear, so their final perturbations differ INSIDE
the region as well (measured: max |shaped4 - shaped7| inside = 0.1255 = 2*epsilon
on every input). Fixing the final inside-region source to shaped4 while keeping
shaped7 outside is a testable attempt to keep more of shaped4's Sync at
shaped7's FID.

What this does NOT claim:
  * that Sync or FID will interpolate between the parents -- a downstream
    nonlinear generator has no such guarantee, and shaped5 already showed a
    composition landing OUTSIDE both parents' range;
  * that face_region is what the Sync scorer reads. It is the preprocessor's
    mask; sync_crops crops to the detected box at scale 0.40, which extends past
    it. "Outside the region" is neither the background nor a Sync-blind set;
  * that a per-pixel copy of two converged endpoints is equivalent to optimizing
    under this composition. It is not; this is a post-hoc transform and is
    labelled as one.

Budget: a per-pixel selection between two perturbations that each satisfy
|delta| <= epsilon and x in [0,1] satisfies both pointwise, so no projection is
strictly needed. The 16/255 projection and the [0,1] clamp are applied anyway as
a guard, and the realised L_inf is asserted.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from syncbreaker.io import atomic_json, save_image

EPSILON = 16.0 / 255.0


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_endpoint(root, kind):
    """The final image of a finished 100-step arm, with its identity."""
    path = Path(root) / kind / 'checkpoint.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    step = int(state['step'])
    if step != 100:
        raise ValueError(f'{path} is at step {step}, not a finished 100-step arm')
    shaped = (state['config'].get('shaped_step') or {})
    condition = state['config'].get('condition_audio')
    mode = condition.get('mode') if isinstance(condition, dict) else condition
    return state['value'].reshape(1, 3, 512, 512).float(), {
        'kind': kind, 'checkpoint': str(path), 'checkpoint_sha256': sha256_of(path),
        'step': step, 'quantile': shaped.get('quantile'), 'floor': shaped.get('floor'),
        'gain': shaped.get('gain'), 'floor_outside_region': shaped.get('floor_outside_region'),
        'condition_audio_mode': mode}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='data/expansion_manifests/exp1.json')
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--kind', default='mis_shaped8')
    parser.add_argument('--inside-from', default='mis_shaped4')
    parser.add_argument('--outside-from', default='mis_shaped7')
    parser.add_argument('--max-seconds', type=int, default=600)
    args = parser.parse_args()

    rows = json.loads(Path(args.manifest).read_text())
    if isinstance(rows, dict):
        rows = rows['samples']
    wanted = args.ids.split(',')
    config = json.loads(Path(args.config).read_text())
    started = time.time()
    written = []

    for sample in [s for s in rows if s['id'] in wanted]:
        root = Path('outputs') / config['name'] / sample['id']
        directory = root / args.kind
        directory.mkdir(parents=True, exist_ok=True)

        face = torch.load(sample['face'], map_location='cpu', weights_only=True)
        original = face['image'].reshape(1, 3, 512, 512).float()
        region = face['face_region'].reshape(1, 3, 512, 512).float()
        # The mask is binary on every input here (unique values {0,1}), so this is
        # a region-wise SELECTION. The convex form below is used anyway so a soft
        # mask would compose per pixel instead of being thresholded away, and the
        # existing mask is used as-is -- no boundary adjustment, no weight sweep.
        soft = bool(len(torch.unique(region)) > 2)
        weight = region.clamp(0, 1)

        inside_image, inside_meta = load_endpoint(root, args.inside_from)
        outside_image, outside_meta = load_endpoint(root, args.outside_from)
        for meta in (inside_meta, outside_meta):
            if meta['condition_audio_mode'] != 'caf':
                raise ValueError(f"{meta['kind']} was not CAF-conditioned: "
                                 f"{meta['condition_audio_mode']}")

        composed = weight * inside_image + (1.0 - weight) * outside_image
        # Guard, not a correction: each parent is already inside the ball and the
        # pixel range, so a per-pixel mix of them is too.
        composed = torch.maximum(torch.minimum(composed, original + EPSILON),
                                 original - EPSILON).clamp(0, 1)
        delta = composed - original
        linf = float(delta.abs().max())
        if linf > EPSILON + 1e-6:
            raise AssertionError('Composed image violates the image L_inf budget')

        inside = weight > 0.5
        record = {
            'kind': args.kind, 'id': sample['id'], 'step': 100,
            'complete': True,
            'image': str(directory / 'image.png'),
            'composition': {
                'rule': 'x = w * inside_source + (1 - w) * outside_source, w = face_region, '
                        'then projected onto [original +- epsilon] and clamped to [0,1]',
                'inside_source': inside_meta, 'outside_source': outside_meta,
                'mask': {'from': sample['face'], 'sha256': sha256_of(sample['face']),
                         'soft_valued': soft,
                         'fraction_inside': float(inside.float().mean()),
                         'note': 'The input\'s own preprocessed face_region, used as-is. No '
                                 'boundary adjustment and no weight sweep.'},
            },
            'steps_accounting': {
                'new_100_step_trajectories': 0,
                'reused_100_step_trajectories': 2,
                'deterministic_transforms': 1,
                'model_forward_calls': 0,
                'honest_label': 'Reuses two finished 100-step optimizations and applies one '
                                'deterministic per-pixel transform. NOT a new PGD run and not '
                                'counted as new 100-step work.',
            },
            'budget': {
                'image_linf': linf, 'image_linf_over_epsilon': linf / EPSILON,
                'image_rmse': float(delta.square().mean().sqrt()),
                'image_rmse_over_epsilon': float(delta.square().mean().sqrt()) / EPSILON,
                'epsilon': EPSILON, 'epsilon_raised': False,
                'pixel_range_valid': bool((composed >= 0).all() and (composed <= 1).all()),
                'no_projection_needed': 'A per-pixel mix of two in-budget perturbations is in '
                                        'budget pointwise; the projection is a guard.',
            },
            'differs_from_parents': {
                'max_abs_vs_inside_source': float((composed - inside_image).abs().max()),
                'max_abs_vs_outside_source': float((composed - outside_image).abs().max()),
                'max_abs_between_parents_inside_region': float(
                    (inside_image - outside_image)[inside].abs().max()),
                'reading': 'The third value is the point: the two parents differ INSIDE the '
                           'region too, because the 100-step trajectory is nonlinear. That is '
                           'what makes fixing the inside source a real change rather than a '
                           'no-op.',
            },
            'audio_and_generation_unchanged': {
                'audio': 'The CAF arm is reused untouched; audio relative peak stays <= -30 dB.',
                'generation': 'Same generation config as every other arm in this output root.',
            },
            'extension_disclosure': 'A post-hoc deterministic composition of two algorithm '
                                    'extensions. Not in the paper, never merged with the paper '
                                    'arm into one table, and not equivalent to optimizing under '
                                    'this composition.',
            'not_a_conclusion': 'A written image is not an effect. The canonical Sync and the '
                                'same-batch FID decide whether this kept any of shaped4\'s '
                                'protection at shaped7\'s FID.',
            'seconds': time.time() - started,
        }
        save_image(directory / 'image.png', composed)
        record['image_sha256'] = sha256_of(directory / 'image.png')
        atomic_json(directory / 'status.json', record)
        written.append(record)
        print(json.dumps({'id': sample['id'], 'linf_over_epsilon': record['budget']['image_linf_over_epsilon'],
                          'rmse_over_epsilon': record['budget']['image_rmse_over_epsilon'],
                          'fraction_inside': record['composition']['mask']['fraction_inside']},
                         ensure_ascii=False), flush=True)
        if time.time() - started > args.max_seconds:
            print(json.dumps({'event': 'time_budget_reached', 'written': len(written)}), flush=True)
            break

    print(json.dumps({'event': 'done', 'written': len(written)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
