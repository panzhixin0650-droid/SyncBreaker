"""MIS with native portrait preprocessing refreshed before each original update.

Reuse run_mis unchanged for Eq8--14, two differentiable VAE/reference paths,
four sampled intervals and100 updates. The native uint8 detector/recognizer and
mask construction are discrete conditions; refresh their forward values while
keeping them detached, as in the public inference preprocessing. This differs
from R29's continuous identity gradient with fixed clean alignment and masks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

from .attacks import _save_state, run_mis
from .io import atomic_json, atomic_torch_save, load_image, load_waveform, log_record, save_image
from .runtime import deadline_epoch


def run(victim, image, waveform, face, directory, seed, stop):
    config = dict(victim.config)
    if (config.get('image_condition_update') != 'native_each_step'
            or config['iterations'] != 100 or config['image_loss'] != 'epsilon'
            or config.get('image_attack_cfg', 1.) != 1.
            or config.get('image_random_start_fraction', 0.) != 0.):
        raise ValueError('Use only the independent original-formula native-condition trial')
    target = Path(directory) / 'mis'
    target.mkdir(parents=True, exist_ok=True)
    checkpoint = target / 'checkpoint.pt'
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['config'] != config or saved['kind'] != 'mis':
            raise ValueError('The native-condition checkpoint has a different configuration')
        next_step = int(saved['step'])
        del saved
    else:
        initial = image.to(victim.device, dtype=torch.float32).reshape(1, 3, 512, 512)
        _save_state(checkpoint, initial, 0, torch.Generator(device='cpu').manual_seed(seed), config, 'mis')
        next_step = 0

    original_prepare = victim.prepare_condition
    original_encode = victim.encode_image
    shared = {}

    def prepare_initial(current_face, frames, cfg=False):
        condition = original_prepare(current_face, frames, cfg)
        shared.update(condition=condition, frames=frames, cfg=cfg)
        return condition

    def encode_current(adversarial):
        nonlocal next_step
        if 'condition' not in shared or not adversarial.requires_grad or next_step >= 100:
            raise RuntimeError('Expected exactly one current-portrait encoding per original MIS update')
        folder = target / 'current_conditions' / f'step_{next_step:03d}'
        folder.mkdir(parents=True, exist_ok=True)
        portrait = folder / 'portrait.png'
        started = time.time()
        try:
            with torch.no_grad():
                save_image(portrait, adversarial)
                current = victim.preprocess_image(portrait, folder / 'native_cache')
                condition = original_prepare(current, shared['frames'], shared['cfg'])
                # run_mis retains this same dictionary for reference/denoising.
                # Refresh it before constructing either differentiable path.
                shared['condition'].clear()
                shared['condition'].update(condition)
                embedding = current['face_emb'].float().reshape(1, -1)
                original_embedding = face['face_emb'].float().reshape(1, -1)
                record = {'iteration': next_step + 1, 'portrait': str(portrait),
                          'portrait_sha256': hashlib.sha256(portrait.read_bytes()).hexdigest(),
                          'native_cache': str(folder / 'native_cache'),
                          'identity_norm': float(embedding.norm()),
                          'identity_cosine_to_clean': float(F.cosine_similarity(embedding, original_embedding)),
                          'face_region_mae_to_clean': float((current['face_region'].float()
                                                             - face['face_region'].float()).abs().mean()),
                          'mask_mae_to_clean': {key: [float((a.float() - b.float()).abs().mean())
                                                      for a, b in zip(current[key], face[key])]
                                                for key in ('full_mask', 'face_mask', 'lip_mask')},
                          'seconds': time.time() - started,
                          'differentiation': 'Native detector/recognizer/masks detached; original VAE '
                                             'and reference-UNet image gradients retained.',
                          'optimization_rng_consumed': False}
                fallback = folder / 'native_cache' / 'portrait_landmark_fallback.json'
                if fallback.exists():
                    record['landmark_fallback'] = json.loads(fallback.read_text())
                atomic_json(folder / 'specification.json', record)
                if next_step % 10 == 0 or next_step == 99:
                    atomic_torch_save(folder / 'condition.pt', {key: value for key, value in current.items()
                                                               if key != 'image'})
                log_record(target / 'conditioning.jsonl', record)
        except Exception as error:
            atomic_json(folder / 'error.json', {'iteration': next_step + 1, 'error': repr(error),
                        'traceback': traceback.format_exc(), 'epoch': time.time(),
                        'note': 'No replacement by the clean condition. Keep the last original PGD checkpoint.'})
            raise
        next_step += 1
        return original_encode(adversarial)

    victim.prepare_condition = prepare_initial
    victim.encode_image = encode_current
    try:
        result = run_mis(victim, image, waveform, face, directory, seed, stop)
    finally:
        victim.prepare_condition = original_prepare
        victim.encode_image = original_encode
    if next_step != result['step']:
        raise RuntimeError('The native-condition counter disagrees with the saved PGD step')
    result.update(image_condition_update=config['image_condition_update'],
                  condition_records=str(target / 'conditioning.jsonl'),
                  note='Original run_mis updates with native current-portrait discrete conditions. '
                       'No new objective, identity gradient, change to masks at inference, or model training.')
    atomic_json(target / 'status.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--max-seconds', type=int, default=650)
    args = parser.parse_args()
    stop = min(time.time() + args.max_seconds, deadline_epoch())
    config = json.loads(Path(args.config).read_text())
    samples = [row for row in json.loads(Path('data/manifest.json').read_text())
               if row['id'] in args.ids.split(',')]
    if len(samples) != 1 or samples[0]['split'] != 'dev':
        raise ValueError('This unpromoted choice is limited to one original development input per worker')
    sample = samples[0]
    directory = Path('outputs') / config['name'] / sample['id']
    status = directory / 'mis' / 'status.json'
    if status.exists() and json.loads(status.read_text()).get('complete'):
        return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from .victim import HalloVictim
    victim = HalloVictim(config)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    seed = config['seed'] + sum((i + 1) * ord(char) for i, char in enumerate(sample['id']))
    result = run(victim, load_image(sample['image']), load_waveform(sample['audio']), face,
                 directory, seed, stop)
    print(json.dumps({'id': sample['id'], 'step': result['step'], 'complete': result['complete'],
                      'checkpoint': result['checkpoint']}), flush=True)


if __name__ == '__main__':
    main()
