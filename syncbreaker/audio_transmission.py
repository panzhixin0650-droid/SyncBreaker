#!/usr/bin/env python3
"""Benign audio transmission: does CAF protection survive ordinary MP3 delivery?

The paper evaluates audio robustness only against ADVERSARIAL purification
(spectral gating, spectral subtraction, WavePurifier, DiffWave). Verified on
disk: no codec or resampling condition exists in any run, so this is a new
condition rather than a renamed JPEG/purifier experiment.

The scenario is deliberately mundane and not an attack: a protected portrait and
its protected audio get posted somewhere, and the platform transcodes the audio
to MP3. Nobody is trying to remove the protection -- this is what normal
delivery does to a waveform. The question is whether the protection still works
afterwards.

Design, fixed in advance:

  * One scenario only: WAV 16 kHz mono -> MP3 128 kbps CBR -> decode -> 16 kHz
    mono float WAV, through ffmpeg, then trimmed/padded back to the original
    length so downstream framing is identical.
  * Both arms get the SAME treatment. The clean audio is transcoded too, so the
    comparison isolates the codec's effect on the protection rather than the
    codec's effect on the audio. Without the clean-transcoded arm a degradation
    could not be attributed.
  * Protection budgets are unchanged: the CAF audio being transcoded was
    optimized under the paper's relative peak budget, and CAF is reused
    read-only -- this module never re-optimizes anything.

Reported per condition: input audio quality (SNR, PESQ, relative peak), the
generated video's effect metrics, and effective coverage (face detection,
landmark, SyncNet availability) so a missing SyncNet score is never read as a
zero. Establishing whether the problem exists comes first; no improvement is
attempted here and no bonus-point claim follows from it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .io import atomic_json
from .runtime import deadline_epoch

SAMPLE_RATE = 16000
# Fixed, ordinary delivery settings, each chosen before looking at any result and
# not tuned against the protection. They degrade audio by different mechanisms,
# so they are separate scenarios rather than variations of one.
SCENARIOS = {
    # Perceptual coding: discards detail the ear is least sensitive to.
    'mp3_128k': {'name': 'mp3_128k', 'codec': 'libmp3lame', 'bitrate': '128k',
                 'container': 'mp3', 'kind': 'perceptual_codec',
                 'description': 'WAV 16 kHz mono -> MP3 128 kbps CBR -> decode -> WAV 16 kHz mono'},
    # Bandwidth reduction: the standard telephony path. Everything above 4 kHz
    # is gone, which is a different loss than perceptual coding and is not
    # recoverable by upsampling back to 16 kHz.
    'resample_8k': {'name': 'resample_8k', 'codec': 'pcm_s16le', 'bitrate': None,
                    'container': 'wav', 'kind': 'bandwidth_reduction',
                    'intermediate_rate': 8000,
                    'description': 'WAV 16 kHz mono -> 8 kHz PCM -> back to 16 kHz mono'},
}
SCENARIO = SCENARIOS['mp3_128k']


def transcode(source, destination, scenario=SCENARIO):
    """Round-trip one waveform through a delivery scenario, preserving length.

    Both scenarios return to 16 kHz mono float so downstream framing, window
    sampling and metric alignment are identical across conditions.
    """
    original, rate = sf.read(str(source), dtype='float32', always_2d=False)
    if rate != SAMPLE_RATE:
        raise ValueError(f'Expected {SAMPLE_RATE} Hz input, got {rate}')
    intermediate_rate = scenario.get('intermediate_rate', SAMPLE_RATE)
    encode = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(source),
              '-ac', '1', '-ar', str(intermediate_rate), '-c:a', scenario['codec']]
    if scenario.get('bitrate'):
        encode += ['-b:a', scenario['bitrate']]
    with tempfile.TemporaryDirectory() as workspace:
        encoded = Path(workspace) / f'audio.{scenario["container"]}'
        decoded = Path(workspace) / 'decoded.wav'
        for command in (
            encode + [str(encoded)],
            ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(encoded),
             '-ac', '1', '-ar', str(SAMPLE_RATE), '-c:a', 'pcm_f32le', str(decoded)],
        ):
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f'ffmpeg failed: {" ".join(command)}\n{result.stderr[-800:]}')
        processed, out_rate = sf.read(str(decoded), dtype='float32', always_2d=False)
    if out_rate != SAMPLE_RATE:
        raise ValueError(f'Decoded rate {out_rate} != {SAMPLE_RATE}')
    # Codecs pad/delay; restore the exact original length so that frame counts,
    # window sampling and metric alignment stay identical across conditions.
    encoded_length = len(processed)
    if encoded_length >= len(original):
        processed = processed[:len(original)]
    else:
        processed = np.pad(processed, (0, len(original) - encoded_length))
    sf.write(str(destination), processed, SAMPLE_RATE, subtype='FLOAT')
    reference_peak = float(np.abs(original).max())
    difference = processed - original
    noise = float(np.square(difference).mean())
    return {'scenario': scenario['name'], 'description': scenario['description'],
            'kind': scenario.get('kind'), 'intermediate_rate': intermediate_rate,
            'source': str(source), 'output': str(destination),
            'samples': int(len(original)), 'decoded_samples_before_trim': int(encoded_length),
            'codec_delay_samples': int(encoded_length - len(original)),
            'snr_db': float(10 * np.log10(np.square(original).mean() / noise)) if noise > 0 else None,
            'linf_vs_source': float(np.abs(difference).max()),
            'peak_relative_db': float(20 * np.log10(np.abs(difference).max() / reference_peak))
                                if reference_peak > 0 and np.abs(difference).max() > 0 else None,
            'source_peak': reference_peak,
            'output_peak': float(np.abs(processed).max())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', default='data/devdiag_paired_mis_20261028_plan.json')
    parser.add_argument('--ids', required=True)
    parser.add_argument('--replicate', type=int, default=0)
    parser.add_argument('--max-seconds', type=int, default=900)
    parser.add_argument('--out', default='outputs/audio_transmission_20261028')
    parser.add_argument('--scenario', default='mp3_128k', choices=sorted(SCENARIOS),
                        help='Which fixed delivery scenario to apply')
    parser.add_argument('--prepare-only', action='store_true',
                        help='Transcode and report audio quality without generating video')
    args = parser.parse_args()
    stop_at = min(time.time() + args.max_seconds, deadline_epoch())
    scenario = SCENARIOS[args.scenario]

    plan = json.loads(Path(args.plan).read_text())
    entry = plan['replicate_configs'][str(args.replicate)]
    config_path = Path(entry['config'])
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != entry['config_sha256']:
        raise ValueError(f'{config_path} changed after the plan was written')
    config = json.loads(config_path.read_text())

    samples = [s for s in json.loads(Path(plan['manifest']).read_text())
               if s['id'] in args.ids.split(',')]
    if len(samples) != 1:
        raise ValueError('One development input per invocation')
    sample = samples[0]
    if sample['split'] != 'dev' or sample['id'] not in plan['dev_ids']:
        raise ValueError('Development inputs only through this entry')

    source_run = Path('outputs') / entry['run_name'] / sample['id']
    protected_audio = source_run / 'caf' / 'audio.wav'
    caf_status = source_run / 'caf' / 'status.json'
    if not protected_audio.exists() or not caf_status.exists():
        raise ValueError(f'Missing reused CAF audio: {protected_audio}')
    status = json.loads(caf_status.read_text())
    if not status.get('complete') or status.get('step') != 100:
        raise ValueError('Reused CAF must be a completed 100-step input')

    root = Path(args.out) / f'rep{args.replicate}' / sample['id']
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'sample.json', sample)

    # `syncbreaker.evaluate` needs generated/clean in this root: it is the pixel
    # and geometry reference, and without it the evaluator skips the sample
    # entirely (evaluate.py:89 `continue`), yielding no metrics at all. Link the
    # already-completed clean video from the round-1 run read-only. Its caches
    # are verified present so the evaluator never writes through the symlink
    # into that run.
    clean_source = (source_run / 'generated' / 'clean').resolve()
    required = ('status.json', 'frames.npy', 'boxes.npy', 'landmarks.npy')
    missing = [name for name in required if not (clean_source / name).exists()]
    if missing:
        raise ValueError(f'Reused clean reference {clean_source} lacks {missing}; '
                         f'evaluating here would write through the symlink into that run')
    link = root / 'generated' / 'clean'
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() != clean_source:
            raise ValueError(f'Conflicting clean reference already linked at {link}')
    elif link.exists():
        raise ValueError(f'Refusing to replace an existing result: {link}')
    else:
        link.symlink_to(clean_source, target_is_directory=True)

    # Transcode both arms identically.
    transcoded = {}
    for arm, source in (('clean', Path(sample['audio'])), ('caf', protected_audio)):
        directory = root / f'{scenario["name"]}_{arm}'
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / 'audio.wav'
        if destination.exists() and (directory / 'transcode.json').exists():
            transcoded[arm] = json.loads((directory / 'transcode.json').read_text())
            continue
        record = transcode(source, destination, scenario)
        record['arm'] = arm
        atomic_json(directory / 'transcode.json', record)
        transcoded[arm] = record

    summary = {'sample_id': sample['id'], 'protocol': sample['protocol'],
               'split': sample['split'], 'replicate': args.replicate,
               'scenario': scenario, 'source_run': str(source_run),
               'reused_caf_step': status.get('step'),
               'transcode': transcoded,
               'rule': 'Benign delivery condition, not an attack and not a purifier. '
                       'Both arms receive identical treatment. CAF is reused read-only; '
                       'nothing is re-optimized here.',
               'not_a_conclusion': 'Audio quality numbers alone do not show whether protection '
                                   'survived; the generated-video metrics and coverage decide. '
                                   'No bonus-point claim follows from this file.'}
    atomic_json(root / f'transmission_{scenario["name"]}.json', summary)

    if args.prepare_only:
        print(json.dumps({'sample_id': sample['id'], 'prepared': list(transcoded),
                          'snr_db': {k: v['snr_db'] for k, v in transcoded.items()},
                          'peak_relative_db': {k: v['peak_relative_db']
                                               for k, v in transcoded.items()}}), flush=True)
        return

    # Generate the two videos: the protected image with transcoded clean audio,
    # and the protected image with transcoded protected audio, plus the clean
    # image under transcoded clean audio as the quality reference.
    from .victim import HalloVictim
    from .io import load_image, load_waveform, save_video_outputs

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    victim = HalloVictim(config)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)

    # The 2x2 this completes. The two un-transcoded cells already exist in the
    # round-1 run and are reused read-only, so only the two transcoded cells are
    # generated here:
    #
    #                        original audio        MP3 round-trip
    #   clean audio     generated/clean (reuse)   mp3_128k_clean  (new)
    #   CAF audio       generated/caf   (reuse)   mp3_128k_caf    (new)
    #
    # The portrait is the clean image in all four cells, so the only variable is
    # the audio: protection present or not, transcoded or not. That isolates the
    # codec's effect on the CAF protection from its effect on audio in general.
    variants = {f'{scenario["name"]}_clean': root / f'{scenario["name"]}_clean' / 'audio.wav',
                f'{scenario["name"]}_caf': root / f'{scenario["name"]}_caf' / 'audio.wav'}
    produced = []
    for variant, audio_path in variants.items():
        generated = root / 'generated' / variant
        if (generated / 'status.json').exists():
            produced.append({'variant': variant, 'already_complete': True})
            continue
        if time.time() > stop_at - max(95, sample['frames'] + 15):
            produced.append({'variant': variant, 'skipped': 'budget'})
            continue
        started = time.time()
        frames = victim.generate(load_image(sample['image']), load_waveform(str(audio_path)),
                                 face, sample['frames'], lambda *a: None)
        record = save_video_outputs(generated, frames, str(audio_path))
        record.update(variant=variant, source_image=sample['image'],
                      source_audio=str(audio_path), seconds=time.time() - started,
                      generation_seed=victim.config['generation_seed'])
        atomic_json(generated / 'status.json', record)
        produced.append({'variant': variant, 'seconds': round(time.time() - started, 1)})
    print(json.dumps({'sample_id': sample['id'], 'replicate': args.replicate,
                      'produced': produced}), flush=True)


if __name__ == '__main__':
    main()
