"""Development MIS with clean-input coefficients fixed for all100 PGD steps."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from .attacks import run_mis
from .io import atomic_json, load_image, load_waveform
from .runtime import deadline_epoch
from .victim import HalloVictim


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--max-seconds', type=int, default=700)
    args = parser.parse_args()
    if not 60 <= args.max_seconds <= 1700:
        raise ValueError('Keep optimization in the bounded GPU request')
    stop = min(time.time() + args.max_seconds, deadline_epoch())
    config = read(args.config)
    source = Path('configs/gentler_full_audio.json')
    base = read(source)
    if config != dict(base, name=config['name'], image_weight_rule='clean_l1_per_input',
                      image_weight_gradient_mode='post_backward'):
        raise ValueError('Keep the original MIS objective and all other settings')
    plan = read('data/sample_weights_refinement_plan.json')
    cases = [case for case in plan['cases'] if case['name'] == config['name']]
    if (len(cases) != 1 or cases[0]['attack_module'] != 'syncbreaker.mis_sample_weights'
            or cases[0]['source_sha256'] != digest(source)
            or Path(cases[0]['config']).resolve() != Path(args.config).resolve()
            or plan['selection_report_sha256'] != digest(plan['selection_report'])):
        raise ValueError('The frozen coefficient plan changed')
    samples = [row for row in read('data/manifest.json') if row['id'] in args.ids.split(',')]
    if len(samples) != 1 or samples[0]['split'] != 'dev' or samples[0]['id'] not in plan['dev_ids']:
        raise ValueError('Only one original development pair per worker')
    sample = samples[0]
    report = read(plan['selection_report'])
    if (report['manifest_sha256'] != digest('data/manifest.json')
            or report['source_sha256'] != digest(source)):
        raise ValueError('The coefficient evidence no longer matches the inputs')
    choice = [row for row in report['rows'] if row['id'] == sample['id']]
    if len(choice) != 1 or any(row['sha256'] != digest(row['path']) for row in choice[0]['source_records']):
        raise ValueError('Unexpected clean-input gradient evidence')
    weights = choice[0]['weights']
    if len(weights) != 4 or min(weights) <= 0 or abs(sum(weights) - 1) > 1e-8:
        raise ValueError('Keep four positive normalized coefficients')
    actual = dict(config, image_interval_weights=weights)
    directory = Path('outputs') / config['name'] / sample['id']
    specification_path = directory / 'mis/sample_weight_specification.json'
    specification = {'id': sample['id'], 'config': actual, 'configuration_template': config,
                     'selection_report': plan['selection_report'],
                     'selection_report_sha256': plan['selection_report_sha256'],
                     'choice': choice[0], 'rule': report['rule'],
                     'note': 'These positive coefficients remain constant in all100 updates. '
                             'Reuse clean probes only; the gradient of Eq13 does not differentiate through this initialization rule.'}
    if specification_path.exists() and read(specification_path) != specification:
        raise ValueError('Do not replace the coefficients of an existing optimizer state')
    if not specification_path.exists():
        atomic_json(specification_path, specification)
    status_path = directory / 'mis/status.json'
    if status_path.exists() and read(status_path).get('complete'):
        print(json.dumps({'id': sample['id'], 'event': 'already_complete'}), flush=True)
        return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    victim = HalloVictim(actual)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    seed = config['seed'] + sum((index + 1) * ord(char) for index, char in enumerate(sample['id']))
    result = run_mis(victim, load_image(sample['image']), load_waveform(sample['audio']),
                     face, directory, seed, stop)
    result.update(image_interval_weights=weights, weight_specification=str(specification_path))
    atomic_json(status_path, result)
    print(json.dumps({'id': sample['id'], 'step': result['step'], 'complete': result['complete'],
                      'checkpoint': result['checkpoint'], 'weights': weights}), flush=True)


if __name__ == '__main__':
    main()
