"""One disclosed choice of injection location inside each CAF layer/branch.

Only the selected spatial-variance terms change. All selected layer aliases
still execute the same attention forward as the original collector, including
the modules whose variance terms are not included in this development loss.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from .attention import AttentionCollector, install_caf_processors
from .attacks import run_caf
from .io import atomic_json, load_image, load_waveform
from .runtime import deadline_epoch
from .victim import HalloVictim


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class InjectionCollector(AttentionCollector):
    def __init__(self, units, choice):
        super().__init__(response='probabilities')
        if choice not in ('first', 'last'):
            raise ValueError('Choose the first or last real audio injection')
        grouped = {}
        for unit in units:
            parts = unit['name'].split('.')
            index = int(parts[parts.index('audio_modules') + 1])
            grouped.setdefault(unit['alias'], []).append((index, unit['name']))
        self.selected_by_alias = {}
        for alias, records in grouped.items():
            index = (min if choice == 'first' else max)(record[0] for record in records)
            self.selected_by_alias[alias] = sorted(name for i, name in records if i == index)
        self.selected_names = {name for names in self.selected_by_alias.values() for name in names}

    def record(self, name, alias, value):
        # Keep wanted()/the forward unchanged for every original target alias.
        # This only selects S within an alias before the Eq18 equal-unit mean.
        if name in self.selected_names:
            super().record(name, alias, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--max-seconds', type=int, default=650)
    args = parser.parse_args()
    if not 60 <= args.max_seconds <= 1700:
        raise ValueError('Use a bounded GPU request')
    stop = min(time.time() + args.max_seconds, deadline_epoch())
    config = read(args.config)
    source = Path('configs/gentler_full_audio.json')
    base = read(source)
    choice = config.get('audio_injection_selection')
    if choice not in ('first', 'last') or config != dict(
            base, name=config['name'], audio_injection_selection=choice):
        raise ValueError('Only the within-layer injection choice may change')
    plan = read('data/injection_caf_refinement_plan.json')
    cases = [case for case in plan['cases'] if case['name'] == config['name']]
    if (len(cases) != 1 or cases[0]['source_sha256'] != digest(source)
            or cases[0]['attack_module'] != 'syncbreaker.caf_injection'
            or Path(cases[0]['config']).resolve() != Path(args.config).resolve()):
        raise ValueError('The frozen development source changed')
    samples = [row for row in read('data/manifest.json') if row['id'] in args.ids.split(',')]
    if len(samples) != 1 or samples[0]['split'] != 'dev' or samples[0]['id'] not in plan['dev_ids']:
        raise ValueError('Use one original development pair per worker')
    sample = samples[0]
    directory = Path('outputs') / config['name'] / sample['id']
    status_path = directory / 'caf/status.json'
    if status_path.exists() and read(status_path).get('complete'):
        print(json.dumps({'id': sample['id'], 'event': 'already_complete'}), flush=True)
        return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    victim = HalloVictim(config)
    original_units = list(victim.attention_units)
    victim.collector = InjectionCollector(original_units, choice)
    victim.attention_units = install_caf_processors(victim.net.denoising_unet, victim.collector)
    if victim.attention_units != original_units:
        raise ValueError('The victim injection map must remain unchanged')
    selected = victim.collector.selected_by_alias
    if any(alias not in selected for targets in config['audio_targets'] for alias in targets):
        raise ValueError('Every original stage target needs an actual injection')
    specification = {'id': sample['id'], 'config': config, 'choice': choice,
                     'all_units': original_units, 'selected_units_by_alias': selected,
                     'source_config': str(source), 'source_sha256': digest(source),
                     'note': 'Only the spatial-variance terms of the first/last audio_modules '
                             'location within each original layer/branch alias enter Eq18. '
                             'The forward for all original target aliases is unchanged. '
                             'Keep equal weight per alias, original stage sets,100PGD updates and input budget.'}
    path = directory / 'caf/injection_specification.json'
    if path.exists() and read(path) != specification:
        raise ValueError('Do not change an existing optimizer injection map')
    if not path.exists():
        atomic_json(path, specification)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    seed = config['seed'] + sum((i + 1) * ord(c) for i, c in enumerate(sample['id'])) + 1000000
    result = run_caf(victim, load_image(sample['image']), load_waveform(sample['audio']),
                     face, directory, seed, stop)
    result.update(injection_specification=str(path), injection_selection=choice)
    atomic_json(status_path, result)
    print(json.dumps({'id': sample['id'], 'step': result['step'], 'complete': result['complete'],
                      'checkpoint': result['checkpoint'], 'injection_selection': choice}), flush=True)


if __name__ == '__main__':
    main()
