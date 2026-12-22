"""Development-only arithmetic choices for the unchanged MIS PGD objective.

The network dtype/TF32 flags apply only in this optimizer process. Generation
uses the ordinary CLI and the original frozen inference arithmetic. The same
run_mis implementation retains both portrait-gradient paths, all four
intervals,100 updates, noise RNG sequence and input budget.
"""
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


def frozen(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'Preserve the arithmetic specification: {path}')
    if not path.exists():
        atomic_json(path, value)


class PrecisionVictim(HalloVictim):
    def __init__(self, config):
        actual = dict(config, weight_dtype=config['image_optimization_dtype'])
        super().__init__(actual)
        # Checkpoints retain the explicit optimization choice and the original
        # generation dtype. self.dtype and all network parameters stay actual.
        self.config = config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--ids', required=True)
    parser.add_argument('--max-seconds', type=int, default=900)
    args = parser.parse_args()
    if not 60 <= args.max_seconds <= 1700:
        raise ValueError('Keep optimization within a bounded gpu.sh request')
    stop = min(time.time() + args.max_seconds, deadline_epoch())
    config = json.loads(Path(args.config).read_text())
    source = Path('configs/gentler_full_audio.json')
    base = json.loads(source.read_text())
    dtype = config.get('image_optimization_dtype')
    if dtype not in ('fp16', 'fp32') or config.get('image_allow_tf32') is not False:
        raise ValueError('Use an explicit network dtype with TF32 disabled')
    if config != dict(base, name=config['name'], image_optimization_dtype=dtype,
                      image_allow_tf32=False):
        raise ValueError('Only MIS arithmetic changes; keep formulas/steps/budgets')
    plan = json.loads(Path('data/precision_refinement_plan.json').read_text())
    cases = [case for case in plan['cases'] if case['name'] == config['name']]
    if (len(cases) != 1 or cases[0]['stream'] != 'mis'
            or cases[0]['attack_module'] != 'syncbreaker.mis_precision'
            or Path(cases[0]['config']).resolve() != Path(args.config).resolve()
            or cases[0]['source_sha256'] != hashlib.sha256(source.read_bytes()).hexdigest()):
        raise ValueError('Use the frozen development arithmetic case')
    samples = [sample for sample in json.loads(Path('data/manifest.json').read_text())
               if sample['id'] in args.ids.split(',')]
    if len(samples) != 1 or samples[0]['split'] != 'dev' or samples[0]['id'] not in plan['dev_ids']:
        raise ValueError('One of the original eight development pairs is required')
    sample = samples[0]
    directory = Path('outputs') / config['name'] / sample['id']
    status_path = directory / 'mis/status.json'
    if status_path.exists() and json.loads(status_path.read_text()).get('complete'):
        print(json.dumps({'id': sample['id'], 'event': 'already_complete'}), flush=True)
        return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    victim = PrecisionVictim(config)
    expected_dtype = {'fp16': torch.float16, 'fp32': torch.float32}[dtype]
    if (victim.dtype != expected_dtype
            or any(parameter.dtype != expected_dtype for parameter in victim.net.parameters())
            or any(parameter.dtype != torch.float32 for parameter in victim.vae.parameters())
            or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
        raise ValueError('The instantiated optimizer does not match its arithmetic specification')
    specification = {'id': sample['id'], 'config': config,
                     'source_config': str(source), 'source_sha256': cases[0]['source_sha256'],
                     'optimization_network_dtype': dtype, 'optimization_vae_dtype': 'fp32',
                     'optimization_audio_encoder_dtype': 'fp32',
                     'optimization_matmul_tf32': False, 'optimization_cudnn_tf32': False,
                     'generation_network_dtype': config['weight_dtype'], 'generation_tf32': True,
                     'torch_version': str(torch.__version__), 'cuda_version': torch.version.cuda,
                     'cudnn_version': torch.backends.cudnn.version(),
                     'note': 'Only process-local arithmetic changes. Original Eq13/14, portrait '
                             'paths, four intervals,100 PGD updates and RNG sequence are preserved. '
                             'CAF is reused from the completed gentler development run. '
                             'This hypothesis is not a proven correction or a completion gate.'}
    frozen(directory / 'mis/precision_specification.json', specification)
    face = torch.load(sample['face'], map_location='cpu', weights_only=True)
    seed = config['seed'] + sum((index + 1) * ord(char) for index, char in enumerate(sample['id']))
    result = run_mis(victim, load_image(sample['image']), load_waveform(sample['audio']),
                     face, directory, seed, stop)
    result.update(optimization_network_dtype=dtype, optimization_tf32=False,
                  precision_specification=str(directory / 'mis/precision_specification.json'))
    atomic_json(status_path, result)
    print(json.dumps({'id': sample['id'], 'stream': 'mis', 'step': result['step'],
                      'complete': result['complete'], 'checkpoint': result['checkpoint']}), flush=True)


if __name__ == '__main__':
    main()
