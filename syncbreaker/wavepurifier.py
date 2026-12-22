"""Adapter for the newly verified public WavePurifier implementation.

Keep the author's256-bin spectrum, VP-SDE, frequency-band assembly, PNG
quantization, wavio0.0.4 write and noisereduce2.0.1 postprocessing. Unused
CIFAR training imports are excluded; no substitute waveform model is used.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import importlib.metadata
import json
import sys
import time
import types
from pathlib import Path

import librosa
import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'vendor/WavePurifier_public'


def verified_definitions(path, names, namespace):
    """Use the reviewed public function/class bodies without unused imports."""
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in selected} != set(names):
        raise ValueError(f'Public source definitions changed: {path}')
    module = types.ModuleType('_syncbreaker_wavepurifier_' + path.stem)
    module.__dict__.update(namespace)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), module.__dict__)
    return module


def isolated_package(name, directory):
    if name not in sys.modules:
        specification = importlib.util.spec_from_file_location(name, directory / '__init__.py',
                              submodule_search_locations=[str(directory)])
        module = importlib.util.module_from_spec(specification)
        sys.modules[name] = module
        specification.loader.exec_module(module)
    return sys.modules[name]


def isolated_legacy_noisereduce():
    # v2.0.1's __init__ uses an absolute import, which would silently pick up
    # the existing newer package. Its implementation is one self-contained
    # module; load that exact file without changing any process-wide package.
    runtime = ROOT / 'vendor/WavePurifier_runtime'
    metadata = runtime / 'noisereduce-2.0.1.dist-info/METADATA'
    if 'Version: 2.0.1\n' not in metadata.read_text():
        raise ValueError('Expected the separately installed public noisereduce2.0.1')
    name = '_syncbreaker_wave_nr201'
    path = runtime / 'noisereduce/noisereduce.py'
    if name not in sys.modules:
        specification = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(specification)
        sys.modules[name] = module
        specification.loader.exec_module(module)
    return sys.modules[name], hashlib.sha256(path.read_bytes()).hexdigest()


class WavePurifier:
    def __init__(self, device='cuda'):
        started = time.time()
        self.device = torch.device(device)
        provenance = json.loads((SOURCE / 'SOURCE.json').read_text())
        if not provenance.get('complete'):
            raise ValueError('WavePurifier public source has not been verified')
        for record in provenance['files']:
            path = ROOT / record['path']
            if path.suffix in ('.py', '.yml', '.yaml') and hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                raise ValueError(f'WavePurifier source changed after verification: {path}')
        weight_record = json.loads((ROOT / 'evidence/wavepurifier-weights.json').read_text())
        weight_path = ROOT / weight_record['path']
        if not weight_record.get('complete') or weight_path.stat().st_size != weight_record['bytes']:
            raise ValueError('The author-linked WavePurifier checkpoint is unavailable')
        isolated_package('_syncbreaker_wave_guided', SOURCE / 'guided_diffusion')
        factory = importlib.import_module('_syncbreaker_wave_guided.script_util')
        config_path = SOURCE / 'config/_256.yml'
        config = yaml.safe_load(config_path.read_text())
        model_config = factory.model_and_diffusion_defaults()
        model_config.update(config['model'])
        model, _ = factory.create_model_and_diffusion(**model_config)
        state = torch.load(weight_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        if model_config['use_fp16']:
            model.convert_to_fp16()
        self.model = model.to(self.device).eval().requires_grad_(False)
        sde_source = verified_definitions(SOURCE / 'diffmodel.py', ['_extract_into_tensor', 'RevVPSDE'],
                                         {'torch': torch, 'np': np})
        self.sde = sde_source.RevVPSDE(self.model, score_type='guided_diffusion', img_shape=(3, 256, 256)).to(self.device)
        self.spectral = verified_definitions(SOURCE / 'utils.py',
            ['amp_to_db', 'normalize', 'wav2spec', 'db_to_amp', 'denormalize', 'istft', 'spec2wav'],
            {'librosa': librosa, 'np': np})
        self.noisereduce, noisereduce_sha256 = isolated_legacy_noisereduce()
        if not self.noisereduce.reduce_noise.__module__.startswith('_syncbreaker_wave_nr201'):
            raise ValueError('The isolated legacy noisereduce import resolved to a different package')
        if importlib.metadata.version('wavio') != '0.0.4':
            raise ValueError('The released WavePurifier PCM write requires the recorded wavio0.0.4 version')
        self.info = {'source_repository': provenance['repository'], 'source_commit': provenance['commit'],
                     'weight_path': str(weight_path), 'weight_sha256': weight_record['sha256'],
                     'configuration': str(config_path), 'model_config': model_config,
                     'model_parameters': sum(parameter.numel() for parameter in self.model.parameters()),
                     'model_load': 'strict, weights_only=True; public guided_diffusion UNet',
                     'sde': 'Unmodified RevVPSDE/_extract_into_tensor bodies from verified diffmodel.py',
                     'spectrum': 'Unmodified wav2spec/spec2wav helper bodies from verified utils.py',
                     'torchsde_version': importlib.metadata.version('torchsde'),
                     'librosa_version': librosa.__version__, 'numpy_version': np.__version__,
                     'noisereduce_version': '2.0.1', 'noisereduce_source_sha256': noisereduce_sha256,
                     'runtime_note': 'torchsde0.2.6 is used for current-Python packaging compatibility; source environment listed0.2.5.',
                     'initialization_seconds': time.time() - started}

    @torch.no_grad()
    def _window(self, values, index, directory, steps):
        import torchsde
        from PIL import Image
        from torchvision.utils import save_image
        from torchvision.transforms.functional import pil_to_tensor
        # This is the author's shared initial noise for the three full-spectrum
        # reverse trajectories, before selecting their separate frequency bands.
        image = torch.Tensor(np.concatenate((values, values, values), axis=0).reshape(1, 3, 256, 256)).contiguous()
        original = ((image - .5) * 2).to(self.device)
        noise = torch.randn_like(original)
        alphas = (1 - self.sde.discrete_betas.float().to(self.device)).cumprod(dim=0)
        noisy = [original * alphas[step - 1].sqrt() + noise * (1 - alphas[step - 1]).sqrt() for step in steps]
        passes = []
        for number, (value, step) in enumerate(zip(noisy, steps)):
            started = time.time()
            times = torch.linspace(1 - step / 1000, 1 - 1e-5, 2).to(self.device)
            trajectory = torchsde.sdeint_adjoint(self.sde, value.view(1, -1), times, method='euler')
            result = trajectory[-1].view(value.shape)
            if not torch.isfinite(result).all():
                raise FloatingPointError('WavePurifier reverse SDE returned nonfinite values')
            # Preserve the released PNG intermediate. Equal t_m/t_l intentionally
            # share the same canonical file: the third pass is the last writer,
            # just as in purify.py. Also retain all passes as evidence.
            canonical = directory / f'samples_{step}_{index}.png'
            save_image((result + 1) * .5, canonical)
            pass_path = directory / f'window_{index}_pass_{number}_t{step}.png'
            pass_path.write_bytes(canonical.read_bytes())
            passes.append({'window': index, 'pass': number, 'noise_steps': step,
                           'path': str(pass_path), 'seconds': time.time() - started})
        restored = [pil_to_tensor(Image.open(directory / f'samples_{step}_{index}.png').convert('RGB')).float() / 255
                    for step in steps]
        combined = torch.cat([restored[0][:, :64], restored[1][:, 64:128], restored[2][:, 128:]], dim=1)
        return combined.numpy(), passes

    @torch.no_grad()
    def __call__(self, waveform, seed, output_dir, steps=(56, 40, 40)):
        import soundfile as sf
        import wavio
        from scipy.io import wavfile
        from .io import atomic_json
        started = time.time()
        if tuple(steps) != (56, 40, 40):
            raise ValueError('This adapter initially evaluates the released56/40/40 defaults only')
        directory = Path(output_dir)
        spectra_dir = directory / 'wavepurifier_spectra'
        spectra_dir.mkdir(parents=True, exist_ok=True)
        wave = waveform.detach().cpu().numpy().astype(np.float32)
        spectrum, phase = self.spectral.wav2spec(wave)
        frames = spectrum.shape[1]
        whole_windows = frames // 256
        if whole_windows == 0:
            offset = 256 - frames
            padded = np.concatenate((spectrum, np.zeros((257, offset))), axis=1)
            windows = [padded[:256]]
        else:
            offset = 256 - (frames - whole_windows * 256)
            windows = [spectrum[:256, index * 256:(index + 1) * 256] for index in range(whole_windows)]
            windows.append(spectrum[:256, -256:])
        random_state = np.random.get_state()
        all_passes, parts = [], []
        devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()]
        try:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                np.random.seed(seed % (2 ** 32))
                for index, values in enumerate(windows):
                    output, passes = self._window(values, index, spectra_dir, steps)
                    all_passes.extend(passes)
                    parts.append(output[:, :, offset:] if index == whole_windows and index > 0 else output)
        finally:
            np.random.set_state(random_state)
        combined = np.concatenate(parts, axis=2)[0, :, :frames]
        restored = np.concatenate((combined, spectrum[256].reshape(1, -1)), axis=0)
        reconstructed = self.spectral.spec2wav(restored, phase)
        intermediate = directory / 'wavepurifier_before_gating.wav'
        # The released code uses wavio0.0.4's default write behavior; do not add
        # any gain or time adjustment to fit the SyncBreaker table.
        wavio.write(str(intermediate), reconstructed, 16000, sampwidth=2)
        rate, pcm = wavfile.read(intermediate)
        reduced = self.noisereduce.reduce_noise(y=pcm, sr=rate, stationary=False)
        final_pcm = directory / 'wavepurifier_public_output.wav'
        wavfile.write(final_pcm, rate, reduced)
        result, rate = sf.read(final_pcm, dtype='float32')
        if rate != 16000 or result.shape != wave.shape or not np.isfinite(result).all():
            raise ValueError('Public WavePurifier output length/rate/values are invalid for the fixed input')
        details = {**self.info, 'noise_steps_by_band': list(steps), 'sample_step': 1,
                   'band_edges': [0, 64, 128, 256], 'stft_n_fft': 512, 'stft_default_hop': 128,
                   'original_nyquist_bin_retained': True, 'spectrogram_frames': frames,
                   'windows': len(windows), 'last_window_offset': offset, 'seed': seed,
                   'sde_method': 'torchsde.sdeint_adjoint, euler, default dt, use_bm=False',
                   'equal_step_file_behavior': 'Final40-step pass supplies both middle/high bands, as in public files',
                   'png_quantization': 'torchvision.save_image then RGB/255',
                   'wavio_version': getattr(wavio, '__version__', 'see installed0.0.4 distribution'),
                   'postprocessing': 'Author wavio PCM16 write then isolated noisereduce2.0.1 stationary=False',
                   'pre_wavio_peak': float(np.max(np.abs(reconstructed))), 'post_wavio_pcm_dtype': str(pcm.dtype),
                   'post_noisereduce_dtype': str(reduced.dtype), 'passes': all_passes,
                   'seconds': time.time() - started}
        atomic_json(directory / 'wavepurifier_execution.json', details)
        return torch.from_numpy(result), details
