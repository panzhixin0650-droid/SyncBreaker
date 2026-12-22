"""Differentiable copy of Hallo's existing frozen InsightFace identity network.

This optional development path retains the original ONNX weights and raw512-D
embedding. Landmark detection/alignment is fixed to the clean portrait, while
RGB sampling and the recognition network are differentiable. No identity loss
or victim training is added to MIS.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .io import atomic_json


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'assets/pretrained_models/face_analysis/models/glintr100.onnx'


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def prepare_alignment(image_path, output_path):
    """Use the same largest-face/640→320 detection rule as the current victim."""
    import cv2
    from PIL import Image
    from insightface.app import FaceAnalysis
    from insightface.utils.face_align import estimate_norm
    output_path = Path(output_path)
    image_digest = digest(image_path)
    if output_path.exists():
        record = json.loads(output_path.read_text())
        if record['image_sha256'] != image_digest:
            raise ValueError('Cached identity alignment belongs to a different clean portrait')
        return record
    pixels = np.asarray(Image.open(image_path).convert('RGB'))
    faces = []
    for size in (640, 320):
        detector = FaceAnalysis(name='', root=str(ROOT / 'assets/pretrained_models/face_analysis'),
                                providers=['CPUExecutionProvider'], allowed_modules=['detection'])
        detector.prepare(ctx_id=-1, det_size=(size, size))
        faces = detector.get(cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        del detector
        if faces:
            break
    if not faces:
        raise ValueError('No clean face for this optional differentiable identity path')
    face = max(faces, key=lambda value: (value['bbox'][2] - value['bbox'][0]) *
                                       (value['bbox'][3] - value['bbox'][1]))
    matrix = estimate_norm(face.kps, 112)
    record = {'image_path': str(image_path), 'image_sha256': image_digest,
              'input_size': [pixels.shape[1], pixels.shape[0]], 'recognition_size': 112,
              'detection_size': size, 'bbox': face.bbox.tolist(), 'keypoints': face.kps.tolist(),
              'affine_source_to_crop': matrix.tolist(),
              'rule': 'Largest detected face, official InsightFace ArcFace similarity alignment. '
                      'Hold this clean-image transform and region masks fixed during PGD; the sampled '
                      'pixels and recognition embedding remain differentiable. Continuous bilinear '
                      'sampling replaces OpenCV uint8 interpolation and is explicitly measured.'}
    atomic_json(output_path, record)
    return record


class DifferentiableIdentity(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        import onnx
        from onnx2torch import convert
        self.device = torch.device(device)
        source = onnx.load(str(MODEL))
        first = [node.name for node in source.graph.node[:8]]
        find_sub = any(name.startswith(('Sub', '_minus')) for name in first)
        find_mul = any(name.startswith(('Mul', '_mul')) for name in first)
        self.input_mean, self.input_std = (0., 1.) if find_sub and find_mul else (127.5, 127.5)
        shape = [dimension.dim_value for dimension in source.graph.input[0].type.tensor_type.shape.dim]
        if shape[-3:] != [3, 112, 112]:
            raise ValueError(f'Unexpected current Hallo recognition shape: {shape}')
        self.info = {'path': str(MODEL), 'sha256': digest(MODEL), 'onnx_input_shape': shape,
                     'onnx_ops': dict(Counter(node.op_type for node in source.graph.node)),
                     'onnx_opsets': [{'domain': item.domain, 'version': item.version} for item in source.opset_import],
                     'converter': 'onnx2torch', 'converter_version': importlib.metadata.version('onnx2torch'),
                     'input_mean': self.input_mean, 'input_std': self.input_std,
                     'channels': 'RGB, matching official BGR crop + blobFromImages(swapRB=True)',
                     'embedding': 'raw512-D, not L2-normalized, as consumed by Hallo ImageProjModel',
                     'trainable_parameters': 0}
        self.model = convert(source).to(device=self.device, dtype=torch.float32).eval().requires_grad_(False)
        del source
        self._grid_cache = {}

    def crop(self, image, alignment):
        image = image.to(self.device, dtype=torch.float32).reshape(-1, 3, 512, 512)
        key = alignment['image_sha256']
        if key not in self._grid_cache:
            matrix = torch.eye(3, device=self.device, dtype=torch.float64)
            matrix[:2] = torch.tensor(alignment['affine_source_to_crop'], device=self.device, dtype=torch.float64)
            inverse = torch.linalg.inv(matrix)
            y, x = torch.meshgrid(torch.arange(112, device=self.device, dtype=torch.float64),
                                   torch.arange(112, device=self.device, dtype=torch.float64), indexing='ij')
            output = torch.stack([x, y, torch.ones_like(x)], dim=-1)
            source = output @ inverse.T
            grid = (source[..., :2] / 511 * 2 - 1).float().unsqueeze(0)
            self._grid_cache[key] = grid
        return F.grid_sample(image, self._grid_cache[key].expand(image.shape[0], -1, -1, -1),
                             mode='bilinear', padding_mode='zeros', align_corners=True)

    def forward(self, image, alignment):
        crop = self.crop(image, alignment)
        result = self.model((crop * 255 - self.input_mean) / self.input_std)
        if result.numel() != image.reshape(-1, 3, 512, 512).shape[0] * 512:
            raise ValueError('The current Hallo identity model did not return512-D embeddings')
        return result.reshape(-1, 512)
