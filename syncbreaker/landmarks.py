"""Centered mouth distance, following evaluation_eat's dlib implementation.

The public Silencer evaluation link points to evaluation_eat. That code removes
each mouth's centroid, without normalizing its width or height. We retain both
512px (native frames) and explicitly resized 256px results because SyncBreaker
does not publish its landmark preprocessing or evaluation scripts.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
import cv2
import numpy as np


class DlibLandmarks:
    def __init__(self,workers=1):
        import dlib
        self.workers=workers
        self.local=threading.local()
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(Path('assets/metrics/shape_predictor_68_face_landmarks.dat')))
        self.pool=ThreadPoolExecutor(max_workers=workers) if workers>1 else None

    def _frame(self,item):
        rgb,size=item
        if self.pool is None:
            detector,predictor=self.detector,self.predictor
        else:
            if not hasattr(self.local,'models'):
                import dlib
                self.local.models=(dlib.get_frontal_face_detector(),dlib.shape_predictor(
                    'assets/metrics/shape_predictor_68_face_landmarks.dat'))
            detector,predictor=self.local.models
        frame=np.asarray(rgb)
        if frame.shape[:2]!=(size,size):
            frame=cv2.resize(frame,(size,size),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        boxes=detector(gray,0)
        if not boxes:return np.full((68,2),np.nan,dtype=np.float32)
        box=max(boxes,key=lambda x:x.width()*x.height())
        shape=predictor(gray,box)
        return np.array([(shape.part(i).x,shape.part(i).y) for i in range(68)],dtype=np.float32)

    def __call__(self, frames, size=512):
        jobs=((rgb,size) for rgb in frames)
        values=self.pool.map(self._frame,jobs) if self.pool is not None else map(self._frame,jobs)
        return np.stack(list(values))

    def close(self):
        if self.pool is not None:self.pool.shutdown()


def centered_mouth_distance(clean, modified, prefix):
    valid = np.isfinite(clean).all(axis=(1, 2)) & np.isfinite(modified).all(axis=(1, 2))
    result = {prefix: None, prefix+'_coverage': float(valid.mean()),
              prefix+'_valid_frames': int(valid.sum())}
    if valid.any():
        a = clean[valid, 48:68].astype(np.float64)
        b = modified[valid, 48:68].astype(np.float64)
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        result[prefix] = float(np.linalg.norm(a-b, axis=-1).mean())
    return result


def cached_landmarks(model, directory, frames, size):
    path = directory/f'dlib_rgb_{size}.npy'
    if not path.exists():
        np.save(path, model(frames, size))
    return np.load(path)
