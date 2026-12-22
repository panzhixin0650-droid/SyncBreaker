"""Describe mouth opening over time on frames with visible, measured landmarks."""
import numpy as np


def mouth_motion(landmarks):
    points = np.asarray(landmarks, dtype=np.float64)
    width = np.linalg.norm(points[:, 54] - points[:, 48], axis=1)
    height = np.linalg.norm(points[:, [61, 62, 63]] - points[:, [67, 66, 65]], axis=2).mean(axis=1)
    good = np.isfinite(width) & np.isfinite(height) & (width > 1)
    aperture = height[good] / width[good]
    span = np.ptp(np.percentile(aperture, [10, 90])) if len(aperture) >= 20 else None
    return {"visible_frames": int(good.sum()), "aperture_span": float(span) if span is not None else None}
