"""Re-detect missing faces on native RGB frames with the original landmark predictor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import cv2
import dlib
import numpy as np


def overlap(box, guide):
    intersection = box.intersect(guide).area()
    return intersection / (box.area() + guide.area() - intersection)


def read_track(frames, detector, predictor):
    boxes = []
    points = np.full((len(frames), 68, 2), np.nan, dtype=np.float32)
    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        box = max(detector(gray, 0), key=lambda b: b.area(), default=None)
        boxes.append(box)
        if box is not None:
            points[i] = [(p.x, p.y) for p in predictor(gray, box).parts()]
    return boxes, points


def recover(frames, points, refs, detector, predictor):
    found = []
    for i in np.flatnonzero(~np.isfinite(points).all(axis=(1, 2))).tolist():
        gray = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
        for upsample, threshold in ((0, -1.0), (1, 0.0)):
            boxes, scores, _ = detector.run(gray, upsample, threshold)
            matches = [(score, box) for score, box in zip(scores, boxes) if overlap(box, refs[i]) >= 0.5]
            if not matches:
                continue
            score, box = max(matches, key=lambda item: item[0])
            points[i] = [(p.x, p.y) for p in predictor(gray, box).parts()]
            found.append(dict(frame=i, score=score, upsample=upsample, iou=overlap(box, refs[i]),
                              box=[box.left(), box.top(), box.right(), box.bottom()]))
            break
    return found


def preview(path, frames, tracks, indices):
    rows = []
    for arm in ('clean', 'original'):
        views = []
        for i in indices:
            img = cv2.cvtColor(frames[arm][i], cv2.COLOR_RGB2BGR)
            for x, y in tracks[arm][i, 48:68]:
                if np.isfinite(x) and np.isfinite(y):
                    cv2.circle(img, (int(x), int(y)), 2, (60, 255, 50), -1)
            img = cv2.resize(img, (240, 240))
            cv2.putText(img, f'{arm} {i}', (8, 23), 0, .55, (255,255,255), 1)
            views.append(img)
        rows.append(np.hstack(views))
    assert cv2.imwrite(str(path), np.vstack(rows))


def score(sample, root, audit_dir):
    from mouth_motion import mouth_motion
    from syncbreaker.landmarks import centered_mouth_distance

    sid, archived = sample
    runtime = root / 'runtime'
    source = root / 'paper-alignment/native' / sid
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(runtime / 'assets/metrics/shape_predictor_68_face_landmarks.dat'))
    frames, tracks, boxes = {}, {}, {}
    for arm in ('clean', 'original'):
        frames[arm] = np.load(source / arm / 'frames.npy', mmap_mode='r')
        assert frames[arm].shape == (80, 512, 512, 3)
        boxes[arm], tracks[arm] = read_track(frames[arm], detector, predictor)
        assert mouth_motion(tracks[arm]) == archived[arm]['mouth_motion']
    baseline = centered_mouth_distance(tracks['clean'], tracks['original'], 'm_lmd512')
    assert all(archived['paired'][k] == v for k, v in baseline.items())

    # Clean detections locate the portrait. Each recovered box and each landmark
    # must still come from the frame being scored.
    visible = [i for i, box in enumerate(boxes['clean']) if box is not None]
    assert visible
    refs = [boxes['clean'][min(visible, key=lambda t: abs(t-i))] for i in range(80)]
    recovered = {}
    for arm, points in tracks.items():
        recovered[arm] = recover(frames[arm], points, refs, detector, predictor)
    paired = centered_mouth_distance(tracks['clean'], tracks['original'], 'm_lmd512')
    result = dict(baseline_paired=baseline, paired=paired,
                  mouth_motion={arm: mouth_motion(points) for arm, points in tracks.items()},
                  recovered=recovered)
    if audit_dir:
        added = sorted({x['frame'] for detections in recovered.values() for x in detections})
        if added:
            which = [added[i] for i in np.unique(np.linspace(0, len(added)-1, min(3,len(added)),dtype=int))]
            preview(audit_dir / (sid + '.jpg'), frames, tracks, which)
    print(sid, baseline['m_lmd512_valid_frames'], '->', paired['m_lmd512_valid_frames'],
          paired['m_lmd512'], flush=True)
    return sid, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--audit-dir', type=Path)
    args = parser.parse_args()
    root = args.trial.resolve()
    sys.path.insert(0, str(root / 'runtime'))
    cv2.setNumThreads(1)
    study = root / 'paper-alignment'
    archive = json.loads((study / 'native-video-scores.json').read_text())
    incomplete = [(sid, row) for sid, row in archive.items()
                  if row['paired']['m_lmd512_valid_frames'] < row['paired']['frames_compared']]
    if args.audit_dir:
        args.audit_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = dict(workers.map(partial(score, root=root, audit_dir=args.audit_dir), incomplete))
    output = dict(method='Default dlib detections retained. For missing boxes, use dlib detector.run(gray, 0, -1.0), then detector.run(gray, 1, 0.0) if needed, on the scored frame with IoU >= 0.5 against the nearest-in-time default clean detection. Same 68-point predictor and centered 512px distance. No landmark interpolation.',
                  samples=rows)
    dest = study / 'recovered-landmarks.json'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    tmp.replace(dest)


if __name__ == '__main__':
    main()
