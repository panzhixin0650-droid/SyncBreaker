"""Score the unmodified native outputs and compare each render with its matching wrapper output."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import cv2
from scipy.io import wavfile
import torch

from score_native_fid import save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("shard must be in range(shards)")
    trial = args.trial.resolve()
    runtime = trial / "runtime"
    os.chdir(runtime)
    sys.path[:0] = [str(runtime), str(runtime/"vendor/syncnet_python")]
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from SyncNetModel import S
    from face_alignment.detection.sfd.sfd_detector import SFDDetector
    from syncbreaker.metrics import Evaluator, video_pixel_metrics
    from syncbreaker.landmarks import DlibLandmarks, centered_mouth_distance
    from mouth_motion import mouth_motion
    detector = SFDDetector("cpu", path_to_detector=str(runtime/".cache/torch/hub/checkpoints/s3fd-619a316812.pth"))
    sync = S(num_layers_in_fc_layers=1024).eval()
    sync.load_state_dict(torch.load(runtime/"assets/metrics/syncnet_v2.model",map_location="cpu",weights_only=True))
    scorer = SimpleNamespace(sync=sync, device="cpu")
    faces = DlibLandmarks(workers=2)
    source = trial / "paper-alignment/native"
    ids = json.loads((trial/"formal/inputs/ids.json").read_text())
    todo = set(ids[args.shard::args.shards])
    summary = source.parent / ("native-video-scores.json" if args.shards == 1 else
                               f"video-scores-shard-{args.shard}.json")
    rows = {}
    with torch.inference_mode():
        while todo:
            done = set()
            for s in sorted(todo):
                path = source / s
                if any(not (path/a/"render.json").is_file() for a in ("clean","original")):
                    continue
                f = path/"video-scores.json"
                if f.exists():
                    rows[s] = json.loads(f.read_text())
                    done.add(s)
                    continue
                result, points, videos = {}, {}, {}
                for arm in ("clean","original"):
                    marker = json.loads((path/arm/"render.json").read_text())
                    if marker["status"] != "rendered":
                        result[arm] = {"status":marker["status"]}
                        continue
                    frames = np.load(path/arm/"frames.npy",mmap_mode="r")
                    videos[arm] = frames
                    boxes = []
                    for i in range(0,80,4):
                        tensor = torch.from_numpy(np.array(frames[i:i+4])).permute(0,3,1,2).float()
                        for detections in detector.detect_from_batch(tensor):
                            best = max(detections,key=lambda b:(b[2]-b[0])*(b[3]-b[1]),default=None)
                            boxes.append([np.nan]*4 if best is None else best[:4])
                    crops, meta = Evaluator.sync_crops(frames,np.array(boxes,dtype=np.float32))
                    if crops is not None:
                        rate, wave = wavfile.read(trial/"formal/inputs"/s/(arm+".wav"))
                        assert rate == 16000 and len(wave) == 51200
                        meta.update(Evaluator.sync_score(scorer,crops,wave))
                    points[arm] = faces(frames)
                    old = np.load(trial/"formal/results"/s/(arm+".npy"), mmap_mode="r")
                    result[arm] = {"status":"rendered","sync":meta,"mouth_motion":mouth_motion(points[arm]),
                        "same_input_native_vs_wrapper":video_pixel_metrics(old,frames),
                        "identical_frames":int(np.all(old==frames,axis=(1,2,3)).sum())}
                if len(videos)==2:
                    result["paired"] = dict(video_pixel_metrics(videos["clean"],videos["original"]),
                        **centered_mouth_distance(points["clean"],points["original"],"m_lmd512"))
                rows[s] = result
                save_json(f,result)
                done.add(s)
                print(s,"measured",flush=True)
            todo -= done
            if done:
                save_json(summary,rows)
            elif todo:
                time.sleep(12)
    faces.close()


if __name__ == "__main__":
    main()
