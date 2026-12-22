"""Score unchanged dual-path audio on the native renders, using the same paired evaluation as the channel study."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

import cv2
import dlib
import numpy as np
import torch
import yaml

case = Path(__file__).resolve().parent
joint = case.parent / "joint-channel-20261123"
sys.path.insert(0, str(joint))
from score_export import (runtime, samples, sha, read, write, read_track, recover, mouth_motion,
                          SFDDetector, S, sync_measurement)


def evaluate(key):
    sid = samples[key]
    cell = case / "paper-alignment/native" / sid / "dual_direct"
    until = time.monotonic() + 3600
    while not (cell / "render.json").exists():
        if time.monotonic() > until:
            raise TimeoutError(sid)
        time.sleep(5)
    receipt = read(cell / "render.json")
    assert receipt["status"] == "rendered"
    ref = read(joint / "public" / key / "joint-direct.json")
    wave = case / "formal/inputs" / sid / "dual_direct.wav"
    assert receipt["audio_sha256"] == sha(wave)
    assert ref["imageSha256"] == receipt["image_sha256"]
    settings = yaml.safe_load((cell / "config.yaml").read_text())
    settings.pop("save_path")
    assert hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest() == ref["settingsSha256"]
    frames = np.load(cell / "frames.npy", mmap_mode="r")
    assert frames.shape == (80,512,512,3)
    original = case.parent / ("figure5-factorial-20261123" if key=="paper" else "dataset-factorial-display-20261122")
    matched = original / "paper-alignment/native" / sid
    assert sha(matched / "joint/frames.npy") == ref["frameSha256"]
    clean = np.load(matched / "clean/frames.npy", mmap_mode="r")
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(runtime / "assets/metrics/shape_predictor_68_face_landmarks.dat"))
    boxes,_ = read_track(clean,detector,predictor)
    valid = [i for i,b in enumerate(boxes) if b is not None]
    refs = [boxes[min(valid,key=lambda j: abs(j-i))] for i in range(len(boxes))]
    _,points = read_track(frames,detector,predictor)
    recovered = recover(frames,points,refs,detector,predictor)
    motion = mouth_motion(points)
    assert motion["aperture_span"] is not None
    sfd = SFDDetector("cpu",path_to_detector=str(runtime / ".cache/torch/hub/checkpoints/s3fd-619a316812.pth"))
    model = S(num_layers_in_fc_layers=1024).eval()
    model.load_state_dict(torch.load(runtime / "assets/metrics/syncnet_v2.model",map_location="cpu",weights_only=True))
    sync = sync_measurement(sfd,SimpleNamespace(device="cpu",sync=model),frames,wave,clean)
    assert sync["confidence"] is not None
    result = dict(sample=sid, fps=25, frames=len(frames), imageSha256=ref["imageSha256"],
                  settingsSha256=ref["settingsSha256"], resamplingPasses=0,
                  originalCAF=dict(audioSha256=ref["audioSha256"], frameSha256=ref["frameSha256"],sync=ref["sync"],mouth=ref["mouth"]),
                  dualPath=dict(audioSha256=sha(wave), frameSha256=sha(cell/"frames.npy"),sync=sync,mouth=motion,
                                recoveredLandmarkFrames=len(recovered)))
    output = case / "scores"
    output.mkdir(exist_ok=True)
    write(output / (key + ".json"),result)
    print(key,ref["sync"]["confidence"],sync["confidence"],ref["mouth"],motion,flush=True)


if __name__ == "__main__":
    os.chdir(runtime)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        evaluate(sys.argv[1])
