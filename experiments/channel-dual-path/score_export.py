"""Measure lip sync and mouth opening on native frames, and export matched comparison videos."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import dlib
import numpy as np
from PIL import Image
from scipy.io import wavfile
import torch
import yaml

case = Path(__file__).resolve().parent
repo_root = case.parents[1]
runtime = Path(os.environ.get("SYNCBREAKER_RUNTIME_ROOT", str(repo_root)))
archive_root = Path(os.environ.get("SYNCBREAKER_ARCHIVE_ROOT", str(case / "archives")))
old = archive_root / "audio-channel"
sys.path[:0] = [
    str(case),
    str(runtime),
    str(runtime / "experiments/paper-reproduction"),
    str(runtime / "vendor/syncnet_python"),
]
from mouth_motion import mouth_motion
from score_missing_landmarks import read_track, recover
from score_missing_sync import detect, recover_track
from syncbreaker.metrics import Evaluator
from SyncNetModel import S
from face_alignment.detection.sfd.sfd_detector import SFDDetector

samples = {"paper": "paper_figure5", "hdtf": "hdtf_DebFischer2_021", "celeb": "celeb_062954"}
arms = ("direct","baseline","dual","single","lowband")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def file_pair(dest, left, right, audio):
    assert left.shape == right.shape == (80, 512, 512, 3)
    stem = dest.with_suffix("")
    poster = stem.with_name(stem.name + "-poster.jpg")
    Image.fromarray(np.hstack((left[0], right[0]))).save(poster,quality=94)
    command = ["ffmpeg","-nostdin","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1024x512",
               "-r","25","-i","-","-i",str(audio),"-map","0:v","-map","1:a","-c:v","libx264","-crf","18",
               "-threads","2","-preset","fast","-pix_fmt","yuv420p","-c:a","aac","-b:a","128k","-movflags","+faststart",str(dest)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for a,b in zip(left,right):
            proc.stdin.write(np.hstack((a,b)).tobytes())
        proc.stdin.close()
        assert proc.wait() == 0
    return {"clipSha256":sha(dest), "posterSha256":sha(poster)}


def sync_measurement(sfd,scorer,frames,audio,clean_frames):
    sfd.filter_threshold=.5
    choices=detect(sfd,frames)
    track=np.array([max(v,key=lambda b:(b[2]-b[0])*(b[3]-b[1]))[:4] if len(v) else [np.nan]*4 for v in choices],np.float32)
    crops,sync=Evaluator.sync_crops(frames,track)
    if crops is None:
        sfd.filter_threshold=.5
        guide=[max(v,key=lambda b:(b[2]-b[0])*(b[3]-b[1]))[:4] if len(v) else [np.nan]*4 for v in detect(sfd,clean_frames)]
        track,method,count=recover_track(sfd,frames,guide)
        crops,sync=Evaluator.sync_crops(frames,track)
        sync.update(recovery_method=method,protected_detections=count)
    rate,wave=wavfile.read(audio)
    assert rate==16000 and wave.shape==(51200,) and crops is not None
    sync.update(Evaluator.sync_score(scorer,crops,wave))
    return sync


def evaluate(key):
    sample = samples[key]
    pub = case / "public" / key
    pub.mkdir(parents=True,exist_ok=True)
    same = archive_root / ("figure5-factorial" if key == "paper" else "dataset-factorial")
    if not same.exists():
        raise FileNotFoundError(
            f"Raw 80-frame .npy archive directory not found at {same}. "
            "Set SYNCBREAKER_ARCHIVE_ROOT to your rendered .npy archive, or run standalone "
            "dual-path optimization directly via: python3 -m syncbreaker.cli optimize --channel-set resample_eot"
        )
    source = same / "paper-alignment/native" / sample
    ref_inputs = same / "formal/inputs" / sample
    clean_frames = np.load(source / "clean/frames.npy",mmap_mode="r")
    det = dlib.get_frontal_face_detector()
    land = dlib.shape_predictor(str(runtime / "assets/metrics/shape_predictor_68_face_landmarks.dat"))
    boxes,_ = read_track(clean_frames,det,land)
    valid = [i for i,b in enumerate(boxes) if b is not None]
    refs = [boxes[min(valid,key=lambda j:abs(j-i))] for i in range(80)]
    sfd = SFDDetector("cpu", path_to_detector=str(runtime / ".cache/torch/hub/checkpoints/s3fd-619a316812.pth"))
    model = S(num_layers_in_fc_layers=1024).eval()
    model.load_state_dict(torch.load(runtime / "assets/metrics/syncnet_v2.model",map_location="cpu",weights_only=True))
    scorer = SimpleNamespace(sync=model,device="cpu")
    remaining = [(level,a) for level in ("audio","joint") for a in arms]
    deadline = time.monotonic()+3600
    while remaining:
        progressed = False
        for level,a in remaining.copy():
            side = "joint" if level == "joint" else "caf"
            direct = a == "direct"
            destination = pub / (level + "-" + a + ".json")
            trial = case if level == "joint" else old
            cell = source/side if direct else trial/"paper-alignment/native"/sample/a
            if not (cell/"render.json").is_file():
                continue
            if destination.exists():
                remaining.remove((level,a)); continue
            receipt = read(cell/"render.json")
            assert receipt["status"] == "rendered", (cell,receipt["status"])
            picture = ref_inputs/(side+".png")
            audio = ref_inputs/(side+".wav") if direct else old/"formal/inputs"/sample/(a+".wav")
            assert sha(picture)==receipt["image_sha256"] and sha(audio)==receipt["audio_sha256"]
            settings = yaml.safe_load((cell/"config.yaml").read_text())
            settings.pop("save_path")
            settings_hash = hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
            assert settings_hash == read(same/"display"/key/(side+".json"))["settingsSha256"]
            frames = np.load(cell/"frames.npy",mmap_mode="r")
            frame_hash = sha(cell/"frames.npy")
            assert frames.shape == (80,512,512,3)
            _,points = read_track(frames,det,land)
            recovered = recover(frames,points,refs,det,land)
            motion = mouth_motion(points)
            assert motion["aperture_span"] is not None
            if direct or level=="audio":
                prior = read(same/"display"/key/(side+".json")) if direct else read(old/"public"/key/(a+".json"))
                assert prior["frameSha256"]==frame_hash
                sync = prior["sync"]
            else:
                sync = sync_measurement(sfd,scorer,frames,audio,clean_frames)
            assert sync.get("confidence") is not None
            row=dict(sample=sample,method=a,protection=level,frameSha256=frame_hash,settingsSha256=settings_hash,
                     imageSha256=sha(picture),audioSha256=sha(audio),sync=sync,mouth=motion,
                     recoveredLandmarkFrames=len(recovered),frames=len(frames),fps=25)
            if level=="joint" and not direct:
                peer=source/"joint" if a=="baseline" else case/"paper-alignment/native"/sample/"baseline"
                if not (peer/"frames.npy").exists():
                    continue
                left=np.load(peer/"frames.npy",mmap_mode="r")
                row.update(leftFrameSha256=sha(peer/"frames.npy"), **file_pair(pub/(a+".mp4"),left,frames,audio))
            write(destination,row)
            print(key,level,a,round(sync["confidence"],3),motion,flush=True)
            remaining.remove((level,a));progressed=True
        if remaining and not progressed:
            if time.monotonic()>deadline: raise TimeoutError(remaining)
            time.sleep(6)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key",choices=samples)
    args=parser.parse_args()
    os.chdir(runtime)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        evaluate(args.key)
