"""Check audio-reference and PSNR averaging conventions on fixed CelebA-HQ outputs."""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.io import wavfile
import torch

from score_native_fid import save_json


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("trial",type=Path)
    cli.add_argument("shard",type=int,choices=range(6))
    args=cli.parse_args()
    base=args.trial.resolve()
    runtime=base/"runtime"
    study=base/"paper-alignment"
    sys.path[:0]=[str(runtime),str(runtime/"vendor/syncnet_python")]
    from face_alignment.detection.sfd.sfd_detector import SFDDetector
    from SyncNetModel import S
    from syncbreaker.metrics import Evaluator
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    face=SFDDetector("cpu",path_to_detector=str(runtime/".cache/torch/hub/checkpoints/s3fd-619a316812.pth"))
    net=S(num_layers_in_fc_layers=1024).eval()
    net.load_state_dict(torch.load(runtime/"assets/metrics/syncnet_v2.model",weights_only=True,map_location="cpu"))
    scorer=SimpleNamespace(sync=net,device="cpu")
    names=json.loads((base/"formal/inputs/ids.json").read_text())
    ids=[s for s in names if s.startswith("celeb_")]
    assert len(ids)==50
    with torch.inference_mode():
        for s in ids[args.shard::6]:
            dest=study/"native"/s
            output=dest/"metric-conventions.json"
            if output.exists():
                continue
            a,b=[np.load(dest/arm/"frames.npy",mmap_mode="r") for arm in ("clean","original")]
            reference=json.loads((dest/"video-scores.json").read_text())
            mse=[np.mean((x.astype(np.float64)-y)**2) for x,y in zip(a,b)]
            assert len(mse)==80 and all(v>0 for v in mse)
            def psnr(v):
                return float(10*math.log10(255**2/v))
            avg_psnr=float(np.mean([psnr(v) for v in mse]))
            assert abs(avg_psnr-reference["paired"]["v_psnr"])<1e-5
            result={"mean_frame_psnr":avg_psnr,"mean_mse":float(np.mean(mse)),"psnr_of_mean_clip_mse":psnr(np.mean(mse))}
            boxes=[]
            for i in range(0,80,4):
                batch=torch.from_numpy(np.array(b[i:i+4])).permute(0,3,1,2).float()
                for choices in face.detect_from_batch(batch):
                    best=max(choices,key=lambda v:(v[2]-v[0])*(v[3]-v[1]),default=None)
                    boxes.append([np.nan]*4 if best is None else best[:4])
            crops,_=Evaluator.sync_crops(b,np.asarray(boxes,dtype=np.float32))
            if crops is not None:
                for arm in ("clean","original"):
                    rate,wave=wavfile.read(base/"formal/inputs"/s/(arm+".wav"))
                    assert rate==16000 and len(wave)==51200
                    result["sync_with_"+arm+"_audio"]=Evaluator.sync_score(scorer,crops,wave)["confidence"]
                assert abs(result["sync_with_original_audio"]-reference["original"]["sync"]["confidence"])<1e-5
            else:
                assert reference["original"]["sync"].get("confidence") is None
            save_json(output,result)
            print(s,flush=True)


if __name__=="__main__":
    main()
