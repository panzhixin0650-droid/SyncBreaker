"""Isolate the antialias flag in FID preprocessing on frozen CelebA-HQ video frames."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("trial", type=Path)
    args = cli.parse_args()
    trial = args.trial.resolve()
    sys.path.insert(0,str(trial/"runtime"))
    from pytorch_fid.inception import InceptionV3
    from syncbreaker.aggregate import fid_from_features
    torch.set_num_threads(5)
    torch.hub.set_dir(str(trial/"runtime/.cache/torch/hub"))
    net=InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]],resize_input=False).eval()
    study=trial/"paper-alignment"
    ids=[s for s in json.loads((trial/"formal/inputs/ids.json").read_text()) if s.startswith("celeb_")]
    assert len(ids)==50
    arms = ("clean","original")
    values = {arm:[] for arm in arms}
    parity = {}
    with torch.inference_mode():
        for s in ids:
            for arm in arms:
                folder=study/"native"/s/arm
                source=np.load(folder/"frames.npy",mmap_mode="r")
                base=np.load(folder/"features.npy")
                assert source.shape==(80,512,512,3) and base.shape==(80,2048)
                dest=folder/"features-bilinear-antialias.npy"
                if not dest.exists() or s==ids[0]:
                    output=[]
                    for i in range(0,80,8):
                        x=torch.from_numpy(np.array(source[i:i+8])).permute(0,3,1,2).float()/255
                        def extract(aa):
                            resized=F.interpolate(x,size=(299,299),mode="bilinear",align_corners=False,antialias=aa)
                            return net(resized)[0].flatten(1).numpy()
                        if i==0 and s==ids[0]:
                            check=extract(False)
                            parity[arm]=float(np.max(np.abs(check-base[:8])))
                            np.testing.assert_allclose(check,base[:8],atol=1e-4,rtol=1e-4)
                        output.append(extract(True))
                    features=np.concatenate(output)
                    assert np.isfinite(features).all() and features.shape==base.shape
                    tmp=dest.with_suffix(".partial")
                    with tmp.open("wb") as f:
                        np.save(f,features)
                    tmp.replace(dest)
                values[arm].append(np.load(dest))
    pooled={arm:np.concatenate(values[arm]) for arm in arms}
    base=json.loads((study/"native-fid.json").read_text())["celeb_"]["native_clean_vs_native_protected"]
    alternate=fid_from_features(pooled["clean"],pooled["original"])
    result={"n_pairs":50,"pooled_frames_per_side":4000,"standard_fid":base,
            "bilinear_antialias_true_fid":alternate,"change":alternate-base,
            "first_batch_parity_max_absolute_feature_difference":parity,
            "scope":"Same 512px RGB frames and Inception weights; only bilinear resize antialias changes. Secondary sensitivity test."}
    (study/"fid-resize.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
