"""Describe how the same RGB SSIM measure varies with clean-image detail."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from check_portrait_scores import measures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    root = args.trial / "paper-alignment"
    media = args.trial / "formal/inputs"
    ids = json.loads((media / "ids.json").read_text())
    primary = json.loads((root / "portraits.json").read_text())["groups"]["final_midpoint_full_audio"]
    cv2.setNumThreads(1)
    bins = ["below_5", "5_to_below_15", "at_least_15"]
    luma = np.array([0.299, 0.587, 0.114])
    def gaussian(array):
        return cv2.GaussianBlur(array,(11,11),1.5)[5:-5,5:-5]
    def pooled_gray(rgb):
        values = rgb @ luma
        return values.reshape(256,2,256,2).mean(axis=(1,3))
    groups = {}
    for prefix in ("celeb_", "hdtf_"):
        grouped = np.zeros((3,2),dtype=np.float64)
        count = 0
        half_resolution_gray_scores = []
        for sample in (s for s in ids if s.startswith(prefix)):
            a,b = [np.asarray(Image.open(media/sample/(arm+".png")).convert("RGB"),dtype=np.float64)
                   for arm in ("clean","original")]
            x,y = gaussian(a),gaussian(b)
            va,vb,cov = gaussian(a*a)-x*x,gaussian(b*b)-y*y,gaussian(a*b)-x*y
            lum_term = (2*x*y + 2.55**2)/(x*x + y*y + 2.55**2)
            contrast_term = (2*cov + 7.65**2)/(va+vb+7.65**2)
            ssim = np.mean(lum_term * contrast_term,axis=2)
            gray = a@luma
            half_resolution_gray_scores.append(measures(pooled_gray(a),pooled_gray(b))["ssim"])
            sd = np.sqrt(np.maximum(0,gaussian(gray*gray)-gaussian(gray)**2))
            levels = np.digitize(sd,[5,15])
            assert levels.shape == ssim.shape == (502,502)
            for i in range(3):
                mask = levels == i
                grouped[i] += [mask.sum(),ssim[mask].sum()]
            count += 1
        measured = grouped[:,1].sum()/grouped[:,0].sum()
        assert count==50 and abs(measured-primary[prefix]["rgb"]["ssim"])<1e-10
        groups[prefix] = {"n":count,"rgb_ssim":measured,
                          "gray_ssim_after_2_by_2_mean_pooling":float(np.mean(half_resolution_gray_scores)),
                          "bins":{
            k:{"area_share":n/grouped[:,0].sum(),"ssim":total/n}
            for k,(n,total) in zip(bins,grouped)}}
    pooled = {k: np.mean([g["bins"][k]["area_share"] for g in groups.values()]) for k in bins}
    for group in groups.values():
        group["ssim_at_pooled_texture_proportions"] = sum(pooled[k]*group["bins"][k]["ssim"] for k in bins)
    result = {"method":"Local clean luminance standard deviation in 8-bit intensity levels; Gaussian window 11x11, sigma 1.5. RGB SSIM averaged at positions within each group.",
              "separate_scale_sensitivity":"Wang et al. recommend 2x2 local averaging and decimation for 512px inputs. Reported here with floating grayscale luminance and an 11x11 window; the reproduction primary stays full-resolution RGB.",
              "scale_source":"https://ece.uwaterloo.ca/~z70wang/research/ssim/",
              "scope":"Descriptive sensitivity on the frozen reproduction samples. Author sample composition unknown.",
              "pooled_area_shares":pooled,"groups":groups}
    (root/"ssim-by-texture.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
