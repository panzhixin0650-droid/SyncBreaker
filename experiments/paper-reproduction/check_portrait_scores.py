"""Independent measurement of archived, unscaled portraits in RGB pixel space."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch


def load_pixels(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def measures(a, b):
    mse = np.mean((a - b) ** 2)
    assert mse > 0
    def local(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]
    x, y = local(a), local(b)
    vx, vy = local(a * a) - x * x, local(b * b) - y * y
    cov = local(a * b) - x * y
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2*x*y + c1) * (2*cov + c2)) / ((x*x + y*y + c1) * (vx + vy + c2))
    return {"psnr": float(10 * np.log10(255**2 / mse)), "ssim": float(ssim.mean()),
            "mse_levels_squared": float(mse)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paper", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    manifest = json.loads((a.paper / "data/manifest.json").read_text())
    official = json.loads((a.trial / "formal/formal_scores.json").read_text())["per_sample"]
    choices = {"test": ("final_midpoint_full_audio", "final_gentler_full_audio"),
               "dev": ("refine_mis_halfstep", "resp_mis_step08", "gentler_full_audio",
                       "midpoint_step_mis_gentler", "larger_step_mis_gentler")}
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    summary, cases = {}, {}
    lum = np.array([0.299, 0.587, 0.114])
    for split, configs in choices.items():
        for config in configs:
            rows = {}
            for case in (c for c in manifest if c["split"] == split):
                s = case["id"]
                path = a.paper / "outputs" / config / s / "mis"
                original = load_pixels(case["image"])
                png = load_pixels(path / "image.png")
                checkpoint = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=True)
                assert checkpoint["step"] == 100
                floating = checkpoint["value"].reshape(3,512,512).permute(1,2,0).numpy().astype(np.float64) * 255
                # Compare with the actual float32 rounding performed by the archived writer.
                serialized = np.rint(floating.astype(np.float32)).clip(0,255)
                assert np.array_equal(serialized, png), (config, s)
                rgb = measures(original, png)
                row = {"rgb": rgb, "before_png_rounding": measures(original, floating),
                       "luminance_sensitivity": measures(original @ lum, png @ lum),
                       "linf_levels": float(np.abs(original-png).max())}
                assert row["linf_levels"] <= 16
                if config == "final_midpoint_full_audio":
                    prior = official[s]["original"]
                    row["absolute_error_vs_saved"] = {"psnr": abs(rgb["psnr"]-prior["i_psnr"]),
                                                      "ssim": abs(rgb["ssim"]-prior["i_ssim"])}
                rows[s] = row
            cases[config] = rows
            summary[config] = {}
            for prefix in ("celeb_", "hdtf_"):
                records = [v for k,v in rows.items() if k.startswith(prefix)]
                assert len(records) == (50 if split == "test" else 4)
                group = {"n": len(records), "split": split}
                for space in ("rgb", "before_png_rounding", "luminance_sensitivity"):
                    group[space] = {k: float(np.mean([r[space][k] for r in records])) for k in records[0][space]}
                if "absolute_error_vs_saved" in records[0]:
                    group["max_abs_error_vs_saved"] = {k:max(r["absolute_error_vs_saved"][k] for r in records)
                                                       for k in ("psnr","ssim")}
                summary[config][prefix] = group
            print(config, {k:v["rgb"] for k,v in summary[config].items()}, flush=True)
    a.destination.write_text(json.dumps({"primary_definition":"Full-range RGB, per-portrait PSNR; 11x11 Gaussian SSIM, sigma=1.5; average over portraits.",
        "sensitivity_only":"Luminance and floating checkpoint values are reported separately from the RGB PNG primary definition.",
        "groups":summary, "per_sample":cases}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
