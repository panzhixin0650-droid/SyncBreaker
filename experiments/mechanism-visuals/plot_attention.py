"""Render publication-grade CAF Cross-Attention Spatial Variance Heatmaps (Paper Fig. 4 + Channel)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCRATCH = Path(__file__).resolve().parents[2] / "results"
ROOT = Path(__file__).resolve().parents[2] / "results"
FE_PAPER = ROOT / "frontend/assets/paper"
PPT_OUT = ROOT / "output/ppt-figures"
FE_PAPER.mkdir(parents=True, exist_ok=True)
PPT_OUT.mkdir(parents=True, exist_ok=True)

npz = np.load(SCRATCH / "attention_maps.npz")
meta = json.loads((SCRATCH / "attention_meta.json").read_text())
portrait = Image.open(ROOT / "frontend/assets/dataset-factorial/paper/clean.png").convert("RGB")
portrait_128 = np.asarray(portrait.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
gray_bg = np.mean(portrait_128, axis=-1, keepdims=True) * 0.62 + 0.12
base_rgb = np.repeat(gray_bg, 3, axis=-1)

stages = [
    (850, "down_0_lip", "早期粗轮廓阶段\nt = 850 · down_0_lip"),
    (550, "mid_0_lip", "中期全局表情阶段\nt = 550 · mid_0_lip"),
    (250, "up_2_lip", "中后期口型收敛\nt = 250 · up_2_lip"),
    (50, "up_3_lip", "晚期精细唇形阶段\nt = 50 · up_3_lip"),
]
rows = [
    ("clean", "未保护原始语音\n（唇部注意力显著聚焦）"),
    ("caf_direct", "原 CAF · 发布前\n（空间方差被显著压平）"),
    ("caf_resampled", "原 CAF · 8kHz 重采样后\n（高频滤除，注意力反弹 91–97%）"),
    ("dual_resampled", "双路径优化 · 8kHz 重采样后\n（重采样后仍维持方差抑制）"),
]

# Per-column shared dynamic range [min_col, clean_99th_col] so suppression & rebound are visually faithful!
col_ranges = {}
for t, target, _ in stages:
    all_vals = np.concatenate([npz[f"{r}_{t}_{target}"].ravel() if False else npz[f"{r}_t{t}_{target}"].ravel() for r, _ in rows])
    clean_map = npz[f"clean_t{t}_{target}"]
    vmin = float(np.percentile(all_vals, 5))
    vmax = float(np.percentile(clean_map, 99.2))
    col_ranges[(t, target)] = (vmin, vmax)

cmap = plt.get_cmap("turbo")
fig, axes = plt.subplots(4, 4, figsize=(11.8, 10.6))
fig.patch.set_facecolor("#ffffff")

for r_idx, (r_key, r_label) in enumerate(rows):
    for c_idx, (t, target, c_title) in enumerate(stages):
        ax = axes[r_idx, c_idx]
        m = npz[f"{r_key}_t{t}_{target}"]
        vmin, vmax = col_ranges[(t, target)]
        norm = np.clip((m - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
        # Smooth upsample slightly via PIL bilinear to match 256x256 portrait cleanly
        norm_img = Image.fromarray((norm * 255).astype(np.uint8)).resize((256, 256), Image.Resampling.BILINEAR)
        norm_256 = np.asarray(norm_img, dtype=np.float32) / 255.0
        bg_256 = np.asarray(portrait.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        bg_dim = np.repeat(np.mean(bg_256, axis=-1, keepdims=True) * 0.58 + 0.10, 3, axis=-1)
        heat_rgb = cmap(norm_256)[..., :3]
        alpha = np.clip(0.28 + 0.64 * (norm_256 ** 0.8), 0.0, 0.92)[..., None]
        blended = np.clip(bg_dim * (1.0 - alpha) + heat_rgb * alpha, 0.0, 1.0)
        ax.imshow(blended)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#d9e1ed")
            sp.set_linewidth(1.0)

        var_e4 = meta[r_key][f"t{t}_{target}"]["mean_spatial_variance"] * 1e4
        clean_e4 = meta["clean"][f"t{t}_{target}"]["mean_spatial_variance"] * 1e4
        if r_key == "clean":
            tag = f"Var = {var_e4:.2f}e-4"
            badge_bg = "#152e50"
        else:
            pct = (var_e4 / clean_e4 - 1.0) * 100.0
            tag = f"Var = {var_e4:.2f} ({pct:+.0f}%)"
            badge_bg = "#1c6648" if pct <= -18.0 else "#a64327"
        ax.text(0.04, 0.05, tag, transform=ax.transAxes, fontsize=8.6, fontweight="bold",
                color="#ffffff", bbox=dict(boxstyle="round,pad=0.24", facecolor=badge_bg, edgecolor="none", alpha=0.88))

        if r_idx == 0:
            ax.set_title(c_title, fontsize=10.2, fontweight="bold", color="#152e50", pad=8)
        if c_idx == 0:
            ax.set_ylabel(r_label, fontsize=9.8, fontweight="bold", color="#152e50", labelpad=10)

fig.suptitle("Hallo 音频跨注意力空间方差热图实测（论文图 4 机理复现 + 8 kHz 重采样与双路径对照）",
             fontsize=13.2, fontweight="bold", color="#152e50", y=0.985)
fig.subplots_adjust(left=0.17, right=0.98, top=0.91, bottom=0.05, wspace=0.06, hspace=0.08)

cax = fig.add_axes([0.32, 0.018, 0.48, 0.013])
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
cb.set_ticks([0.0, 0.5, 1.0])
cb.set_ticklabels(["低空间响应（注意力均匀分散，口型失去语音引导）", "中等", "高空间响应（注意力聚焦唇部/面部）"])
cb.ax.tick_params(labelsize=8.5, colors="#546882")

fig.savefig(FE_PAPER / "caf-attention-heatmap.png", dpi=190)
fig.savefig(PPT_OUT / "caf-attention-heatmap-hd.png", dpi=300)
print("SAVED_ATTENTION_HEATMAP")
