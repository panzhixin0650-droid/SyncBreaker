"""Plot publication-grade 0-8 kHz adversarial perturbation spectrum mechanism chart."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCRATCH = Path(__file__).resolve().parents[2] / "results"
FE_OUT = Path(__file__).resolve().parents[2] / "results"
PPT_OUT = Path(__file__).resolve().parents[2] / "results"
FE_OUT.mkdir(parents=True, exist_ok=True)
PPT_OUT.mkdir(parents=True, exist_ok=True)

data = json.loads((SCRATCH / "spectra.json").read_text())
for k, v in data.items():
    print(f"=== {k} ({v['sample']}) ===")
    for m, st in v["stats"].items():
        print(f"  {m:16s}: >=4kHz={st['high_4k_ratio']*100:5.1f}%  <4kHz={st['low_4k_ratio']*100:5.1f}%  rms={st['rms']:.6f}")

# Average across the 3 showcase samples + paper_figure5 highlight
freqs_khz = np.array(data["paper"]["bins_hz"]) / 1000.0
keys = ["paper", "hdtf", "celeb"]


def to_db(arr_list, ref):
    mean_p = np.mean([np.array(data[k]["curves"][arr_list]) for k in keys], axis=0)
    return 10.0 * np.log10(np.maximum(mean_p, 1e-16) / ref)


ref_max = max(np.max(np.mean([data[k]["curves"]["caf_direct"] for k in keys], axis=0)), 1e-12)
c_caf_dir = to_db("caf_direct", ref_max)
c_caf_res = to_db("caf_resampled", ref_max)
c_dual_res = to_db("dual_resampled", ref_max)

hi_caf_dir = np.mean([data[k]["stats"]["caf_direct"]["high_4k_ratio"] for k in keys]) * 100
hi_caf_res = np.mean([data[k]["stats"]["caf_resampled"]["high_4k_ratio"] for k in keys]) * 100
rms_drop_caf = (1.0 - np.mean([data[k]["stats"]["caf_resampled"]["rms"] / data[k]["stats"]["caf_direct"]["rms"] for k in keys])) * 100
low_gain_dual = np.mean([
    (np.sum(data[k]["curves"]["dual_resampled"][:80]) / np.sum(data[k]["curves"]["caf_resampled"][:80]))
    for k in keys
])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1.55, 1.0]})
fig.patch.set_facecolor("#ffffff")

# Panel 1: 0-8 kHz PSD curve
ax1.axvspan(4.0, 8.0, color="#fbf3ed", alpha=0.9, label="8 kHz 窄带重采样阻带（≥ 4 kHz 被滤除）")
ax1.axvline(4.0, color="#a64327", linestyle="--", linewidth=1.5)
ax1.plot(freqs_khz, c_caf_dir, color="#546882", linewidth=1.8, linestyle=":", label=f"原 CAF · 发布前（≥4 kHz 占 {hi_caf_dir:.1f}%）")
ax1.plot(freqs_khz, c_caf_res, color="#a64327", linewidth=2.2, label=f"原 CAF · 8 kHz 重采样后（高频降至 {hi_caf_res:.2f}%）")
ax1.plot(freqs_khz, c_dual_res, color="#152e50", linewidth=2.3, label="双路径优化 · 8 kHz 重采样后（能量集中于通带）")

ax1.annotate("4 kHz 奈奎斯特截止线\n高频对抗扰动被一刀切光", xy=(4.02, -16), xytext=(4.55, -24),
             fontsize=9.5, color="#a64327", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffff", edgecolor="#e6c7b8", alpha=0.92),
             arrowprops=dict(arrowstyle="->", color="#a64327", lw=1.3))
ax1.set_xlim(0, 8.0)
ax1.set_ylim(-58, 4)
ax1.set_xlabel("频率 (kHz)", fontsize=10.5, color="#152e50")
ax1.set_ylabel("相对扰动功率谱密度 (dB)", fontsize=10.5, color="#152e50")
ax1.set_title("A. 对抗扰动频谱能量分布（0–8 kHz 实测均值）", fontsize=11.5, fontweight="bold", color="#152e50", pad=10)
ax1.grid(True, color="#e5ebf3", linewidth=0.8)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="#ffffff", edgecolor="#d9e1ed")

# Panel 2: Passband (<4 kHz) vs Stopband (>=4 kHz) energy share & surviving perturbation
labels = ["原 CAF\n发布前", "原 CAF\n重采样后", "双路径优化\n发布前", "双路径优化\n重采样后"]
low_vals = []
high_vals = []
base_total = np.mean([np.sum(data[k]["curves"]["caf_direct"]) for k in keys])
for mode in ["caf_direct", "caf_resampled", "dual_direct", "dual_resampled"]:
    l_e = np.mean([np.sum(data[k]["curves"][mode][:80]) for k in keys]) / base_total * 100
    h_e = np.mean([np.sum(data[k]["curves"][mode][80:]) for k in keys]) / base_total * 100
    low_vals.append(l_e)
    high_vals.append(h_e)

x = np.arange(len(labels))
w = 0.52
b1 = ax2.bar(x, low_vals, width=w, color="#152e50", label="< 4 kHz 通带有效能量")
b2 = ax2.bar(x, high_vals, width=w, bottom=low_vals, color="#d98a6c", label="≥ 4 kHz 高频能量（重采样易失）")
for i, (lv, hv) in enumerate(zip(low_vals, high_vals)):
    tot = lv + hv
    ax2.text(i, tot + 2.2, f"{tot:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#152e50")

ax2.set_ylim(0, max(low_vals[i] + high_vals[i] for i in range(4)) * 1.22)
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=9.5, color="#152e50")
ax2.set_ylabel("相对原 CAF 总扰动能量 (%)", fontsize=10.5, color="#152e50")
ax2.set_title("B. 重采样前后存留的对抗扰动能量拆解", fontsize=11.5, fontweight="bold", color="#152e50", pad=10)
ax2.grid(True, axis="y", color="#e5ebf3", linewidth=0.8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="#ffffff", edgecolor="#d9e1ed")

fig.tight_layout(pad=1.4)
fig.savefig(FE_OUT / "spectrum-mechanism.png", dpi=200)
fig.savefig(PPT_OUT / "spectrum-mechanism-hd.png", dpi=320)
print("SAVED_SPECTRUM_PLOT", low_vals, high_vals, "low_gain_dual:", round(float(low_gain_dual), 3), "rms_drop_caf:", round(float(rms_drop_caf), 2))
