import os
import zipfile
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(BASE_DIR, "figures")
os.makedirs(out_dir, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# --- Figure 1: MMM Long-Tail Class Distribution & 10-Style Breakdown ---
zip_path = os.environ.get(
    "MMM_DATA_PATH",
    os.path.join(os.path.dirname(BASE_DIR), "data", "MMM.zip"),
)
label_counts = Counter()
style_counts = Counter()

with zipfile.ZipFile(zip_path, "r") as z:
    for info in z.infolist():
        if info.is_dir():
            continue
        parts = info.filename.split("/")
        if len(parts) < 3:
            continue
        style = parts[1]
        base = os.path.splitext(parts[-1])[0]
        cls = base.split("_")[-1]
        style_counts[style] += 1
        label_counts[cls] += 1

counts_sorted = sorted(label_counts.values(), reverse=True)
ranks = np.arange(1, len(counts_sorted) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0]})

# Panel A: Long-tail curve (log scale)
ax1.plot(ranks, counts_sorted, color="#1f3b5c", linewidth=1.6)
ax1.fill_between(ranks, counts_sorted, 1, where=[c >= 50 for c in counts_sorted], color="#2a6f97", alpha=0.30, label="Head (50+, 53 cls)")
ax1.fill_between(ranks, counts_sorted, 1, where=[20 <= c < 50 for c in counts_sorted], color="#e09f3e", alpha=0.35, label="Medium (20-49, 65 cls)")
ax1.fill_between(ranks, counts_sorted, 1, where=[5 <= c < 20 for c in counts_sorted], color="#c1121f", alpha=0.28, label="Tail (5-19, 338 cls)")
ax1.fill_between(ranks, counts_sorted, 1, where=[c < 5 for c in counts_sorted], color="#6c757d", alpha=0.25, label="Excluded (<5, 60 cls)")

ax1.axhline(50, color="#2a6f97", linestyle="--", linewidth=0.8, alpha=0.8)
ax1.axhline(20, color="#e09f3e", linestyle="--", linewidth=0.8, alpha=0.8)
ax1.axhline(5, color="#c1121f", linestyle="--", linewidth=0.8, alpha=0.8)
ax1.set_yscale("log")
ax1.set_xlim(1, len(counts_sorted))
ax1.set_ylim(1, 1500)
ax1.set_xlabel("Gardiner Class Rank (Sorted by Frequency)")
ax1.set_ylabel("Images per Class (Log Scale)")
ax1.set_title("(a) Long-Tail Class Distribution (516 Classes)", fontweight="bold")
ax1.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.2)
ax1.grid(axis="y", linestyle=":", alpha=0.45)

# Panel B: 10 Styles grouped by medium
style_order = ["GLH", "STN", "BAH", "ABD", "SPL", "BIO", "STH", "UNC", "MED", "DEN"]
media_colors = {
    "GLH": "#8d5b4c", "STN": "#8d5b4c", "BAH": "#8d5b4c",  # Physical/Stone
    "ABD": "#2a6f97", "SPL": "#2a6f97", "BIO": "#2a6f97", "STH": "#2a6f97",  # Handwritten
    "UNC": "#3a7d44", "MED": "#3a7d44", "DEN": "#3a7d44",  # Printed/Digital
}
vals = [style_counts[s] for s in style_order]
cols = [media_colors[s] for s in style_order]

bars = ax2.barh(style_order[::-1], vals[::-1], color=cols[::-1], edgecolor="none", height=0.72)
for b in bars:
    w = b.get_width()
    ax2.text(w + 55, b.get_y() + b.get_height() / 2, f"{int(w):,}", va="center", ha="left", fontsize=7.2)

ax2.set_xlim(0, 4850)
ax2.set_xlabel("Number of Images")
ax2.set_title("(b) Image Count Across 10 Writing Styles", fontweight="bold")
ax2.grid(axis="x", linestyle=":", alpha=0.45)

legend_patches = [
    mpatches.Patch(color="#8d5b4c", label="Physical / Stone"),
    mpatches.Patch(color="#2a6f97", label="Handwritten"),
    mpatches.Patch(color="#3a7d44", label="Printed / Digital"),
]
ax2.legend(handles=legend_patches, loc="lower right", frameon=True, framealpha=0.9, fontsize=7.2)

plt.tight_layout(pad=0.8)
fig1_path = os.path.join(out_dir, "fig1_dataset_distribution.png")
plt.savefig(fig1_path, dpi=300, bbox_inches="tight")
plt.close()

# --- Figure 2: Preliminary Track 1 Results (Overall Acc vs Macro-F1 vs Tail F1) ---
strategies = [
    "Baseline",
    "Class\nWeights",
    "Style\nUndersamp.",
    "SMOTE\n(Tail)",
    "Safe Aug.\n(Tail)",
    "Hybrid\n(Style+Aug)",
]
overall_acc = [0.7941, 0.7736, 0.7903, 0.8016, 0.7960, 0.7916]
macro_f1 = [0.6595, 0.7206, 0.6869, 0.7210, 0.6826, 0.6974]
tail_f1 = [0.6491, 0.7231, 0.6807, 0.7304, 0.6788, 0.6871]

x = np.arange(len(strategies))
width = 0.25

fig, ax = plt.subplots(figsize=(6.8, 2.65), dpi=300)
b1 = ax.bar(x - width, overall_acc, width, label="Overall Accuracy", color="#1f3b5c")
b2 = ax.bar(x, macro_f1, width, label="Macro-F1 (456 Classes)", color="#e09f3e")
b3 = ax.bar(x + width, tail_f1, width, label="Tail F1 (5-19 Samples)", color="#c1121f")

for bars_group in (b1, b2, b3):
    for b in bars_group:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)

ax.set_ylim(0.55, 0.87)
ax.set_xticks(x)
ax.set_xticklabels(strategies)
ax.set_ylabel("Score")
ax.set_title("Preliminary Track 1 (HOG + SGD Linear SVM): Accuracy vs. Macro-F1 and Tail F1", fontweight="bold")
ax.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.9, fontsize=7.5)
ax.grid(axis="y", linestyle=":", alpha=0.45)

plt.tight_layout(pad=0.6)
fig2_path = os.path.join(out_dir, "fig2_track1_preliminary.png")
plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
plt.close()

print("Generated:", fig1_path, fig2_path)
