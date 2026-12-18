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

style_order = ["GLH", "STN", "BAH", "ABD", "SPL", "BIO", "STH", "UNC", "MED", "DEN"]
media_colors = {
    "GLH": "#8d5b4c", "STN": "#8d5b4c", "BAH": "#8d5b4c",
    "ABD": "#2a6f97", "SPL": "#2a6f97", "BIO": "#2a6f97", "STH": "#2a6f97",
    "UNC": "#3a7d44", "MED": "#3a7d44", "DEN": "#3a7d44",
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

# --- Figure 2: Track 1 Imbalance Handling (RandomForest 5-Fold CV & SGD-SVM) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.65), dpi=300)

# Panel A: RandomForest 5-Fold CV
rf_strats = ["Baseline", "Class\nWeight", "Style\nUnder.", "SMOTE\n(Tail)"]
rf_acc = [0.7754, 0.4828, 0.7960, 0.7870]
rf_mf1 = [0.6314, 0.4312, 0.6732, 0.7013]
rf_tail = [0.6221, 0.4452, 0.6662, 0.7198]
x1 = np.arange(len(rf_strats))
w = 0.25

for offset, vals_g, lbl, col in [
    (-w, rf_acc, "Overall Acc", "#1f3b5c"),
    (0.0, rf_mf1, "Macro-F1", "#e09f3e"),
    (w, rf_tail, "Tail F1", "#c1121f"),
]:
    bs = ax1.bar(x1 + offset, vals_g, w, label=lbl, color=col)
    for b in bs:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4)

ax1.set_ylim(0.35, 0.88)
ax1.set_xticks(x1)
ax1.set_xticklabels(rf_strats)
ax1.set_ylabel("Score")
ax1.set_title("(a) Random Forest (5-Fold CV)", fontweight="bold")
ax1.grid(axis="y", linestyle=":", alpha=0.45)

# Panel B: SGD-SVM (80/20 Stratified)
sgd_strats = ["Base.", "Class\nWt.", "Style\nUnder.", "SMOTE", "Safe\nAug.", "Hybrid"]
sgd_acc = [0.7941, 0.7736, 0.7903, 0.8016, 0.7960, 0.7916]
sgd_mf1 = [0.6595, 0.7206, 0.6869, 0.7210, 0.6826, 0.6974]
sgd_tail = [0.6491, 0.7231, 0.6807, 0.7304, 0.6788, 0.6871]
x2 = np.arange(len(sgd_strats))

for offset, vals_g, lbl, col in [
    (-w, sgd_acc, "Overall Acc", "#1f3b5c"),
    (0.0, sgd_mf1, "Macro-F1", "#e09f3e"),
    (w, sgd_tail, "Tail F1", "#c1121f"),
]:
    bs = ax2.bar(x2 + offset, vals_g, w, label=lbl, color=col)
    for b in bs:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=6.0)

ax2.set_ylim(0.55, 0.88)
ax2.set_xticks(x2)
ax2.set_xticklabels(sgd_strats)
ax2.set_title("(b) SGD Linear SVM (80/20 Split)", fontweight="bold")
ax2.grid(axis="y", linestyle=":", alpha=0.45)

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=7.5, bbox_to_anchor=(0.5, 1.03))
plt.tight_layout(rect=[0, 0, 1, 0.94], pad=0.6)
fig2_path = os.path.join(out_dir, "fig2_track1_preliminary.png")
plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
plt.close()

# --- Figure 3: Track 2 LOSO Comparison (HOG vs ConvNeXt-B vs DINOv2 on LinearSVC) ---
styles = ["ABD", "BAH", "BIO", "DEN", "GLH", "MED", "SPL", "STH", "STN", "UNC", "Mean"]
hog_acc = [0.7071, 0.3278, 0.5597, 0.6413, 0.6906, 0.6994, 0.6723, 0.6332, 0.5574, 0.2980, 0.5787]
cnx_acc = [0.7743, 0.2833, 0.5554, 0.7325, 0.7333, 0.7073, 0.8010, 0.8246, 0.5890, 0.2998, 0.6300]
dino_acc = [0.7617, 0.3222, 0.6114, 0.7511, 0.7055, 0.6597, 0.7762, 0.8246, 0.5480, 0.3354, 0.6296]

x3 = np.arange(len(styles))
w3 = 0.26

fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=300)
ax.bar(x3 - w3, hog_acc, w3, label="HOG (1,764-dim) + LinearSVC", color="#6c757d")
ax.bar(x3, cnx_acc, w3, label="ConvNeXt-B (Frozen, 1,024-dim) + LinearSVC", color="#2a6f97")
ax.bar(x3 + w3, dino_acc, w3, label="DINOv2 (Frozen, 768-dim) + LinearSVC", color="#c1121f")

ax.axvline(9.5, color="#333333", linestyle="--", linewidth=0.8, alpha=0.7)
ax.set_ylim(0.0, 0.96)
ax.set_xticks(x3)
ax.set_xticklabels(styles)
ax.set_ylabel("Unseen-Style Accuracy")
ax.set_title("Track 2 (LOSO): Hand-Crafted HOG vs. Frozen Pretrained Embeddings on LinearSVC", fontweight="bold")
ax.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, fontsize=6.9)
ax.grid(axis="y", linestyle=":", alpha=0.45)

plt.tight_layout(pad=0.6)
fig3_path = os.path.join(out_dir, "fig3_track2_loso.png")
plt.savefig(fig3_path, dpi=300, bbox_inches="tight")
plt.close()

print("Generated:", fig1_path, fig2_path, fig3_path)
