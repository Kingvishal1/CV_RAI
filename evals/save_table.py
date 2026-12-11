"""Generate a results table image from evals/results.json."""
import json
import sys
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'monospace'

# Allow specifying input JSON and output PNG via args
json_path = sys.argv[1] if len(sys.argv) > 1 else "evals/results.json"
out_path = sys.argv[2] if len(sys.argv) > 2 else json_path.replace(".json", "_table.png")

with open(json_path) as f:
    data = json.load(f)

# Build table rows from best_by_j
rows = []
for entry in data["best_by_j"]:
    rows.append([
        entry["method"],
        entry["difficulty"],
        f"{entry['threshold']}" if "Adaptive" not in entry["method"] else "-",
        f"{entry['tpr']:.3f}",
        f"{entry['fpr']:.3f}",
        f"{entry['j']:.3f}",
        f"{entry['iou']:.3f}",
        f"{entry['dice']:.3f}",
    ])

headers = ["Method", "Difficulty", "T", "TPR", "FPR", "J", "IoU", "Dice"]

# Compute Adaptive fine summary
adaptive_fine = [e for e in data["best_by_j"] if e["method"] == "Adaptive fine"]
af_summary = {}
for e in adaptive_fine:
    af_summary[e["difficulty"]] = e

avg_j = sum(e["j"] for e in adaptive_fine) / len(adaptive_fine)
avg_iou = sum(e["iou"] for e in adaptive_fine) / len(adaptive_fine)
avg_dice = sum(e["dice"] for e in adaptive_fine) / len(adaptive_fine)

# Create figure
fig, ax = plt.subplots(figsize=(16, 14))
ax.axis('off')
ax.set_title("Segmentation Evaluation — Best Results by Youden's J",
             fontsize=16, fontweight='bold', pad=20)

# Color rows: adaptive methods get light blue background
cell_colors = []
for row in rows:
    if "Adaptive fine" == row[0]:
        cell_colors.append(["#d4edda"] * len(headers))  # green highlight for best
    elif "Canny+Adaptive" in row[0]:
        cell_colors.append(["#f3e8ff"] * len(headers))  # light purple for combined
    elif "Adaptive" in row[0]:
        cell_colors.append(["#dbeafe"] * len(headers))  # light blue
    elif "Canny" in row[0]:
        cell_colors.append(["#fef3c7"] * len(headers))  # light yellow for canny
    else:
        cell_colors.append(["#f8f9fa"] * len(headers))  # light gray

table = ax.table(
    cellText=rows,
    colLabels=headers,
    cellColours=cell_colors,
    colColours=["#343a40"] * len(headers),
    loc='upper center',
    cellLoc='center',
)

# Style header
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_text_props(color='white', fontweight='bold', fontsize=10)
        cell.set_height(0.04)
    else:
        cell.set_text_props(fontsize=9)
        cell.set_height(0.03)
    cell.set_edgecolor('#dee2e6')

# Set column widths
col_widths = [0.22, 0.10, 0.05, 0.08, 0.08, 0.08, 0.08, 0.08]
for (row, col), cell in table.get_celld().items():
    cell.set_width(col_widths[col])

# Add summary text at bottom
summary_text = (
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    "  BEST METHOD: Adaptive fine (HSV, per-image threshold via RANSAC inlier ratio)\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    f"  Easy:    J = {af_summary['Easy']['j']:.3f}   IoU = {af_summary['Easy']['iou']:.3f}   Dice = {af_summary['Easy']['dice']:.3f}\n"
    f"  Medium:  J = {af_summary['Medium']['j']:.3f}   IoU = {af_summary['Medium']['iou']:.3f}   Dice = {af_summary['Medium']['dice']:.3f}\n"
    f"  Hard:    J = {af_summary['Hard']['j']:.3f}   IoU = {af_summary['Hard']['iou']:.3f}   Dice = {af_summary['Hard']['dice']:.3f}\n"
    "  ─────────────────────────────────────────────────────────────────────────\n"
    f"  Average: J = {avg_j:.3f}   IoU = {avg_iou:.3f}   Dice = {avg_dice:.3f}\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    "\n"
    "  Pipeline: Blur → HSV → loop S candidates [5,8,..,47] → morph → contour\n"
    "            → RANSAC ellipse (1500 iter, t=3.0) → pick best inlier ratio\n"
    "            → fill ellipse\n"
    "\n"
    "  Config:  H=80-130  V=20-240  mc=31  RANSAC iter=1500  thresh=3.0"
)

fig.text(0.08, 0.02, summary_text, fontsize=10, fontfamily='monospace',
         verticalalignment='bottom',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#f0f4f8', edgecolor='#adb5bd'))

plt.tight_layout(rect=[0, 0.18, 1, 1])
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved {out_path}")
