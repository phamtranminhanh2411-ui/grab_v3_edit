import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUTPUT_DIR = os.path.join("04_modeling_and_ablation", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#EBF3FA", ec="#2B5B84", lw=1.5, title_size=9.5, sub_size=8.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#1A1A1A")
        ax.text(x + w / 2, y + h * 0.34, subtitle, ha="center", va="center",
                fontsize=sub_size, color="#333333", linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#1A1A1A")


def draw_arrow(ax, x1, y1, x2, y2, color="#333333", ls="-", lw=1.4):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls)
    )


fig, ax = plt.subplots(figsize=(13.2, 7.4))
ax.set_xlim(0, 13.2)
ax.set_ylim(0, 7.4)
ax.axis("off")

ax.text(6.6, 7.05, "Proposed SE-MTL Architecture (Upgraded from DeepMTL 192–128–Res128–64)",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#111111")

# Column 1: Inputs (No SOURCE_PLATFORM)
draw_box(ax, 0.3, 4.4, 2.5, 1.5, "Text Stream (Fold-Fit)",
         "TF-IDF (1–2 grams, 12k)\n→ TruncatedSVD (64-d)", fc="#EEF6FF", ec="#1D4E89")
draw_box(ax, 0.3, 2.3, 2.5, 1.65, "Structured Stream (Fold-Fit)",
         "11 Scaled Indicators (L06–L19)\n+ One-Hot L02, L05\n(NO Source Platform!)", fc="#EEF6FF", ec="#1D4E89")
draw_box(ax, 0.3, 0.45, 2.5, 1.25, "Reliability Metadata",
         "L22 Confidence + L23 Ambiguity\n+ Human Adjudication → w_i", fc="#FFF8E7", ec="#B87300")

# Column 2: Shared Backbone
draw_box(ax, 3.4, 2.55, 2.55, 3.1, "Shared Backbone\n(Upgraded DeepMTL)",
         "Concat [Text 64-d, Struct]\n↓\nLinear(d→192) + LN + GELU\n↓\nLinear(192→128) + ResBlock(128)\n↓\nLinear(128→64) → h_shared",
         fc="#F3F0FF", ec="#5A3E9E", sub_size=7.8)

draw_arrow(ax, 2.82, 5.15, 3.38, 4.6)
draw_arrow(ax, 2.82, 3.1, 3.38, 3.6)

# Column 3 Top: Module 2 (Evidence-Aware Heads)
draw_box(ax, 6.65, 5.1, 2.9, 1.25, "Module 2: Head 1 (Evidence-Tier)",
         "4-Class Softmax (Focal CE)\nNoSig | Report | Call | Self-Part", fc="#E9F7EF", ec="#1E7E34")
draw_box(ax, 6.65, 3.7, 2.9, 1.05, "Head 2: Collective Action",
         "Binary Sigmoid (Weighted BCE)\ny_collective", fc="#E9F7EF", ec="#1E7E34")
draw_box(ax, 6.65, 2.4, 2.9, 1.05, "Head 3: Economic Impact",
         "Binary Sigmoid (Weighted BCE)\ny_economic", fc="#E9F7EF", ec="#1E7E34")

# Column 3 Bottom: Module 1 (Source-Aware GRL)
draw_box(ax, 6.65, 0.5, 2.9, 1.4, "Module 1: Source-Aware GRL",
         "Gradient Reversal Layer (-α)\n→ Source Discriminator (9 cls)\n(Ganin et al., 2016)", fc="#FDECEC", ec="#C0392B")

draw_arrow(ax, 5.97, 4.6, 6.63, 5.7)
draw_arrow(ax, 5.97, 4.1, 6.63, 4.22)
draw_arrow(ax, 5.97, 3.6, 6.63, 2.92)
draw_arrow(ax, 5.97, 2.85, 6.63, 1.35, color="#C0392B", ls="--", lw=1.6)
ax.text(6.1, 1.75, "GRL\n(-α)", fontsize=8.2, color="#C0392B", fontweight="bold", ha="center")

# Column 4: Module 3 (Dual Uncertainty Loss) & Outputs
draw_box(ax, 10.25, 2.75, 2.65, 3.25, "Module 3: Dual\nUncertainty Loss",
         "Record Weighting (w_i)\n+\nHomoscedastic Task Weights\nexp(-s_t)·L_t + 0.5·s_t\n(Kendall et al., 2018)\nMinimax Objective:\nmin L_MTL − λ·L_dom",
         fc="#FFF3CD", ec="#B87300", sub_size=7.8)

draw_box(ax, 10.25, 0.5, 2.65, 1.45, "Hierarchical Outputs",
         "p_driver = p(Call) + p(Self-Part)\np_any = 1 − p(NoSig)\nSaved OOF → Paired Bootstrap",
         fc="#E8F8F5", ec="#117864", sub_size=7.8)

draw_arrow(ax, 9.57, 5.65, 10.23, 5.1)
draw_arrow(ax, 9.57, 4.22, 10.23, 4.35)
draw_arrow(ax, 9.57, 2.92, 10.23, 3.55)
draw_arrow(ax, 9.57, 1.25, 10.23, 2.95, color="#C0392B", ls="--", lw=1.4)

# Reliability metadata dotted route (clean, no overlap)
ax.plot([2.82, 5.85, 5.85, 9.9, 9.9, 10.23], [1.05, 1.05, 0.18, 0.18, 3.2, 3.2],
        color="#B87300", lw=1.3, ls=":")
ax.annotate("", xy=(10.24, 3.2), xytext=(10.05, 3.2),
            arrowprops=dict(arrowstyle="-|>", color="#B87300", lw=1.3))
ax.text(4.35, 0.34, "Sample reliability weights w_i", fontsize=8, color="#8A5600", style="italic")

draw_arrow(ax, 11.58, 2.73, 11.58, 1.97, color="#117864", lw=1.5)

out_path = os.path.join(OUTPUT_DIR, "se_mtl_architecture.png")
plt.tight_layout()
plt.savefig(out_path, dpi=300)
plt.close()
print(f"Đã xuất sơ đồ kiến trúc SE-MTL thành công tại: {out_path}")