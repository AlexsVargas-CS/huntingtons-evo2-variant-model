"""Slide graphic: leave-one-gene-out rounds. Out: slide_training_split.png"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BG, CARD, CYAN, WHITE, MUTED, GREY = "#041828", "#08293f", "#2ec8e6", "#ffffff", "#9db4c6", "#5d7487"
GENES = ["HTT", "FAN1", "MSH3", "MLH1", "PMS1", "PMS2", "LIG1"]
HELD = ["FAN1", "MLH1", "MSH3", "PMS2"]  # one test gene per round

fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200)
fig.patch.set_facecolor(BG); ax.set_facecolor(BG); ax.axis("off")
ax.set_xlim(0, 100); ax.set_ylim(-8, 62)
ax.text(0, 60, "Each round hides one gene, then tests on it", fontsize=17, fontweight="bold", color=WHITE, va="top")
w, gap, x0 = 10.2, 1.3, 14
for r, held in enumerate(HELD):
    y = 42 - r * 11
    ax.text(0, y + 3.6, f"Round {r + 1}", fontsize=12, color=MUTED, va="center")
    for i, g in enumerate(GENES):
        test = g == held
        ax.add_patch(FancyBboxPatch((x0 + i * (w + gap), y), w, 7.2, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=CYAN if test else CARD, ec=CYAN if test else GREY, lw=1.5))
        ax.text(x0 + i * (w + gap) + w / 2, y + 3.6, g, ha="center", va="center", fontsize=11.5,
                fontweight="bold", color=BG if test else WHITE)
# legend
ax.add_patch(FancyBboxPatch((x0, -6), 3, 3.2, boxstyle="round,pad=0,rounding_size=0.6", fc=CARD, ec=GREY, lw=1.2))
ax.text(x0 + 4, -4.4, "Train (model learns from these)", fontsize=10.5, color=MUTED, va="center")
ax.add_patch(FancyBboxPatch((x0 + 40, -6), 3, 3.2, boxstyle="round,pad=0,rounding_size=0.6", fc=CYAN, ec=CYAN, lw=1.2))
ax.text(x0 + 44, -4.4, "Test (never seen in training)", fontsize=10.5, color=MUTED, va="center")
fig.savefig("slide_training_split.png", facecolor=BG, bbox_inches="tight", pad_inches=0.2)
print("done")
