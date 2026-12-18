"""Fig 5: where the lab-tested FAN1 variants land among all 340 FAN1 missense variants.
In: outputs/fan1_mcallister_check.csv (from fan1_check.py). Out: outputs/fig5_fan1_lab_variants.png"""
import os
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
c = pd.read_csv(f"{HERE}/outputs/fan1_mcallister_check.csv")
order = ["Our model, Evo 2 only", "Our model, all inputs", "EVEE", "AlphaMissense", "CADD", "REVEL", "PolyPhen-2", "SIFT"]
style = {"R377W": ("#1f5fbf", "o"), "R507H": ("#1f5fbf", "s"), "R982C": ("#1f5fbf", "^"), "K794R": ("#9a9a9a", "D")}

fig, ax = plt.subplots(figsize=(8, 4.6))
for i, m in enumerate(order):
    ax.axhline(i, color="#eeeeee", lw=1, zorder=0)
    for v, (col, mk) in style.items():
        p = c[(c.method == m) & (c.variant == v)].percentile.iloc[0]
        ax.scatter(p, i, color=col, marker=mk, s=55, zorder=3, label=v if i == 0 else None)
ax.set_yticks(range(len(order)), order)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Percentile among all 340 FAN1 missense variants (100 = looks most damaging)")
ax.set_title("Our model flags R982C and R377W but not R507H\n(model trained without any FAN1 variant)", fontsize=11, loc="left")
ax.legend(title="Blue = early onset, much less nuclease activity; grey = late onset", fontsize=8,
          title_fontsize=8, loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0, -0.38))
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f"{HERE}/outputs/fig5_fan1_lab_variants.png", dpi=180)
print("saved")
