"""Slide graphics in the deck's dark navy/cyan style. Out: 4 PNGs in this folder."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BG, CARD, CYAN, WHITE, MUTED, GREY = "#041828", "#08293f", "#2ec8e6", "#ffffff", "#9db4c6", "#5d7487"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": WHITE, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": WHITE, "axes.edgecolor": GREY})


def new(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    return fig, ax


# ---------- 1. Data funnel ----------
fig, ax = new(10, 4.2); ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
steps = [("4.25 million", "ClinVar variants in the\nEVEE dataset", 30, GREY),
         ("19,050", "variants in our\n7 HD genes", 24, GREY),
         ("9,058", "with clear labels:\n3,009 harmful\n6,049 harmless", 30, CYAN)]
x = 2
for i, (num, lab, w, col) in enumerate(steps):
    h = 30 - i * 5; y = (42 - h) / 2
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.5",
                                fc=CARD, ec=col, lw=2.5 if col == CYAN else 1.5))
    ax.text(x + w / 2, y + h * 0.66, num, ha="center", va="center", fontsize=24, fontweight="bold",
            color=CYAN if col == CYAN else WHITE)
    ax.text(x + w / 2, y + h * (0.24 if i == 2 else 0.30), lab, ha="center", va="center", fontsize=11, color=MUTED, linespacing=1.3)
    if i < 2:
        ax.add_patch(FancyArrowPatch((x + w + 0.8, 21), (x + w + 5.2, 21), arrowstyle="-|>", mutation_scale=22,
                                     color=CYAN, lw=2))
    x += w + 6
fig.savefig("slide_data_funnel.png", facecolor=BG, bbox_inches="tight", pad_inches=0.15); plt.close(fig)

# ---------- 2. Accuracy vs guessing ----------
fig, ax = new(9, 3.6)
rows = [("Guessing \"harmful\" every time", 62.5, GREY), ("Our model (fair version)", 90.1, CYAN),
        ("Our model + EVEE score", 96.1, "#1b8aa3")]
for i, (lab, v, c) in enumerate(rows):
    ax.barh(i, v, color=c, height=0.62)
    ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=15, fontweight="bold", color=WHITE)
ax.set_yticks(range(3), [r[0] for r in rows], fontsize=13); ax.invert_yaxis()
ax.set_xlim(0, 108); ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=10)
ax.set_xlabel("Accuracy on 304 variants from 4 genes the model never trained on", fontsize=10.5)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("9 in 10 variants right on genes it never saw", loc="left", fontsize=17, fontweight="bold", pad=14)
fig.savefig("slide_accuracy.png", facecolor=BG, bbox_inches="tight", pad_inches=0.2); plt.close(fig)

# ---------- 3. AUROC vs other tools ----------
fig, ax = new(9, 4.6)
tools = [("EVEE*", .996), ("Ours, all inputs*", .992), ("AlphaMissense", .988), ("Ours, Evo 2 only", .985),
         ("REVEL", .974), ("CADD", .971), ("PolyPhen-2", .959), ("SIFT", .954)]
for i, (n, v) in enumerate(tools):
    hot = n == "Ours, Evo 2 only"; ours = n.startswith("Ours")
    ax.axhline(i, color="#0f3550", lw=1, zorder=0)
    ax.scatter(v, i, s=170 if hot else 110, color=CYAN if hot else ("#1b8aa3" if ours else GREY), zorder=3)
    ax.text(v + 0.0012, i, f"{v:.3f}", va="center", fontsize=12, fontweight="bold" if hot else "normal",
            color=WHITE if hot else MUTED)
ax.set_yticks(range(len(tools)), [t[0] for t in tools], fontsize=12.5); ax.invert_yaxis()
for lab in ax.get_yticklabels():
    if lab.get_text() == "Ours, Evo 2 only": lab.set_color(CYAN); lab.set_fontweight("bold")
ax.set_xlim(0.95, 1.003); ax.set_xticks([.95, .96, .97, .98, .99, 1.0]); ax.tick_params(axis="y", length=0)
ax.set_xlabel("AUROC (1.0 = perfect, 0.5 = coin flip)", fontsize=10.5)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.set_title("Beats 4 established tools on unseen genes", loc="left", fontsize=17, fontweight="bold", pad=14)
fig.text(0.01, -0.02, "* may have seen these ClinVar labels during EVEE training · top methods' 95% ranges overlap",
         fontsize=9, color=MUTED)
fig.savefig("slide_vs_tools.png", facecolor=BG, bbox_inches="tight", pad_inches=0.2); plt.close(fig)

# ---------- 4. FAN1 map with lab-tested variants ----------
fig, ax = new(10, 3.8); ax.set_xlim(-20, 1090); ax.set_ylim(-60, 135); ax.axis("off")
doms = [("UBZ", 41, 69), ("SAP region", 371, 594), ("TPR", 595, 772), ("Nuclease", 895, 1007)]
edges = [1] + [e for d in doms for e in (d[1], d[2])] + [1017]
for a, b in zip(edges[::2], edges[1::2]): ax.plot([a, b], [20, 20], color=GREY, lw=3, zorder=1)
for n, s, e in doms:
    ax.add_patch(FancyBboxPatch((s, 8), e - s, 24, boxstyle="round,pad=0,rounding_size=6", fc=CARD, ec=GREY, lw=1.5, zorder=2))
    ax.text((s + e) / 2, 20 if e - s > 60 else -4, n, ha="center", va="center", fontsize=11,
            color=WHITE if e - s > 60 else MUTED, zorder=3)
vs = [("R377W", 377, "early onset", "caught", "center"), ("R507H", 507, "early onset", "missed", "center"),
      ("K794R", 794, "late onset", "low (expected)", "right"),
      ("R982C", 982, "early onset", "caught", "right"), ("C1004G", 1004, "early onset", "not in data", "left")]
for n, p, onset, res, ha in vs:
    hot = n == "R507H"; col = "#ff8a65" if hot else (CYAN if res in ("caught", "low (expected)") else GREY)
    ax.plot([p, p], [32, 55], color=col, lw=2.5 if hot else 1.5, zorder=2)
    ax.scatter(p, 58, s=90 if hot else 60, color=col, zorder=3)
    dx = {"center": 0, "right": -8, "left": 8}[ha]
    ax.text(p + dx, 92, n, ha=ha, fontsize=12.5, fontweight="bold", color=WHITE)
    ax.text(p + dx, 79, onset, ha=ha, fontsize=9.5, color=MUTED)
    ax.text(p + dx, 67, res, ha=ha, fontsize=9.5, fontweight="bold", color=col)
ax.annotate("R507 grips PCNA, a partner protein:\nmodels can't see this kind of damage", xy=(507, 8), xytext=(507, -42),
            ha="center", va="center", fontsize=11, color=WHITE,
            bbox=dict(boxstyle="round,pad=0.5", fc=CARD, ec="#ff8a65", lw=1.8),
            arrowprops=dict(arrowstyle="-", color="#ff8a65", lw=1.5, ls="--"))
ax.text(-20, 132, "FAN1 lab check: caught 2 of 3 early-onset variants", fontsize=17, fontweight="bold", va="top")
fig.savefig("slide_fan1_map.png", facecolor=BG, bbox_inches="tight", pad_inches=0.2); plt.close(fig)
print("done")
