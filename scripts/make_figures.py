"""Generate summary figures from saved held-out predictions + training history.

Usage:  python scripts/make_figures.py        (writes results/figures/*.png)
Needs only numpy + matplotlib (history.pt is read without torch).
"""
import pickle
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TEST = [("woolsey_fire_2018", "Woolsey 2018"), ("thomas_fire_2017", "Thomas 2017"),
        ("eaton_fire_2025", "Eaton 2025"), ("palisades_fire_2025", "Palisades 2025")]
BLUE, ORANGE, MAGENTA, GREY = "#2f5d8a", "#e8891c", "#c2337f", "#8a8a8a"
SEV = [("Low", 0.10, 0.27), ("Mod-low", 0.27, 0.44), ("Mod-high", 0.44, 0.66), ("High", 0.66, 1.0)]

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 11, "font.family": "DejaVu Sans",
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
    "savefig.facecolor": "white",
})


def load(name):
    d = np.load(ROOT / "data" / "predictions" / f"{name}.npz")
    return {k: d[k] for k in ("pred_mask", "true_mask", "image", "dnbr")}


def metrics(p, t):
    p, t = p.astype(bool), t.astype(bool)
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    return tp / (tp + fp), tp / (tp + fn), tp / (tp + fp + fn)


def stretch(img, lo=2, hi=98):
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(img.shape[-1]):
        a, b = np.nanpercentile(img[..., i], [lo, hi])
        out[..., i] = np.clip((img[..., i] - a) / (b - a + 1e-6), 0, 1)
    return np.nan_to_num(out)


def subtitle(fig, text, y):
    fig.text(0.5, y, text, ha="center", va="top", fontsize=10.5, color="#555")


data = {n: load(n) for n, _ in TEST}
M = {n: metrics(d["pred_mask"], d["true_mask"]) for n, d in data.items()}

# ── Fig 1: maps ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 4, figsize=(16, 14.2), gridspec_kw={"hspace": 0.04, "wspace": 0.04})
err_cmap = ListedColormap(["#ececec", BLUE, ORANGE, MAGENTA])
for j, (name, label) in enumerate(TEST):
    d = data[name]; s = max(1, d["pred_mask"].shape[0] // 1300)
    img = d["image"][:, ::s, ::s]; dn = d["dnbr"][::s, ::s]
    p = d["pred_mask"][::s, ::s].astype(bool); t = d["true_mask"][::s, ::s].astype(bool)
    axes[0, j].imshow(stretch(np.stack([img[5], img[3], img[2]], -1)))
    im = axes[1, j].imshow(dn, cmap="RdYlBu_r", vmin=-0.6, vmax=0.6)
    err = np.zeros(p.shape, np.uint8); err[p & t] = 1; err[~p & t] = 2; err[p & ~t] = 3
    axes[2, j].imshow(err, cmap=err_cmap, vmin=0, vmax=3, interpolation="nearest")
    pr, rc, iou = M[name]
    axes[0, j].set_title(label, pad=8)
    axes[2, j].set_xlabel(f"IoU {iou:.0%}  ·  precision {pr:.0%}  ·  recall {rc:.0%}", fontsize=10.5, labelpad=8)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
for i, lab in enumerate(["Model input\npost-fire HLS (SWIR2 / NIR / red)", "Label source\ndNBR (pre − post)", "Prediction vs. label"]):
    axes[i, 0].set_ylabel(lab, fontsize=12, fontweight="bold", labelpad=10)
cax = fig.add_axes([0.915, 0.405, 0.008, 0.2]); cb = fig.colorbar(im, cax=cax); cb.set_label("dNBR"); cb.outline.set_visible(False)
fig.legend(handles=[Patch(color=BLUE, label="Correct burn"), Patch(color=ORANGE, label="Missed (label says burn)"),
                    Patch(color=MAGENTA, label="False alarm")], loc="lower center", ncol=3, fontsize=12, bbox_to_anchor=(0.5, 0.045))
fig.suptitle("From one post-fire image, the model recovers burn scars on four fires it never saw", fontsize=17, fontweight="bold", y=0.945)
subtitle(fig, "Held-out test fires · Prithvi-EO-2.0-300M + FPN (finetune_v3) · threshold 0.5 · labels = dNBR > 0.10", 0.918)
fig.savefig(OUT / "fig1_heldout_maps.png"); plt.close(fig)

# ── Fig 2: detection rate vs dNBR ─────────────────────────────────────────
edges = np.arange(-0.2, 1.0001, 0.04); mid = (edges[:-1] + edges[1:]) / 2
fig, ax = plt.subplots(figsize=(10, 5.6))
for (lab, lo, hi), shade in zip(SEV, ["#fff7d6", "#ffe6b0", "#ffd0a1", "#f6b3a8"]):
    ax.axvspan(lo, hi, color=shade, lw=0, zorder=0)
    ax.text((lo + hi) / 2, 1.035, lab, ha="center", fontsize=9.5, color="#6b4a2b")
ax.text(-0.05, 1.035, "Unburned", ha="center", fontsize=9.5, color="#666")
styles = ["-", "--", "-.", ":"]; cols = [BLUE, ORANGE, "#3a8f5c", MAGENTA]
tot_n = np.zeros(len(mid)); tot_k = np.zeros(len(mid)); half = {}
for (name, label), ls, c in zip(TEST, styles, cols):
    dn = data[name]["dnbr"].ravel(); p = data[name]["pred_mask"].ravel().astype(float)
    ok = np.isfinite(dn); dn, p = dn[ok], p[ok]
    n, _ = np.histogram(dn, edges); k, _ = np.histogram(dn, edges, weights=p)
    tot_n += n; tot_k += k
    rate = np.where(n >= 200, k / np.maximum(n, 1), np.nan)
    ax.plot(mid, rate, ls=ls, color=c, lw=2.2, label=label)
    half[label] = np.interp(0.5, rate[mid > 0], mid[mid > 0]) if np.nanmax(rate) > 0.5 else np.nan
pooled = tot_k / np.maximum(tot_n, 1)
ax.axvline(0.10, color="#333", lw=1, ls=(0, (2, 2)))
ax.annotate("label threshold\n(dNBR = 0.10)", xy=(0.10, 0.62), xytext=(-0.17, 0.74), fontsize=9.5, color="#333",
            arrowprops=dict(arrowstyle="-", color="#333", lw=0.8))
ax.set_xlim(-0.2, 1.0); ax.set_ylim(0, 1.0)
ax.set_xlabel("dNBR of pixel (USGS severity classes shaded)"); ax.set_ylabel("Share of pixels the model calls burned")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.04))
sev_rate = {lab: tot_k[(mid >= lo) & (mid < hi)].sum() / tot_n[(mid >= lo) & (mid < hi)].sum() for lab, lo, hi in SEV}
ax.set_title("Detection climbs with burn severity on three fires; Woolsey breaks the pattern", loc="left", pad=46, fontsize=13)
ax.text(0, 1.115, f"Held-out fires, per pixel · pooled detection: {sev_rate['Low']:.0%} low → {sev_rate['Mod-low']:.0%} mod-low → {sev_rate['Mod-high']:.0%} mod-high → {sev_rate['High']:.0%} high severity",
        transform=ax.transAxes, fontsize=10, color="#555")
fig.savefig(OUT / "fig2_detection_vs_severity.png"); plt.close(fig)

# ── Fig 3: held-out metrics ───────────────────────────────────────────────
order = sorted(TEST, key=lambda x: M[x[0]][2])
rows = [("Macro mean", tuple(np.mean([M[n] for n, _ in TEST], axis=0)))] + [(lab, M[n]) for n, lab in order]
fig, ax = plt.subplots(figsize=(9, 4.2))
for y, (lab, (pr, rc, iou)) in enumerate(rows):
    ax.plot([rc, pr], [y, y], color="#cfcfcf", lw=2.5, zorder=1, solid_capstyle="round")
    ax.scatter(rc, y, s=95, color=ORANGE, marker="s", zorder=3, label="Recall" if y == 0 else None)
    ax.scatter(pr, y, s=95, color=BLUE, marker="o", zorder=3, label="Precision" if y == 0 else None)
    ax.scatter(iou, y, s=110, color="#222", marker="D", zorder=3, label="IoU" if y == 0 else None)
    ax.text(pr + 0.012, y, f"{pr:.0%}", va="center", fontsize=9.5, color=BLUE)
    ax.text(iou - 0.012, y, f"{iou:.0%}", va="center", ha="right", fontsize=9.5, color="#222")
    ax.text(rc, y + 0.3, f"{rc:.0%}", ha="center", fontsize=9.5, color="#a85f0c")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.get_yticklabels()[0].set_fontweight("bold")
ax.axhline(0.5, color="#bbb", lw=0.8); ax.set_xlim(0.5, 1.03); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.grid(axis="x", color="#eee"); ax.set_axisbelow(True)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, columnspacing=2.5)
mp, mr, mi = rows[0][1]
ax.set_title(f"A conservative detector: {mp:.0%} precision, {mr:.0%} recall across held-out fires", loc="left", pad=24)
ax.text(0, 1.045, "Scored against dNBR > 0.10 labels at fixed threshold 0.5 · axis starts at 50%", transform=ax.transAxes, fontsize=10, color="#555")
fig.savefig(OUT / "fig3_heldout_metrics.png"); plt.close(fig)

# ── Fig 4: training curves ────────────────────────────────────────────────
z = zipfile.ZipFile(ROOT / "checkpoints" / "finetune_v3" / "history.pt")
h = pickle.loads(z.read("history/data.pkl"))
tr = [e["iou_burn_scar"] for e in h["train"]]; va = [e["iou_burn_scar"] for e in h["val"]]
ep = np.arange(1, len(tr) + 1); best = int(np.argmax(va))
fig, ax = plt.subplots(figsize=(9.5, 4.6))
ax.axvspan(0.5, 2.5, color="#f1f1f1", lw=0); ax.text(1.5, 0.985, "encoder\nfrozen", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.5, color="#666")
ax.plot(ep, tr, color=GREY, lw=2, ls="--", marker="o", ms=4); ax.plot(ep, va, color=BLUE, lw=2.6, marker="o", ms=5)
ax.text(ep[-1] + 0.15, tr[-1], "train", color=GREY, va="center"); ax.text(ep[-1] + 0.15, va[-1], "validation", color=BLUE, va="center", fontweight="bold")
ax.scatter(ep[best], va[best], s=170, facecolor="none", edgecolor=ORANGE, lw=2.2, zorder=5)
ax.annotate(f"best checkpoint\nepoch {ep[best]} · IoU {va[best]:.3f}", xy=(ep[best], va[best]), xytext=(ep[best] - 0.2, va[best] - 0.075),
            ha="center", fontsize=10, color="#a85f0c", arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1, shrinkB=7))
ax.set_xticks(ep); ax.set_xlim(0.5, ep[-1] + 1.4); ax.set_xlabel("Epoch"); ax.set_ylabel("Burn-class IoU")
gap = tr[-1] - va[-1]
ax.set_title(f"Validation IoU peaks at epoch {ep[best]}, then training keeps climbing without it", loc="left", pad=24)
ax.text(0, 1.045, f"finetune_v3 · {len(ep)} epochs · train–val gap at last epoch: {gap:+.2f} · y-axis does not start at zero", transform=ax.transAxes, fontsize=10, color="#555")
fig.savefig(OUT / "fig4_training_curves.png"); plt.close(fig)

for n, lab in TEST:
    print(f"{lab:16s} P={M[n][0]:.3f} R={M[n][1]:.3f} IoU={M[n][2]:.3f}  50%-detection dNBR={half[lab]:.2f}")
print("severity detection", {k: round(float(v), 3) for k, v in sev_rate.items()})
print("train", np.round(tr, 3), "val", np.round(va, 3))
