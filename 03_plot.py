#!/usr/bin/env python
"""
03_plot.py : Presentation figures (300 DPI) from pfas_results.npz

  Fig1_Plume_Migration_Sept30.png   2x2 plume maps, Day 30 (before treatment)
  Fig2_Thermal_Halo_Nov10.png       3-panel thermal-halo maps, Day 70
  Fig3_Mass_Balance_Sept_Nov.png    subsurface mass + mass fate, Sept 1 - Nov 30

Run inside the pfas_mf6 env:  python 03_plot.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BASE = Path(__file__).resolve().parent
IN_FILE = BASE / "pfas_results.npz"
DPI = 300

if not IN_FILE.exists():
    sys.exit(f"ERROR: {IN_FILE} not found. Run 02_transport.py first.")
d = np.load(IN_FILE)
need = ["groups", "snap_t", "conc_snap", "temp_snap", "t_log", "mass_g", "well_cum_g", "mineralized_cum_g",
        "outflow_cum_g", "delr", "delc", "conc_threshold", "retardation", "well_cells", "heater_cells", "c0"]
missing = [k for k in need if k not in d.files]
if missing:
    sys.exit(f"ERROR: missing keys in pfas_results.npz: {missing}")

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                     "legend.fontsize": 11, "figure.facecolor": "white"})

# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
conc = d["conc_snap"]                          # (NG, NT, NL, NR, NC) ug/L
temp = d["temp_snap"]                          # (NT, NL, NR, NC) degC
snap_t = d["snap_t"]
t_log, mass_g = d["t_log"], d["mass_g"]
well_cum, min_cum, out_cum = d["well_cum_g"], d["mineralized_cum_g"], d["outflow_cum_g"]
DX, DY = float(d["delr"]), float(d["delc"])
THR = float(d["conc_threshold"])
RET, C0 = d["retardation"], d["c0"]
wells, heaters = d["well_cells"], d["heater_cells"]
GROUPS = [str(g) for g in d["groups"]]
NG, NT, NL, NR, NC = conc.shape

SPECIES = {
    "PREC": "PREC: Capstone-B / 8:2 diPAP / FOSA",
    "INTM": "INTM: 8:2 FTS",
    "LONG": "LONG: PFOS, PFOA, PFNA, PFNS, PFPeDA",
    "SHRT": "SHRT: PFBA, PFBS, PFHpA, PFHxS, PFPeS",
}
COLORS = {"PREC": "#6a3d9a", "INTM": "#ff7f00", "LONG": "#33a02c", "SHRT": "#1f78b4"}
G = {g: i for i, g in enumerate(GROUPS)}

XE, YE = np.arange(NC + 1) * DX, np.arange(NR + 1) * DY          # cell edges
XC, YC = (np.arange(NC) + 0.5) * DX, (np.arange(NR) + 0.5) * DY  # cell centres (y = distance from north edge)

# Spill rectangle recovered from the initial PREC field; heater block from saved heater cells
rows0, cols0 = np.where(conc[0, 0, 0] > 0)
SX0, SX1 = cols0.min() * DX, (cols0.max() + 1) * DX
SY0, SY1 = rows0.min() * DY, (rows0.max() + 1) * DY
HX0, HX1 = heaters[:, 2].min() * DX, (heaters[:, 2].max() + 1) * DX
HY0, HY1 = heaters[:, 1].min() * DY, (heaters[:, 1].max() + 1) * DY
WX, WY = (wells[:, 2] + 0.5) * DX, (wells[:, 1] + 0.5) * DY

# Horizontal distance of every cell centre from the spill-zone edge
DIST = np.hypot(np.maximum(np.maximum(SX0 - XC, 0.0), XC - SX1)[None, :],
                np.maximum(np.maximum(SY0 - YC, 0.0), YC - SY1)[:, None])

XLIM = (0.0, min(80.0, NC * DX))
YLIM = (min(70.0, NR * DY), min(10.0, NR * DY))                  # inverted: north (row 0) at top


def sidx(day):
    return int(np.argmin(np.abs(snap_t - day)))


def vadose(a3):                                                  # max over L0-L1
    return a3[:2].max(axis=0)


def front(fld):
    m = fld >= THR
    return float(DIST[m].max()) if m.any() else 0.0


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------
def outline(ax, x0, y0, x1, y1, color, ls):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=4.5, zorder=5))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=2.0, ls=ls, zorder=6))


def decorate(ax, well_labels=None):
    ax.set_facecolor("#dcdcdc")
    outline(ax, SX0, SY0, SX1, SY1, "black", "--")
    outline(ax, HX0, HY0, HX1, HY1, "#d00000", "-")
    ax.scatter(WX, WY, marker="v", s=150, c="white", edgecolors="black", linewidths=1.6, zorder=8)
    for i in range(len(WX)):
        txt = f"W{i + 1}" if well_labels is None else well_labels[i]
        ax.annotate(txt, (WX[i], WY[i]), xytext=(7, -9), textcoords="offset points", fontsize=10, fontweight="bold",
                    zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.annotate("ambient flow", xy=(XLIM[0] + 24, YLIM[0] - 3.5), xytext=(XLIM[0] + 1.5, YLIM[0] - 3.5),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="black"), va="center", fontsize=11, zorder=9)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.set_xlabel("x, west to east (m)")
    ax.set_ylabel("y, distance from north edge (m)")


def draw_conc(fig, ax, fld):
    """Log-scaled concentration map; cells below the threshold stay grey."""
    if not (fld >= THR).any():
        ax.text(0.5, 0.93, f"All cells < {THR:g} ug/L", transform=ax.transAxes, ha="center", va="top",
                fontsize=13, zorder=10, bbox=dict(fc="white", ec="grey", boxstyle="round"))
        sm = plt.cm.ScalarMappable(norm=LogNorm(vmin=THR, vmax=THR * 10.0), cmap="viridis")
        fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02).set_label("Dissolved concentration (ug/L, log scale)")
        return
    vmax = float(fld.max())
    if vmax <= THR * 1.5:
        vmax = THR * 10.0
    pm = ax.pcolormesh(XE, YE, np.ma.masked_less(fld, THR), cmap="viridis",
                       norm=LogNorm(vmin=THR, vmax=vmax), shading="flat")
    cb = fig.colorbar(pm, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("Dissolved concentration (ug/L, log scale)")


def dark_legend(ax, handles, loc="upper right"):
    """Dark legend frame so white contour lines stay visible."""
    return ax.legend(handles=handles, loc=loc, facecolor="#303030", edgecolor="white",
                     labelcolor="white", framealpha=0.92)


def stats_box(ax, text):
    ax.text(0.98, 0.02, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=11, zorder=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.92))


def temp_contours(ax, tf):
    handles = []
    for lev, col, ls, lab in ((150.0, "white", "--", "150 °C halo boundary"),
                              (450.0, "red", "-", "450 °C core boundary")):
        if tf.min() < lev < tf.max():
            ax.contour(XC, YC, tf, levels=[lev], colors=col, linestyles=ls, linewidths=2.6, zorder=4)
            handles.append(Line2D([0], [0], color=col, ls=ls, lw=2.6, label=lab))
    return handles


def base_handles():
    return [
        Line2D([0], [0], color="black", ls="--", lw=2, label="Spill zone (10 m x 10 m)"),
        Line2D([0], [0], color="#d00000", lw=2, label="3x3 heater block"),
        Line2D([0], [0], marker="v", color="none", mfc="white", mec="black", ms=11, label="Extraction well (L2)"),
    ]


# =============================================================================
# FIGURE 1: plume migration at Day 30 (Sept 30), before treatment
# =============================================================================
k30 = sidx(30.0)
fig, axes = plt.subplots(2, 2, figsize=(16, 12), constrained_layout=True)
panels = [
    ("PREC", "L0-L1 (vadose / source zone)", lambda g: vadose(conc[g, k30]), 0),
    ("PREC", "L2 (Quaternary gravel)", lambda g: conc[g, k30, 2], 2),
    ("SHRT", "L0-L1 (vadose / source zone)", lambda g: vadose(conc[g, k30]), 0),
    ("SHRT", "L2 (Quaternary gravel)", lambda g: conc[g, k30, 2], 2),
]
for ax, (name, layer_txt, getter, rl) in zip(axes.ravel(), panels):
    g = G[name]
    fld = getter(g)
    draw_conc(fig, ax, fld)
    decorate(ax)
    ax.set_title(f"{SPECIES[name]}\n{layer_txt} | R = {RET[g, rl]:.1f}", fontsize=13)
    stats_box(ax, f"C max = {fld.max():.3g} ug/L\nplume front (>= {THR:g} ug/L): {front(fld):.0f} m from spill edge")
fig.suptitle("Chromatographic separation at Day 30 (Sept 30), before thermal treatment: "
             "retarded precursors vs. fast short-chain PFAS in gravel", fontsize=16, fontweight="bold")
fig.legend(handles=base_handles(), loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.025))
f1 = BASE / "Fig1_Plume_Migration_Sept30.png"
fig.savefig(f1, dpi=DPI, bbox_inches="tight")
plt.close(fig)

# =============================================================================
# FIGURE 2: thermal halo at Day 70 (Nov 10)
# =============================================================================
k70 = sidx(70.0)
kw = int(np.argmin(np.abs(t_log - 70.0)))
T_vad = vadose(temp[k70])
fig, axes = plt.subplots(1, 3, figsize=(24, 7.6), constrained_layout=True)

# (A) temperature
ax = axes[0]
pm = ax.pcolormesh(XE, YE, T_vad, cmap="inferno", vmin=float(temp.min()), vmax=max(float(T_vad.max()), 500.0),
                   shading="flat")
cb = fig.colorbar(pm, ax=ax, fraction=0.046, pad=0.02)
cb.set_label("Temperature (°C)")
decorate(ax)
hA = temp_contours(ax, T_vad)
dark_legend(ax, hA)
ax.set_title("(A) Vadose-zone temperature (L0-L1 maximum)")
stats_box(ax, f"T max = {T_vad.max():.0f} °C\ncells >= 450 °C: {int((temp[k70, :2] >= 450).sum())}"
              f" | 150-450 °C: {int(((temp[k70, :2] >= 150) & (temp[k70, :2] < 450)).sum())} (L0-L1)")

# (B) INTM spike in the halo
ax = axes[1]
gi = G["INTM"]
fB = vadose(conc[gi, k70])
draw_conc(fig, ax, fB)
decorate(ax)
hB = temp_contours(ax, T_vad)
dark_legend(ax, hB)
ax.set_title(f"(B) {SPECIES['INTM']} in the thermal halo (L0-L1 max)")
if fB.max() > 0:
    r_pk, c_pk = np.unravel_index(int(np.argmax(fB)), fB.shape)
    stats_box(ax, f"Peak = {fB.max():.3g} ug/L = {fB.max() / C0[gi]:.1f}x initial ({C0[gi]:g} ug/L)\n"
                  f"peak cell temperature: {T_vad[r_pk, c_pk]:.0f} °C")

# (C) short-chain TPs and well capture
ax = axes[2]
gs = G["SHRT"]
fC = conc[gs, k70, 2]
draw_conc(fig, ax, fC)
captured = well_cum[kw, :, gs]
labels = [f"W{i + 1}: {captured[i]:.2f} g" for i in range(len(captured))]
decorate(ax, well_labels=labels)
dark_legend(ax, [Line2D([0], [0], color="#ff4040", lw=2, label="3x3 heater block"), base_handles()[2]])
ax.set_title(f"(C) {SPECIES['SHRT']}\nL2 gravel + cumulative capture by perimeter wells")
stats_box(ax, f"Captured by wells (to Day 70): {captured.sum():.2f} g\nC max in L2 = {fC.max():.3g} ug/L")

fig.suptitle("Thermal halo at Day 70 (Nov 10), end of active treatment: "
             "150 °C halo and 450 °C mineralization core", fontsize=17, fontweight="bold")
f2 = BASE / "Fig2_Thermal_Halo_Nov10.png"
fig.savefig(f2, dpi=DPI, bbox_inches="tight")
plt.close(fig)

# =============================================================================
# FIGURE 3: mass balance, Sept 1 - Nov 30
# =============================================================================
ticks = [(0, "Sep 1"), (15, "Sep 16"), (30, "Oct 1"), (45, "Oct 16"), (61, "Nov 1"),
         (70, "Nov 10"), (80, "Nov 20"), (91, "Nov 30")]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10.5), sharex=True,
                               gridspec_kw={"height_ratios": [3, 2]}, constrained_layout=True)

pos = mass_g[mass_g > 1e-6]
floor = float(pos.min()) * 0.5 if pos.size else 1.0
for g, name in enumerate(GROUPS):
    y = np.maximum(mass_g[:, g], floor)
    ax1.plot(t_log, y, lw=3, color=COLORS[name], label=f"{SPECIES[name]}  (end: {mass_g[-1, g]:,.0f} g)")
ax1.set_yscale("log")
ax1.set_ylim(bottom=floor)
ax1.set_ylabel("Subsurface mass (g, log scale)")
ax1.set_title("Subsurface PFAS mass by group (dissolved + sorbed)", fontweight="bold")
ax1.grid(True, which="both", alpha=0.3)

total0 = float(mass_g[0].sum())
fates = [
    ("Remaining in subsurface", mass_g.sum(axis=1), "#bdbdbd"),
    ("Thermally mineralized", min_cum.sum(axis=1), "#d73027"),
    ("Captured by extraction wells", well_cum.sum(axis=(1, 2)), "#1a9850"),
    ("Left model domain", out_cum.sum(axis=1), "#4575b4"),
]
ax2.stackplot(t_log, [100.0 * f[1] / total0 for f in fates], colors=[f[2] for f in fates],
              labels=[f"{f[0]} ({100.0 * f[1][-1] / total0:.1f} %)" for f in fates])
ax2.set_ylim(0, 100)
ax2.set_ylabel("Share of initial total mass (%)")
ax2.set_title(f"Fate of the initial {total0 / 1000.0:,.1f} kg", fontweight="bold")

for ax in (ax1, ax2):
    ax.axvspan(30, 70, color="#ffd54f", alpha=0.30, zorder=0)
    ax.axvline(30, color="#b8860b", ls="--", lw=1.5)
    ax.axvline(70, color="#b8860b", ls="--", lw=1.5)
    ax.set_xlim(0, 91)
ax1.text(50, 0.03, "Active thermal treatment\nOct 1 - Nov 10", transform=ax1.get_xaxis_transform(),
         ha="center", va="bottom", fontsize=12, fontweight="bold", color="#7a5c00")
ax2.set_xticks([t for t, _ in ticks])
ax2.set_xticklabels([s for _, s in ticks])
ax2.set_xlabel("Date (Day 0 = Sept 1)")

h1, l1 = ax1.get_legend_handles_labels()
ax1.legend(h1, l1, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True)
h2, l2 = ax2.get_legend_handles_labels()
ax2.legend(h2, l2, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True)
f3 = BASE / "Fig3_Mass_Balance_Sept_Nov.png"
fig.savefig(f3, dpi=DPI, bbox_inches="tight")
plt.close(fig)

# -----------------------------------------------------------------------------
# Console summary and open in Preview (macOS)
# -----------------------------------------------------------------------------
print("Saved:")
for f in (f1, f2, f3):
    print(f"  {f}")
print("\nSubsurface mass (g) at key dates:")
print(f"{'Group':<6}{'Sep 1':>10}{'Oct 1':>10}{'Nov 10':>10}{'Nov 30':>10}")
for g, name in enumerate(GROUPS):
    row = [mass_g[int(np.argmin(np.abs(t_log - t))), g] for t in (0, 30, 70, 91)]
    print(f"{name:<6}" + "".join(f"{v:>10.1f}" for v in row))

os.chdir(BASE)
os.system("open *.png")
