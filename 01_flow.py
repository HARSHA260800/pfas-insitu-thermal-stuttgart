#!/usr/bin/env python
"""
01_flow.py : MODFLOW 6 flow model, Stuttgart-Mitte parking-lot fire scenario.
Run inside the pfas_mf6 conda env:  python 01_flow.py
"""
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import flopy

# ----------------------------------------------------------------------------
# Paths / executable
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
WS = BASE / "mf6_flow"
WS.mkdir(parents=True, exist_ok=True)

EXE = shutil.which("mf6")
if EXE is None:
    sys.exit("ERROR: 'mf6' not found on PATH. Run: conda activate pfas_mf6")

# ----------------------------------------------------------------------------
# Grid
# ----------------------------------------------------------------------------
LX, LY = 120.0, 80.0
DELR = DELC = 2.0
NCOL = int(LX / DELR)          # 60
NROW = int(LY / DELC)          # 40
NLAY = 4
TOP = 0.0
BOTM_1D = [-2.0, -5.0, -9.0, -12.0]


def layer_array(values):
    """Expand one value per layer to a full (nlay, nrow, ncol) array."""
    return np.array(values, dtype=float).reshape(NLAY, 1, 1) * np.ones((NLAY, NROW, NCOL))


botm = layer_array(BOTM_1D)

# ----------------------------------------------------------------------------
# Hydraulic properties (L0 urban fill, L1 silty sand, L2 sand/gravel, L3 mudstone)
# ----------------------------------------------------------------------------
K_HOR = [0.5, 2.0, 15.0, 0.01]
K_VERT = [k / 10.0 for k in K_HOR]            # Kv:Kh = 1:10
SY = [0.15, 0.20, 0.25, 0.05]
SS = [1.0e-4, 1.0e-4, 1.0e-5, 1.0e-5]
ICELLTYPE = [1, 0, 0, 0]                      # only L0 is convertible (water table)

k_arr = layer_array(K_HOR)
k33_arr = layer_array(K_VERT)
icelltype = layer_array(ICELLTYPE).astype(int)
iconvert = layer_array(ICELLTYPE).astype(int)
sy_arr = layer_array(SY)
ss_arr = layer_array(SS)

# ----------------------------------------------------------------------------
# Boundary conditions: fixed heads left/right, gradient 0.004 m/m in +x
# ----------------------------------------------------------------------------
GRADIENT = 0.004
H_LEFT = -1.0                                           # water table 1 m below ground
DIST = (NCOL - 1) * DELR                                # centre-to-centre distance (118 m)
H_RIGHT = H_LEFT - GRADIENT * DIST                      # -1.472 m

x_centres = (np.arange(NCOL) + 0.5) * DELR
strt = np.empty((NLAY, NROW, NCOL))
strt[:] = np.interp(np.arange(NCOL), [0, NCOL - 1], [H_LEFT, H_RIGHT])[None, None, :]

chd_spd = []
for lay in range(NLAY):
    for row in range(NROW):
        chd_spd.append([(lay, row, 0), H_LEFT])
        chd_spd.append([(lay, row, NCOL - 1), H_RIGHT])

# ----------------------------------------------------------------------------
# Time discretisation (days). SP0 = steady state (length is a dummy value).
# ----------------------------------------------------------------------------
perioddata = [
    (1.0, 1, 1.0),     # SP0 steady-state ambient
    (1.0, 4, 1.0),     # SP1 fire pulse (1 d)
    (29.0, 29, 1.0),   # SP2 ambient (29 d)
    (40.0, 40, 1.0),   # SP3 active remediation (40 d)
    (21.0, 21, 1.0),   # SP4 reduced pumping (21 d)
]
NPER = len(perioddata)
NSTP = [p[1] for p in perioddata]
assert sum(p[0] for p in perioddata[1:]) == 91.0

# ----------------------------------------------------------------------------
# Recharge (m/d)
# ----------------------------------------------------------------------------
R_AMBIENT = 0.0008
R_FIRE = 0.15
SPILL = (slice(17, 22), slice(12, 17))      # rows 17:22, cols 12:17  (10 m x 10 m)
CAP = (slice(16, 23), slice(11, 18))        # rows 16:23, cols 11:18  (heated cap)
CAP_ZERO_RECHARGE_IN_SP4 = True             # keep cap sealed during reduced pumping

rch = {}
for sp in range(NPER):
    arr = np.full((NROW, NCOL), R_AMBIENT)
    if sp == 1:
        arr[SPILL] = R_FIRE
    elif sp == 3:
        arr[CAP] = 0.0
    elif sp == 4 and CAP_ZERO_RECHARGE_IN_SP4:
        arr[CAP] = 0.0
    rch[sp] = arr

# ----------------------------------------------------------------------------
# Extraction wells: 5 perimeter wells in L2 (layer index 2)
# ----------------------------------------------------------------------------
WELL_LAY = 2
well_cells = [
    (WELL_LAY, 14, 9),     # NW corner
    (WELL_LAY, 14, 19),    # NE corner
    (WELL_LAY, 24, 9),     # SW corner
    (WELL_LAY, 24, 19),    # SE corner
    (WELL_LAY, 19, 21),    # downgradient (east) of cap
]
wel_spd = {
    3: [[c, -18.0] for c in well_cells],   # SP3 full pumping
    4: [[c, -4.0] for c in well_cells],    # SP4 reduced pumping
}

# ----------------------------------------------------------------------------
# Build simulation
# ----------------------------------------------------------------------------
sim = flopy.mf6.MFSimulation(
    sim_name="flow", sim_ws=str(WS), exe_name=EXE, version="mf6"
)

flopy.mf6.ModflowTdis(
    sim, time_units="DAYS", nper=NPER, perioddata=perioddata
)

flopy.mf6.ModflowIms(
    sim,
    print_option="SUMMARY",
    complexity="MODERATE",
    outer_maximum=200,
    outer_dvclose=1.0e-6,
    inner_maximum=300,
    inner_dvclose=1.0e-7,
    linear_acceleration="BICGSTAB",
)

gwf = flopy.mf6.ModflowGwf(
    sim,
    modelname="flow",
    save_flows=True,
    newtonoptions=["NEWTON", "UNDER_RELAXATION"],
)

flopy.mf6.ModflowGwfdis(
    gwf,
    length_units="METERS",
    nlay=NLAY,
    nrow=NROW,
    ncol=NCOL,
    delr=DELR,
    delc=DELC,
    top=TOP,
    botm=botm,
)

flopy.mf6.ModflowGwfnpf(
    gwf,
    icelltype=icelltype,
    k=k_arr,
    k33=k33_arr,
    save_flows=True,
    save_specific_discharge=True,
)

flopy.mf6.ModflowGwfsto(
    gwf,
    save_flows=True,
    iconvert=iconvert,
    ss=ss_arr,
    sy=sy_arr,
    steady_state={0: True},
    transient={1: True},
)

flopy.mf6.ModflowGwfic(gwf, strt=strt)
flopy.mf6.ModflowGwfchd(gwf, stress_period_data={0: chd_spd}, save_flows=True)
flopy.mf6.ModflowGwfrcha(gwf, recharge=rch, save_flows=True)
flopy.mf6.ModflowGwfwel(gwf, stress_period_data=wel_spd, save_flows=True)

flopy.mf6.ModflowGwfoc(
    gwf,
    head_filerecord="flow.hds",
    budget_filerecord="flow.cbc",
    saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
)

sim.write_simulation()
success, buff = sim.run_simulation(silent=True, report=True)
if not success:
    print("\n".join(buff[-40:]))
    sys.exit("ERROR: MODFLOW 6 did not converge / run successfully.")
print("MODFLOW 6 run finished successfully.")

# ----------------------------------------------------------------------------
# Mass-balance check from the listing file
# ----------------------------------------------------------------------------
lst_text = (WS / "flow.lst").read_text(errors="ignore")
disc = [float(x) for x in re.findall(r"PERCENT DISCREPANCY\s*=\s*([-+0-9.eE]+)", lst_text)]
if disc:
    print(f"Max |percent discrepancy| over all time steps: {max(abs(d) for d in disc):.4f} %")

# ----------------------------------------------------------------------------
# Post-processing: heads and specific discharge for SP2 and SP3
# ----------------------------------------------------------------------------
hds = flopy.utils.HeadFile(str(WS / "flow.hds"))
cbc = flopy.utils.CellBudgetFile(str(WS / "flow.cbc"), precision="double")


def specific_discharge(kstpkper):
    """Return vx, vy, vz (nlay, nrow, ncol) in m/d from DATA-SPDIS (model axes: +x east, +y north, +z up)."""
    rec = cbc.get_data(kstpkper=kstpkper, text="DATA-SPDIS")[0]
    nodes = np.asarray(rec["node"], dtype=int) - 1
    n_total = NLAY * NROW * NCOL
    out = []
    for name in ("qx", "qy", "qz"):
        v = np.zeros(n_total)
        v[nodes] = rec[name]
        out.append(v.reshape(NLAY, NROW, NCOL))
    return out


save_dict = {
    "delr": np.array(DELR),
    "delc": np.array(DELC),
    "top": np.array(TOP),
    "botm": np.array(BOTM_1D),
    "k_hor": np.array(K_HOR),
}

for sp in (2, 3):
    kstpkper = (NSTP[sp] - 1, sp)                 # last time step of the stress period
    vx, vy, vz = specific_discharge(kstpkper)
    head = hds.get_data(kstpkper=kstpkper)
    save_dict[f"vx_sp{sp}"] = vx
    save_dict[f"vy_sp{sp}"] = vy
    save_dict[f"vz_sp{sp}"] = vz
    save_dict[f"head_sp{sp}"] = head
    valid = head < 1.0e20
    print(
        f"SP{sp} (kstp,kper)={kstpkper}: head min/max = "
        f"{head[valid].min():.3f} / {head[valid].max():.3f} m; "
        f"|vx|max={np.abs(vx).max():.4f}, |vy|max={np.abs(vy).max():.4f}, "
        f"|vz|max={np.abs(vz).max():.4f} m/d"
    )

# Ponding / dry-cell sanity checks over the whole run
all_heads = hds.get_alldata()
valid_all = all_heads < 1.0e20
if np.any(all_heads[valid_all] > TOP):
    print("WARNING: simulated heads exceed ground surface (ponding) in at least one time step.")
if np.any(~valid_all):
    print("WARNING: dry/inactive cells occurred in at least one time step.")

np.savez(BASE / "flow_velocities.npz", **save_dict)
print(f"Saved: {BASE / 'flow_velocities.npz'}")
print("Keys:", ", ".join(sorted(save_dict.keys())))
