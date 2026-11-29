#!/usr/bin/env python
"""
02_transport.py : Coupled heat + 4-group PFAS transport (finite volume, explicit upwind)
Stuttgart-Mitte parking-lot fire scenario, 91 days, dt = 0.5 d.

Input : flow_velocities.npz  (from 01_flow.py)
Output: pfas_results.npz     (fields, logs, mass balance)

Run inside the pfas_mf6 env:  python 02_transport.py
"""
import sys
from pathlib import Path

import numpy as np

# =============================================================================
# 0. USER SETTINGS (all units: m, day, degC, ug/L)
# =============================================================================
BASE = Path(__file__).resolve().parent
IN_FILE = BASE / "flow_velocities.npz"
OUT_FILE = BASE / "pfas_results.npz"

T_END, DT = 91.0, 0.5                      # days
T_HEAT_ON, T_HEAT_OFF = 30.0, 70.0         # heater schedule (days)
QWELL_SP3, QWELL_SP4 = 18.0, 4.0           # m3/d per well (magnitude)
WELL_START = 30.0                          # wells operate from day 30

SPILL_ROWS, SPILL_COLS = slice(17, 22), slice(12, 17)
SPILL_LAYERS = (0, 1)                      # initial spill sits in L0-L1

GROUPS = ["PREC", "INTM", "LONG", "SHRT"]
C0 = np.array([8500.0, 250.0, 3200.0, 900.0])      # ug/L initial in spill cells
R_L0 = np.array([18.0, 8.0, 10.0, 1.6])            # retardation in L0
FOC_REL = np.array([1.0, 0.5, 0.15, 0.4])          # (R-1) scaling per layer (organic-carbon proxy)
THETA = np.array([0.25, 0.30, 0.25, 0.10])         # effective porosity per layer

# Thermal properties per layer (L0 fill, L1 silty sand, L2 gravel, L3 mudstone)
T_AMB = 12.0
LAM_SAT = np.array([1.6, 1.8, 2.4, 2.2])           # W/m/K, saturated
LAM_DRY = np.array([0.5, 0.6, 2.4, 2.2])           # W/m/K, dewatered (only L0-L1 can dry)
RC_SAT = np.array([2.6e6, 2.8e6, 2.9e6, 2.4e6])    # J/m3/K
RC_DRY = np.array([1.5e6, 1.6e6, 2.9e6, 2.4e6])    # J/m3/K
RHOCW = 4.18e6                                     # J/m3/K (water)
U_TOP = 2.0                                        # W/m2/K, loss through insulated cap
T_DRY = 105.0                                      # L0-L1 cells above this are dewatered

# 3x3 heater grid centred in the 5x5 spill (cell spacing = 2 m)
HEATER_ROWS, HEATER_COLS = [18, 19, 20], [13, 14, 15]
HEATER_LAYERS = [0, 1, 2]
HEATER_SETPOINT = np.array([500.0, 500.0, 250.0, 0.0])   # degC per layer (L2 quenched)
HEATER_W_PER_M = 1500.0                                  # W per metre of heater

# 5 perimeter extraction wells in L2 (layer, row, col) - identical to 01_flow.py
WELLS = [(2, 14, 9), (2, 14, 19), (2, 24, 9), (2, 24, 19), (2, 19, 21)]

# Thermal kinetics
T_HALO_MIN, T_CORE = 150.0, 450.0
K_REF = np.array([0.10, 0.06, 0.04])               # 1/d at 300 degC: PREC->INTM, INTM->LONG, LONG->SHRT
T_REF_K, EA, R_GAS = 573.15, 70.0e3, 8.314

CONC_THRESHOLD = 0.1                               # ug/L for plume extent
CFL = 0.9
SAVE_EVERY_DAYS = 1.0

# =============================================================================
# 1. LOAD FLOW RESULTS AND BUILD GEOMETRY
# =============================================================================
if not IN_FILE.exists():
    sys.exit(f"ERROR: {IN_FILE} not found. Run 01_flow.py first.")
d = np.load(IN_FILE)
need = ["delr", "delc", "top", "botm", "vx_sp2", "vy_sp2", "vz_sp2", "vx_sp3", "vy_sp3", "vz_sp3"]
missing = [k for k in need if k not in d.files]
if missing:
    sys.exit(f"ERROR: missing keys in flow_velocities.npz: {missing}")

DX, DY, TOP = float(d["delr"]), float(d["delc"]), float(d["top"])
BOTM = np.asarray(d["botm"], dtype=float)
NL = BOTM.size
NG = len(GROUPS)
DZ = np.concatenate([[TOP], BOTM[:-1]]) - BOTM            # layer thickness (NL,)
VOL = DX * DY * DZ                                        # cell volume per layer (NL,)
NL_, NR, NC = d["vx_sp2"].shape
assert NL_ == NL, "layer count mismatch between botm and velocity arrays"

# MODFLOW axes: +x east, +y north, +z up.  Array axes: col (+east), row (+south), layer (+down).
def to_index_axes(vx, vy, vz):
    return (np.asarray(vx, float), -np.asarray(vy, float), -np.asarray(vz, float))

V2 = to_index_axes(d["vx_sp2"], d["vy_sp2"], d["vz_sp2"])   # ambient
V3 = to_index_axes(d["vx_sp3"], d["vy_sp3"], d["vz_sp3"])   # full pumping
# SP4 (reduced pumping) was not saved: pumping-induced part of SP3 is scaled by 4/18.
V4 = tuple(a2 + (a3 - a2) * (QWELL_SP4 / QWELL_SP3) for a2, a3 in zip(V2, V3))


def regime(t):
    """Velocity field (tuple) and per-well pumping rate (m3/d) at time t."""
    if t < WELL_START:
        return V2, 0.0
    if t < T_HEAT_OFF:
        return V3, QWELL_SP3
    return V4, QWELL_SP4


# =============================================================================
# 2. PROPERTY ARRAYS
# =============================================================================
R = 1.0 + (R_L0[:, None] - 1.0) * FOC_REL[None, :]         # (NG, NL)
CAP = THETA[None, :] * R * VOL[None, :]                    # m3 of water-equivalent storage
CAP4 = CAP[:, :, None, None]

L3D = lambda a: np.asarray(a, float)[:, None, None]
LAMS, LAMD = L3D(LAM_SAT) * 86400.0, L3D(LAM_DRY) * 86400.0     # J/m/K/d
RCS, RCD = L3D(RC_SAT), L3D(RC_DRY)
VOL3 = L3D(VOL)
SHALLOW = np.zeros((NL, 1, 1), dtype=bool)
SHALLOW[:2] = True                                          # only L0-L1 dewater
AX = L3D(DY * DZ)                                           # x-face area
AY = L3D(DX * DZ)                                           # y-face area
AZ = DX * DY                                                # z-face area

wl, wr, wc = (np.array(a) for a in zip(*WELLS))
hl, hr, hc = (a.ravel() for a in np.meshgrid(HEATER_LAYERS, HEATER_ROWS, HEATER_COLS, indexing="ij"))
H_SET = HEATER_SETPOINT[hl]
H_PW = HEATER_W_PER_M * DZ[hl] * 86400.0                    # J/d per heater cell
NW = len(WELLS)


# =============================================================================
# 3. FINITE-VOLUME HELPERS (vectorized)
# =============================================================================
def sl(nd, ax, s):
    idx = [slice(None)] * nd
    idx[ax] = s
    return tuple(idx)


LO, HI = slice(0, -1), slice(1, None)


def pad_zero(a, ax):
    shp = list(a.shape)
    shp[ax] = 1
    z = np.zeros(shp, dtype=a.dtype)
    return np.concatenate([z, a, z], axis=ax)


def make_faces(u, wet):
    """Volumetric face flows (m3/d). Fx (NL,NR,NC+1), Fy (NL,NR+1,NC), Fz (NL+1,NR,NC); + = increasing index.
    Faces touching a dewatered cell carry no flow. Lateral x-boundaries are open (CHD), others closed."""
    ucol, urow, ulay = u
    fx_i = 0.5 * (ucol[:, :, :-1] + ucol[:, :, 1:]) * AX * wet[:, :, :-1] * wet[:, :, 1:]
    fx_l = ucol[:, :, :1] * AX * wet[:, :, :1]
    fx_r = ucol[:, :, -1:] * AX * wet[:, :, -1:]
    Fx = np.concatenate([fx_l, fx_i, fx_r], axis=2)
    fy_i = 0.5 * (urow[:, :-1, :] + urow[:, 1:, :]) * AY * wet[:, :-1, :] * wet[:, 1:, :]
    zy = np.zeros((NL, 1, NC))
    Fy = np.concatenate([zy, fy_i, zy], axis=1)
    fz_i = 0.5 * (ulay[:-1] + ulay[1:]) * AZ * wet[:-1] * wet[1:]
    zz = np.zeros((1, NR, NC))
    Fz = np.concatenate([zz, fz_i, zz], axis=0)
    return Fx, Fy, Fz


def outflow_sum(Fx, Fy, Fz):
    o = np.maximum(-Fx[:, :, :-1], 0) + np.maximum(Fx[:, :, 1:], 0)
    o = o + np.maximum(-Fy[:, :-1, :], 0) + np.maximum(Fy[:, 1:, :], 0)
    o = o + np.maximum(-Fz[:-1], 0) + np.maximum(Fz[1:], 0)
    return o


def adv_tend(c, Fx, Fy, Fz):
    """First-order upwind advection. c: (..., NL, NR, NC). Returns net inflow rate per cell (c*m3/d)
    and outflow through the lateral x-boundaries (c*m3/d). Inflow from outside carries c = 0."""
    nd = c.ndim
    tend = np.zeros_like(c)
    out = 0.0
    for F, ax in ((Fx, -1), (Fy, -2), (Fz, -3)):
        cp = pad_zero(c, ax)
        up = np.where(F >= 0, cp[sl(nd, ax, LO)], cp[sl(nd, ax, HI)])
        J = F * up
        tend += J[sl(nd, ax, LO)] - J[sl(nd, ax, HI)]
        if ax == -1:
            out = -J[..., 0].sum(axis=(-2, -1)) + J[..., -1].sum(axis=(-2, -1))
    return tend, out


def conductances(lam):
    """Face conductances (J/K/d). Outer boundaries: ambient-temperature ghost cell; top: insulated-cap loss."""
    lp = np.pad(lam, ((0, 0), (0, 0), (1, 1)), mode="edge")
    Gx = AX / (0.5 * DX / lp[:, :, :-1] + 0.5 * DX / lp[:, :, 1:])
    lp = np.pad(lam, ((0, 0), (1, 1), (0, 0)), mode="edge")
    Gy = AY / (0.5 * DY / lp[:, :-1, :] + 0.5 * DY / lp[:, 1:, :])
    lp = np.pad(lam, ((1, 1), (0, 0), (0, 0)), mode="edge")
    dzp = np.concatenate([[DZ[0]], DZ, [DZ[-1]]])
    hz = L3D(0.5 * dzp)
    Gz = AZ / (hz[:-1] / lp[:-1] + hz[1:] / lp[1:])
    Gz[0] = AZ / (0.5 * DZ[0] / lam[0] + 1.0 / (U_TOP * 86400.0))
    return Gx, Gy, Gz


def cond_tend(E, Gx, Gy, Gz):
    t = np.zeros_like(E)
    for G, ax in ((Gx, -1), (Gy, -2), (Gz, -3)):
        Ep = pad_zero(E, ax)
        H = G * (Ep[sl(3, ax, LO)] - Ep[sl(3, ax, HI)])
        t += H[sl(3, ax, LO)] - H[sl(3, ax, HI)]
    return t


# =============================================================================
# 4. INITIAL STATE AND LOGGERS
# =============================================================================
C = np.zeros((NG, NL, NR, NC))
for g in range(NG):
    for lay in SPILL_LAYERS:
        C[g, lay, SPILL_ROWS, SPILL_COLS] = C0[g]
E = np.zeros((NL, NR, NC))                                  # temperature excess over ambient

NSTEPS = int(round(T_END / DT))
SAVE_N = int(round(SAVE_EVERY_DAYS / DT))
n_snap = NSTEPS // SAVE_N + 1

snap_t = np.zeros(n_snap)
snap_C = np.zeros((NG, n_snap, NL, NR, NC), dtype=np.float32)
snap_T = np.zeros((n_snap, NL, NR, NC), dtype=np.float32)
snap_dry = np.zeros((n_snap, NL, NR, NC), dtype=bool)
snap_C[:, 0] = C
snap_T[0] = T_AMB
isnap = 1

mass0_mg = (C * CAP4).sum(axis=(1, 2, 3))                   # mg per group
cum_well = np.zeros((NG, NW))                               # mg
cum_min = np.zeros(NG)
cum_out = np.zeros(NG)
cum_conv = np.zeros(NG)                                     # net mg gained(+)/lost(-) through the PREC->...->SHRT chain
cum_gross_conv = np.zeros(NG)                               # gross mg leaving group g into the next group
cum_energy_J = 0.0

t_log = np.zeros(NSTEPS + 1)
mass_log = np.zeros((NSTEPS + 1, NG))
well_log = np.zeros((NSTEPS + 1, NW, NG))
min_log = np.zeros((NSTEPS + 1, NG))
out_log = np.zeros((NSTEPS + 1, NG))
conv_log = np.zeros((NSTEPS + 1, NG))
err_log = np.zeros((NSTEPS + 1, NG))
tmax_log = np.full(NSTEPS + 1, T_AMB)
ncore_log = np.zeros(NSTEPS + 1, dtype=int)
nhalo_log = np.zeros(NSTEPS + 1, dtype=int)
ndry_log = np.zeros(NSTEPS + 1, dtype=int)
tmax_cell = np.full((NL, NR, NC), T_AMB)
nsub_log = np.zeros(NSTEPS, dtype=int)
mass_log[0] = mass0_mg / 1000.0

# =============================================================================
# 5. TIME LOOP
# =============================================================================
for step in range(NSTEPS):
    t0 = step * DT
    tmid = t0 + 0.5 * DT
    u, qwell = regime(tmid)
    heater_on = T_HEAT_ON <= tmid < T_HEAT_OFF

    # ---- dewatering state and face flows (fixed during this step) ----
    Tc = E + T_AMB
    dry = (Tc >= T_DRY) & SHALLOW
    wet = (~dry).astype(float)
    Fx, Fy, Fz = make_faces(u, wet)
    outc = outflow_sum(Fx, Fy, Fz)

    # ---- heat: 3-D conduction + groundwater convection + thermostat heaters ----
    lam = np.where(dry, LAMD, LAMS)
    cth = np.where(dry, RCD, RCS) * VOL3                    # J/K per cell
    Gx, Gy, Gz = conductances(lam)
    diag = Gx[:, :, :-1] + Gx[:, :, 1:] + Gy[:, :-1, :] + Gy[:, 1:, :] + Gz[:-1] + Gz[1:] + RHOCW * outc
    nsub_T = max(1, int(np.ceil(DT * (diag / cth).max() / CFL)))
    dtT = DT / nsub_T
    for _ in range(nsub_T):
        adv, _ = adv_tend(E, Fx, Fy, Fz)
        E += dtT * (cond_tend(E, Gx, Gy, Gz) + RHOCW * adv) / cth
        if heater_on:
            ch = cth[hl, hr, hc]
            Th = E[hl, hr, hc] + T_AMB
            Tn = np.where(Th < H_SET, np.minimum(Th + H_PW * dtT / ch, H_SET), Th)
            cum_energy_J += float(((Tn - Th) * ch).sum())
            E[hl, hr, hc] = Tn - T_AMB

    Tn_field = E + T_AMB
    core = Tn_field >= T_CORE
    halo = (Tn_field >= T_HALO_MIN) & ~core
    tmax_cell = np.maximum(tmax_cell, Tn_field)
    if halo.any():
        Tk = Tn_field + 273.15
        arr = np.exp(-EA / R_GAS * (1.0 / Tk - 1.0 / T_REF_K))
        kk = K_REF[:, None, None, None] * arr[None] * halo[None]      # (3, NL, NR, NC) 1/d
    else:
        kk = None

    # ---- PFAS: upwind advection + well capture + thermal kinetics, with sub-stepping ----
    rate = (outc[None] / CAP4).max()
    nsub = max(1, int(np.ceil(DT * rate / CFL)))
    nsub_log[step] = nsub
    dts = DT / nsub
    for _ in range(nsub):
        tend, out_x = adv_tend(C, Fx, Fy, Fz)
        C += dts * tend / CAP4
        cum_out += dts * out_x

        if qwell > 0.0:
            capw = CAP[:, wl]                                 # (NG, NW)
            cw = C[:, wl, wr, wc]
            fac = np.exp(-qwell * dts / capw)
            cum_well += cw * (1.0 - fac) * capw
            C[:, wl, wr, wc] = cw * fac

        M = C * CAP4
        if core.any():
            cum_min += M[:, core].sum(axis=1)
            M[:, core] = 0.0
        if kk is not None:
            tr = M[:3] * (1.0 - np.exp(-kk * dts))
            M[:3] -= tr
            M[1:] += tr
            s = tr.sum(axis=(1, 2, 3))
            cum_conv[:3] -= s
            cum_conv[1:] += s
            cum_gross_conv[:3] += s
        C = M / CAP4

    # ---- logging ----
    k1 = step + 1
    mass_now = (C * CAP4).sum(axis=(1, 2, 3))
    t_log[k1] = t0 + DT
    mass_log[k1] = mass_now / 1000.0
    well_log[k1] = (cum_well / 1000.0).T
    min_log[k1] = cum_min / 1000.0
    out_log[k1] = cum_out / 1000.0
    conv_log[k1] = cum_conv / 1000.0
    err_log[k1] = (mass0_mg + cum_conv - (mass_now + cum_well.sum(axis=1) + cum_min + cum_out)) / 1000.0
    tmax_log[k1] = Tn_field.max()
    ncore_log[k1] = int(core.sum())
    nhalo_log[k1] = int(halo.sum())
    ndry_log[k1] = int(dry.sum())
    if k1 % SAVE_N == 0:
        snap_t[isnap] = t0 + DT
        snap_C[:, isnap] = C
        snap_T[isnap] = Tn_field
        snap_dry[isnap] = dry
        isnap += 1

if C.min() < -1e-6:
    print(f"WARNING: negative concentration encountered (min = {C.min():.3e} ug/L)")

# =============================================================================
# 6. POST-PROCESSING: travel distances and mass table
# =============================================================================
Xc = (np.arange(NC) + 0.5) * DX
Yc = (np.arange(NR) + 0.5) * DY                            # distance from northern edge
x_min, x_max = SPILL_COLS.start * DX, SPILL_COLS.stop * DX
y_min, y_max = SPILL_ROWS.start * DY, SPILL_ROWS.stop * DY
DIST = np.hypot(np.maximum(np.maximum(x_min - Xc, 0.0), Xc - x_max)[None, :],
                np.maximum(np.maximum(y_min - Yc, 0.0), Yc - y_max)[:, None])   # (NR, NC)


def extent(c3, layers=None):
    """Largest horizontal distance (m) from the spill-zone edge to a cell with C >= threshold."""
    sub = c3 if layers is None else c3[layers:layers + 1]
    m = (sub >= CONC_THRESHOLD).any(axis=0)
    return float(DIST[m].max()) if m.any() else 0.0


report_days = [30, 70, 91]
dist_all = np.zeros((NG, len(report_days)))
dist_l2 = np.zeros((NG, len(report_days)))
for gi in range(NG):
    for di, day in enumerate(report_days):
        k = int(np.argmin(np.abs(snap_t[:isnap] - day)))
        dist_all[gi, di] = extent(snap_C[gi, k])
        dist_l2[gi, di] = extent(snap_C[gi, k], layers=2)
dist_max_time = np.array([[extent(snap_C[gi, k]) for k in range(isnap)] for gi in range(NG)])

m0 = mass0_mg / 1000.0
mrem = mass_log[-1]
wells_tot = well_log[-1].sum(axis=0)
w_ps = well_log[-1]                                         # (NW, NG)
minl = min_log[-1]
outl = out_log[-1]
conv = conv_log[-1]
err = err_log[-1]

print("\n" + "=" * 96)
print("PFAS TRANSPORT SUMMARY (91 days, dt = 0.5 d)")
print("=" * 96)
print(f"Max temperature: {tmax_log.max():.0f} degC | max core cells (>= {T_CORE:.0f} degC): {ncore_log.max()} "
      f"| max halo cells: {nhalo_log.max()} | max dewatered cells: {ndry_log.max()}")
print(f"Max temperature per layer (degC): " + ", ".join(f"L{l}={tmax_cell[l].max():.0f}" for l in range(NL)))
print(f"Heater energy delivered: {cum_energy_J / 3.6e9:.2f} MWh | transport sub-steps/step: "
      f"min {nsub_log.min()}, max {nsub_log.max()}")

print(f"\nTRAVEL DISTANCE (m) from spill-zone edge to C >= {CONC_THRESHOLD} ug/L")
print(f"{'Group':<6}{'R(L0)':>7}{'Day 30':>9}{'Day 70':>9}{'Day 91':>9}{'L2 d91':>9}{'Max t':>9}")
for gi, g in enumerate(GROUPS):
    print(f"{g:<6}{R_L0[gi]:>7.1f}{dist_all[gi, 0]:>9.1f}{dist_all[gi, 1]:>9.1f}{dist_all[gi, 2]:>9.1f}"
          f"{dist_l2[gi, 2]:>9.1f}{dist_max_time[gi].max():>9.1f}")

print("\nMASS BALANCE (g)")
hdr = f"{'Group':<6}{'Initial':>10}{'Mineral.':>10}{'Wells':>10}{'Outflow':>10}{'Remain':>10}{'ChainNet':>10}{'Error':>10}"
print(hdr)
for gi, g in enumerate(GROUPS):
    print(f"{g:<6}{m0[gi]:>10.1f}{minl[gi]:>10.1f}{wells_tot[gi]:>10.1f}{outl[gi]:>10.1f}"
          f"{mrem[gi]:>10.1f}{conv[gi]:>10.1f}{err[gi]:>10.2e}")
print(f"{'TOTAL':<6}{m0.sum():>10.1f}{minl.sum():>10.1f}{wells_tot.sum():>10.1f}{outl.sum():>10.1f}"
      f"{mrem.sum():>10.1f}{conv.sum():>10.1f}{err.sum():>10.2e}")
print(f"Share of total initial mass: mineralized {100 * minl.sum() / m0.sum():.1f} %, "
      f"captured by wells {100 * wells_tot.sum() / m0.sum():.1f} %, "
      f"left domain {100 * outl.sum() / m0.sum():.1f} %, remaining {100 * mrem.sum() / m0.sum():.1f} %")
print(f"Gross mass transformed down the chain (g): " +
      ", ".join(f"{GROUPS[i]}->{GROUPS[i + 1]} {cum_gross_conv[i] / 1000.0:.1f}" for i in range(NG - 1)))

print("\nMASS CAPTURED PER WELL (g)   wells (row,col): " + "  ".join(f"W{i + 1}=({w[1]},{w[2]})" for i, w in enumerate(WELLS)))
print(f"{'Group':<6}" + "".join(f"{'W' + str(i + 1):>10}" for i in range(NW)))
for gi, g in enumerate(GROUPS):
    print(f"{g:<6}" + "".join(f"{w_ps[wi, gi]:>10.2f}" for wi in range(NW)))

# =============================================================================
# 7. SAVE
# =============================================================================
np.savez_compressed(
    OUT_FILE,
    groups=np.array(GROUPS), report_days=np.array(report_days),
    snap_t=snap_t[:isnap], conc_snap=snap_C[:, :isnap], temp_snap=snap_T[:isnap], dewatered_snap=snap_dry[:isnap],
    conc_final=C.astype(np.float32), temp_final=(E + T_AMB).astype(np.float32), temp_max_cell=tmax_cell.astype(np.float32),
    t_log=t_log, mass_g=mass_log, well_cum_g=well_log, mineralized_cum_g=min_log, outflow_cum_g=out_log,
    chain_net_cum_g=conv_log, balance_error_g=err_log, gross_chain_g=cum_gross_conv / 1000.0,
    tmax_log=tmax_log, n_core_cells=ncore_log, n_halo_cells=nhalo_log, n_dry_cells=ndry_log,
    heater_energy_kWh=np.array(cum_energy_J / 3.6e6),
    dist_all_m=dist_all, dist_l2_m=dist_l2, dist_max_time_m=dist_max_time, conc_threshold=np.array(CONC_THRESHOLD),
    retardation=R, theta=THETA, cap_m3=CAP, c0=C0, delr=np.array(DX), delc=np.array(DY), dz=DZ, botm=BOTM,
    well_cells=np.array(WELLS), heater_cells=np.stack([hl, hr, hc], axis=1),
)
print(f"\nSaved: {OUT_FILE}")