#!/usr/bin/env python3
"""Post-processing analysis toolkit for GPUMD extended-XYZ trajectories of
aqueous ZnSO4-PAM hydrogel electrolytes.

Implements the quantitative structural, dynamical, and vibrational observables
reported in the accompanying manuscript:
  1. solvation : Zn2+-O radial distribution functions g(r), running coordination
                 numbers N(r) at r_cut = 2.65 A (distinguishing O_w, O_SO4,
                 and O_PAM), and SSIP / CIP / AGG ion-pairing populations.
  2. hbonds    : Water-water geometric hydrogen-bond statistics
                 (R_OO <= 3.5 A and angle O-H...O >= 150 deg; NW / IW / MW).
  3. transport : Unwrapped molecular COM mean-squared displacements (MSD),
                 Einstein self-diffusion coefficients D, log-log Fickian
                 exponents beta, Nernst-Einstein conductivity sigma_NE, and
                 ideal Zn2+ transference number t_Zn.
  4. vdos      : Velocity autocorrelation function (VACF) and Hann-windowed
                 FFT vibrational density of states (VDOS in cm^-1) from NVE
                 velocity dumps.

Dependencies: Python >= 3.9, NumPy.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
from typing import Iterator

import numpy as np

# Physical constants (SI / CODATA 2018)
E_CHARGE = 1.602176634e-19     # C
K_B = 1.380649e-23             # J K^-1
C_CM_PS = 2.99792458e-2        # cm ps^-1 (for THz -> cm^-1 conversion)
ATOMIC_MASS = {
    "H": 1.00794,
    "C": 12.0107,
    "N": 14.0067,
    "O": 15.9994,
    "S": 32.065,
    "Zn": 65.38,
}

LATTICE_RE = re.compile(r'Lattice="([^"]+)"')


def iter_extxyz(path: pathlib.Path, read_vel: bool = False) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]]:
    """Stream frames from an orthorhombic/triclinic GPUMD extended-XYZ file.

    Yields (cell_diag_A, species_array, positions_A, velocities_A_per_fs_or_None).
    """
    with path.open("r", encoding="utf-8") as fh:
        while True:
            head = fh.readline()
            if not head:
                break
            n_atoms = int(head.strip())
            comment = fh.readline()
            m = LATTICE_RE.search(comment)
            if not m:
                raise ValueError(f"Missing Lattice header in {path}")
            vals = [float(x) for x in m.group(1).split()]
            cell = np.array([vals[0], vals[4], vals[8]], dtype=np.float64)

            species = np.empty(n_atoms, dtype="<U2")
            pos = np.empty((n_atoms, 3), dtype=np.float64)
            vel = np.empty((n_atoms, 3), dtype=np.float64) if read_vel else None

            for i in range(n_atoms):
                parts = fh.readline().split()
                species[i] = parts[0]
                pos[i, 0] = float(parts[1])
                pos[i, 1] = float(parts[2])
                pos[i, 2] = float(parts[3])
                if read_vel and vel is not None:
                    vel[i, 0] = float(parts[4])
                    vel[i, 1] = float(parts[5])
                    vel[i, 2] = float(parts[6])
            yield cell, species, pos, vel


def pbc_delta(d: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Apply minimum-image convention for orthorhombic simulation boxes."""
    return d - cell * np.round(d / cell)


def classify_oxygen_and_molecules(species: np.ndarray, pos: np.ndarray, cell: np.ndarray) -> dict[str, np.ndarray]:
    """Classify oxygen atoms into sulfate (O_SO4), PAM carbonyl (O_PAM), and
    water (O_w) from the initial equilibrated topology using standard covalent cutoffs.
    """
    idx_o = np.where(species == "O")[0]
    idx_s = np.where(species == "S")[0]
    idx_c = np.where(species == "C")[0]
    idx_h = np.where(species == "H")[0]
    idx_zn = np.where(species == "Zn")[0]

    o_so4_list, o_pam_list, o_w_list = [], [], []
    so4_molecules = []
    water_molecules = []

    # Map each S to its 4 covalently bonded O atoms (r_SO < 1.85 A)
    so4_o_set = set()
    for s in idx_s:
        d = pbc_delta(pos[idx_o] - pos[s], cell)
        dist = np.linalg.norm(d, axis=1)
        bonded_o = idx_o[dist < 1.85]
        so4_molecules.append(np.concatenate(([s], bonded_o)))
        for oi in bonded_o:
            so4_o_set.add(int(oi))

    # Map PAM carbonyl oxygens (r_CO < 1.55 A)
    pam_o_set = set()
    if len(idx_c) > 0:
        for oi in idx_o:
            if int(oi) in so4_o_set:
                continue
            d = pbc_delta(pos[idx_c] - pos[oi], cell)
            if np.min(np.linalg.norm(d, axis=1)) < 1.55:
                pam_o_set.add(int(oi))

    for oi in idx_o:
        o_int = int(oi)
        if o_int in so4_o_set:
            o_so4_list.append(o_int)
        elif o_int in pam_o_set:
            o_pam_list.append(o_int)
        else:
            o_w_list.append(o_int)
            d = pbc_delta(pos[idx_h] - pos[oi], cell)
            dist = np.linalg.norm(d, axis=1)
            nearest_h = idx_h[np.argsort(dist)[:2]]
            water_molecules.append(np.array([o_int, int(nearest_h[0]), int(nearest_h[1])], dtype=np.int64))

    return {
        "Zn": idx_zn,
        "S": idx_s,
        "O_SO4": np.array(o_so4_list, dtype=np.int64),
        "O_PAM": np.array(o_pam_list, dtype=np.int64),
        "O_w": np.array(o_w_list, dtype=np.int64),
        "SO4_mols": so4_molecules,
        "H2O_mols": np.array(water_molecules, dtype=np.int64),
    }


def analyze_solvation(xyz_path: pathlib.Path, r_cut: float = 2.65, r_max: float = 6.0, dr: float = 0.02, stride: int = 1) -> dict:
    """Compute Zn2+-O RDFs, first-shell coordination numbers, and SSIP/CIP/AGG fractions."""
    bins = np.arange(0.0, r_max + dr, dr)
    r_mid = 0.5 * (bins[:-1] + bins[1:])
    hist = {k: np.zeros(len(r_mid), dtype=np.float64) for k in ("O_w", "O_SO4", "O_PAM")}

    topo = None
    n_frames = 0
    vol_sum = 0.0
    cn_acc = {"CN_W": 0.0, "CN_SO4_O": 0.0, "CN_PAM_O": 0.0}
    ssip = cip = agg = 0

    for fi, (cell, species, pos, _) in enumerate(iter_extxyz(xyz_path, read_vel=False)):
        if fi % stride != 0:
            continue
        if topo is None:
            topo = classify_oxygen_and_molecules(species, pos, cell)
        idx_zn = topo["Zn"]
        if len(idx_zn) == 0:
            raise ValueError("Selected trajectory contains no Zn atoms.")

        n_frames += 1
        vol_sum += float(np.prod(cell))

        # Per-frame RDF histograms & Zn coordination counts
        so4_o_to_mol = {}
        for mi, mol in enumerate(topo["SO4_mols"]):
            for oi in mol[1:]:
                so4_o_to_mol[int(oi)] = mi

        zn_to_so4 = [set() for _ in range(len(idx_zn))]
        so4_to_zn = [set() for _ in range(len(topo["SO4_mols"]))]

        for zi, z_idx in enumerate(idx_zn):
            for key, cn_key in (("O_w", "CN_W"), ("O_SO4", "CN_SO4_O"), ("O_PAM", "CN_PAM_O")):
                o_idx = topo[key]
                if len(o_idx) == 0:
                    continue
                dist = np.linalg.norm(pbc_delta(pos[o_idx] - pos[z_idx], cell), axis=1)
                h, _ = np.histogram(dist, bins=bins)
                hist[key] += h
                in_shell = o_idx[dist <= r_cut]
                cn_acc[cn_key] += len(in_shell)
                if key == "O_SO4":
                    for oi in in_shell:
                        mi = so4_o_to_mol.get(int(oi))
                        if mi is not None:
                            zn_to_so4[zi].add(mi)
                            so4_to_zn[mi].add(zi)

        # Classify each Zn2+ ion: SSIP (0 SO4), CIP (1 SO4 shared with 1 Zn), AGG (bridging or >=2 SO4)
        for zi in range(len(idx_zn)):
            mols = zn_to_so4[zi]
            if len(mols) == 0:
                ssip += 1
            elif len(mols) == 1 and len(so4_to_zn[next(iter(mols))]) == 1:
                cip += 1
            else:
                agg += 1

    n_zn = len(topo["Zn"])
    mean_vol = vol_sum / n_frames
    shell_vol = (4.0 / 3.0) * math.pi * (bins[1:] ** 3 - bins[:-1] ** 3)
    rdf_out = {"r_A": np.round(r_mid, 4).tolist()}
    for key in ("O_w", "O_SO4", "O_PAM"):
        n_b = len(topo[key])
        if n_b > 0:
            rho_b = n_b / mean_vol
            g_r = hist[key] / (n_frames * n_zn * shell_vol * rho_b)
            rdf_out[f"g_Zn_{key}"] = np.round(g_r, 4).tolist()

    tot_zn_obs = n_frames * n_zn
    cn_w = cn_acc["CN_W"] / tot_zn_obs
    cn_so4 = cn_acc["CN_SO4_O"] / tot_zn_obs
    cn_pam = cn_acc["CN_PAM_O"] / tot_zn_obs
    return {
        "frames_analyzed": n_frames,
        "r_cut_A": r_cut,
        "CN_W": round(cn_w, 3),
        "CN_SO4_O": round(cn_so4, 3),
        "CN_PAM_O": round(cn_pam, 3),
        "CN_total": round(cn_w + cn_so4 + cn_pam, 3),
        "SSIP_pct": round(100.0 * ssip / tot_zn_obs, 2),
        "CIP_pct": round(100.0 * cip / tot_zn_obs, 2),
        "AGG_pct": round(100.0 * agg / tot_zn_obs, 2),
        "rdf": rdf_out,
    }


def analyze_hbonds(xyz_path: pathlib.Path, r_oo_cut: float = 3.5, angle_oho_min: float = 150.0, stride: int = 10) -> dict:
    """Compute geometric water-water hydrogen-bond statistics (NW / IW / MW)."""
    cos_max = math.cos(math.radians(angle_oho_min))  # angle O-H...O >= 150 deg => cos(HO, HO_acc) <= cos(150)
    topo = None
    n_frames = 0
    total_hb = nw = iw = mw = total_w = 0

    for fi, (cell, species, pos, _) in enumerate(iter_extxyz(xyz_path, read_vel=False)):
        if fi % stride != 0:
            continue
        if topo is None:
            topo = classify_oxygen_and_molecules(species, pos, cell)
        h2o = topo["H2O_mols"]
        n_w = len(h2o)
        o_pos = pos[h2o[:, 0]]
        h1_pos = pos[h2o[:, 1]]
        h2_pos = pos[h2o[:, 2]]
        hb_deg = np.zeros(n_w, dtype=np.int32)

        for i in range(n_w):
            d_oo = pbc_delta(o_pos - o_pos[i], cell)
            dist_oo = np.linalg.norm(d_oo, axis=1)
            nbrs = np.where((dist_oo > 0.1) & (dist_oo <= r_oo_cut))[0]
            if len(nbrs) == 0:
                continue
            for h_p in (h1_pos[i], h2_pos[i]):
                v_ho = pbc_delta(o_pos[i] - h_p, cell)
                v_ho /= np.linalg.norm(v_ho)
                v_ha = pbc_delta(o_pos[nbrs] - h_p, cell)
                v_ha /= np.linalg.norm(v_ha, axis=1, keepdims=True)
                cos_ang = np.sum(v_ha * v_ho[None, :], axis=1)
                accepted = nbrs[cos_ang <= cos_max]
                for j in accepted:
                    hb_deg[i] += 1
                    hb_deg[j] += 1

        n_frames += 1
        total_w += n_w
        total_hb += int(np.sum(hb_deg))
        nw += int(np.sum(hb_deg >= 3))
        iw += int(np.sum((hb_deg >= 1) & (hb_deg <= 2)))
        mw += int(np.sum(hb_deg == 0))

    return {
        "frames_analyzed": n_frames,
        "criteria": {"R_OO_A_max": r_oo_cut, "angle_OHO_deg_min": angle_oho_min},
        "mean_WW_HB_per_H2O": round(total_hb / total_w, 3),
        "NW_ge3_pct": round(100.0 * nw / total_w, 2),
        "IW_1to2_pct": round(100.0 * iw / total_w, 2),
        "MW_0_pct": round(100.0 * mw / total_w, 2),
    }


def compute_msd_fft(traj: np.ndarray) -> np.ndarray:
    """Fast multi-origin MSD via FFT autocorrelation. traj shape: (T, N, 3)."""
    n_t = traj.shape[0]
    sq = np.sum(traj ** 2, axis=2)  # (T, N)
    # Cross term via FFT
    f = np.fft.rfft(traj, n=2 * n_t, axis=0)
    acf = np.fft.irfft(f * np.conj(f), n=2 * n_t, axis=0)[:n_t].sum(axis=2)  # (T, N)
    s1 = np.zeros((n_t, traj.shape[1]), dtype=np.float64)
    cum = np.cumsum(sq, axis=0)
    cum_rev = np.cumsum(sq[::-1], axis=0)
    total = cum[-1]
    s1[0] = 2.0 * total
    for m in range(1, n_t):
        s1[m] = 2.0 * total - cum[m - 1] - cum_rev[m - 1]
    counts = np.arange(n_t, 0, -1)[:, None]
    msd = np.mean((s1 - 2.0 * acf) / counts, axis=1)
    msd[0] = 0.0
    return msd


def analyze_transport(
    xyz_path: pathlib.Path,
    dt_ps: float = 1.0,
    temperature_k: float = 298.0,
    fit_min_ps: float = 100.0,
    fit_max_ps: float = 1000.0,
) -> dict:
    """Compute unwrapped COM MSD, D, beta, Nernst-Einstein sigma_NE, and t_Zn."""
    topo = None
    prev_pos = None
    unwrapped = None
    zn_traj, so4_traj, h2o_traj = [], [], []
    vols = []

    m_h2o = np.array([ATOMIC_MASS["O"], ATOMIC_MASS["H"], ATOMIC_MASS["H"]])
    m_h2o /= m_h2o.sum()

    for cell, species, pos, _ in iter_extxyz(xyz_path, read_vel=False):
        if topo is None:
            topo = classify_oxygen_and_molecules(species, pos, cell)
            prev_pos = pos.copy()
            unwrapped = pos.copy()
        else:
            step = pbc_delta(pos - prev_pos, cell)
            unwrapped += step
            prev_pos = pos.copy()

        vols.append(float(np.prod(cell)))
        if len(topo["Zn"]) > 0:
            zn_traj.append(unwrapped[topo["Zn"]].copy())
        if len(topo["SO4_mols"]) > 0:
            coms = []
            for mol in topo["SO4_mols"]:
                ms = np.array([ATOMIC_MASS[species[idx]] for idx in mol])
                coms.append(np.average(unwrapped[mol], axis=0, weights=ms))
            so4_traj.append(np.array(coms))
        h2o_idx = topo["H2O_mols"]
        h2o_traj.append(np.tensordot(unwrapped[h2o_idx], m_h2o, axes=([1], [0])))

    n_t = len(h2o_traj)
    t_ps = np.arange(n_t, dtype=np.float64) * dt_ps
    mask = (t_ps >= fit_min_ps) & (t_ps <= min(fit_max_ps, 0.5 * t_ps[-1]))

    def fit_species(arr_list: list[np.ndarray]) -> dict:
        msd = compute_msd_fft(np.array(arr_list))
        slope, _ = np.polyfit(t_ps[mask], msd[mask], 1)
        D_A2_ps = slope / 6.0
        beta, _ = np.polyfit(np.log(t_ps[mask]), np.log(msd[mask]), 1)
        return {
            "D_1e-5_cm2_s": round(D_A2_ps * 10.0, 5),  # 1 A^2/ps = 1e-4 cm^2/s = 10 * 1e-5 cm^2/s
            "D_A2_ps": round(D_A2_ps, 6),
            "beta": round(float(beta), 3),
        }

    res = {"frames": n_t, "temperature_K": temperature_k, "H2O": fit_species(h2o_traj)}
    if zn_traj and so4_traj:
        res["Zn"] = fit_species(zn_traj)
        res["SO4"] = fit_species(so4_traj)
        d_zn_si = res["Zn"]["D_A2_ps"] * 1e-8      # m^2 s^-1
        d_so4_si = res["SO4"]["D_A2_ps"] * 1e-8    # m^2 s^-1
        v_m3 = float(np.mean(vols)) * 1e-30
        n_pairs = len(topo["Zn"])
        z = 2.0
        # sigma_NE (S/m) -> *10 = mS/cm
        sigma_s_m = (E_CHARGE ** 2 / (v_m3 * K_B * temperature_k)) * n_pairs * (z ** 2) * (d_zn_si + d_so4_si)
        res["sigma_NE_mS_cm"] = round(sigma_s_m * 10.0, 3)
        res["t_Zn_ideal"] = round(d_zn_si / (d_zn_si + d_so4_si), 3)
    return res


def analyze_vdos(xyz_path: pathlib.Path, dt_fs: float = 3.0, max_lag_ps: float = 2.0) -> dict:
    """Compute normalized water O-H and H2O total VDOS via VACF + Hann-windowed FFT."""
    vel_frames = []
    species_ref = None
    for _, species, _, vel in iter_extxyz(xyz_path, read_vel=True):
        if species_ref is None:
            species_ref = species
        vel_frames.append(vel)

    v = np.array(vel_frames, dtype=np.float64)  # (T, N, 3)
    n_t = v.shape[0]
    dt_ps = dt_fs * 1e-3
    n_lag = min(int(round(max_lag_ps / dt_ps)), n_t // 2)

    out = {"frames": n_t, "dt_fs": dt_fs}
    freqs_thz = np.fft.rfftfreq(2 * n_lag, d=dt_ps)
    freqs_cm1 = freqs_thz / C_CM_PS
    keep = freqs_cm1 <= 4200.0
    out["freqs_cm1"] = np.round(freqs_cm1[keep], 2).tolist()

    for elem in ("H", "O"):
        idx = np.where(species_ref == elem)[0]
        if len(idx) == 0:
            continue
        vs = v[:, idx, :]
        fv = np.fft.rfft(vs, n=2 * n_t, axis=0)
        vacf_full = np.fft.irfft(fv * np.conj(fv), n=2 * n_t, axis=0)[:n_lag]
        counts = np.arange(n_t, n_t - n_lag, -1)[:, None, None]
        vacf = np.mean(np.sum(vacf_full / counts, axis=2), axis=1)
        vacf /= vacf[0]
        window = np.hanning(2 * n_lag)[n_lag:]
        spec = np.abs(np.fft.rfft(vacf * window, n=2 * n_lag))
        spec /= np.max(spec)
        out[f"vdos_{elem}_norm"] = np.round(spec[keep], 5).tolist()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze GPUMD extended-XYZ trajectories for ZnSO4-PAM electrolytes.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_solv = sub.add_parser("solvation", help="Compute Zn2+-O RDF, CN, and SSIP/CIP/AGG fractions.")
    p_solv.add_argument("trajectory", type=pathlib.Path)
    p_solv.add_argument("--rcut", type=float, default=2.65)
    p_solv.add_argument("--stride", type=int, default=1)

    p_hb = sub.add_parser("hbonds", help="Compute water-water geometric H-bond statistics.")
    p_hb.add_argument("trajectory", type=pathlib.Path)
    p_hb.add_argument("--stride", type=int, default=10)

    p_tr = sub.add_parser("transport", help="Compute unwrapped MSD, D, beta, sigma_NE, and t_Zn.")
    p_tr.add_argument("trajectory", type=pathlib.Path)
    p_tr.add_argument("--dt-ps", type=float, default=1.0)
    p_tr.add_argument("--temp", type=float, default=298.0)

    p_vdos = sub.add_parser("vdos", help="Compute species-resolved VDOS from pure-NVE velocity dump.")
    p_vdos.add_argument("trajectory", type=pathlib.Path)
    p_vdos.add_argument("--dt-fs", type=float, default=3.0)

    args = parser.parse_args()
    if args.cmd == "solvation":
        result = analyze_solvation(args.trajectory, r_cut=args.rcut, stride=args.stride)
    elif args.cmd == "hbonds":
        result = analyze_hbonds(args.trajectory, stride=args.stride)
    elif args.cmd == "transport":
        result = analyze_transport(args.trajectory, dt_ps=args.dt_ps, temperature_k=args.temp)
    else:
        result = analyze_vdos(args.trajectory, dt_fs=args.dt_fs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
