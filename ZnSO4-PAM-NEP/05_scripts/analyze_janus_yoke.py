#!/usr/bin/env python3
"""
Standalone post-processing script reproducing Table S10, Figure S17, and Figure 4f:
- First-shell Zn2+ coordination polyhedra (CN5/CN6, Addison tau5, octahedral angle variance)
- Monodentate vs. bidentate SO42- coordination and Zn-SO4 contact-graph dimers (Zn2)
- Second-shell Zn-Ow-H...O=C(PAM) contacts and selective PAM N-H...O(SO4) sequestration
- Outer-shell Janus-amide molecular yokes (same-amide and same-chain SSIP bridging)
- 300 ps consecutive Zn-C_amide-S opening-angle histogram & triplet cumulative occupancy
- Errington-Debenedetti water tetrahedral order parameter q and largest W-W H-bond cluster
"""

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree


def read_extxyz_frames(path, n_sample=80, start_frac=0.2):
    with open(path, "r", encoding="utf-8") as f:
        nat = int(f.readline().strip())
    offsets = []
    with open(path, "rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            offsets.append(pos)
            for _ in range(nat + 1):
                f.readline()
    n_tot = len(offsets)
    i0 = int(n_tot * start_frac)
    idxs = np.unique(np.linspace(i0, n_tot - 1, min(n_sample, n_tot - i0), dtype=int))
    frames = []
    with open(path, "r", encoding="utf-8") as f:
        for idx in idxs:
            f.seek(offsets[idx])
            n = int(f.readline().strip())
            hdr = f.readline()
            L = float(hdr.split('Lattice="')[1].split('"')[0].split()[0])
            sp = []
            pos = np.empty((n, 3), dtype=np.float64)
            for k in range(n):
                parts = f.readline().split()
                sp.append(parts[0])
                pos[k, 0] = float(parts[1])
                pos[k, 1] = float(parts[2])
                pos[k, 2] = float(parts[3])
            frames.append((L, sp, pos))
    return n_tot, frames


def read_consecutive_frames(path, start_frame=1200, n_frames=300):
    with open(path, "r", encoding="utf-8") as f:
        nat = int(f.readline().strip())
    frames = []
    with open(path, "r", encoding="utf-8") as f:
        for _ in range(start_frame * (nat + 2)):
            f.readline()
        for _ in range(n_frames):
            line = f.readline()
            if not line:
                break
            n = int(line.strip())
            hdr = f.readline()
            L = float(hdr.split('Lattice="')[1].split('"')[0].split()[0])
            sp = []
            pos = np.empty((n, 3), dtype=np.float64)
            for k in range(n):
                parts = f.readline().split()
                sp.append(parts[0])
                pos[k, 0] = float(parts[1])
                pos[k, 1] = float(parts[2])
                pos[k, 2] = float(parts[3])
            frames.append((L, sp, pos))
    return frames


def pbc_vec(p1, p2, L):
    dv = p2 - p1
    dv -= L * np.round(dv / L)
    return dv


def check_hb(pos_w, donor_i, h_list, acc_i, L, d_cut=3.50, cos_cut=np.cos(np.radians(30.0))):
    v_da = pbc_vec(pos_w[donor_i], pos_w[acc_i], L)
    d_da = np.linalg.norm(v_da)
    if d_da > d_cut or d_da < 1e-6:
        return False
    u_da = v_da / d_da
    for h_i in h_list:
        v_dh = pbc_vec(pos_w[donor_i], pos_w[h_i], L)
        d_dh = np.linalg.norm(v_dh)
        if d_dh > 1e-6 and float(np.dot(v_dh / d_dh, u_da)) >= cos_cut:
            return True
    return False


def build_topology(sp, pos, L):
    sp = np.array(sp)
    pos_w = pos % L
    tree = cKDTree(pos_w, boxsize=L)

    idx_Zn = np.where(sp == "Zn")[0]
    idx_S = np.where(sp == "S")[0]
    idx_N = np.where(sp == "N")[0]
    idx_O = np.where(sp == "O")[0]
    idx_H = np.where(sp == "H")[0]

    O_type, O_to_S = {}, {}
    S_to_Os = defaultdict(list)
    for s_i in idx_S:
        for nb in tree.query_ball_point(pos_w[s_i], 1.85):
            if sp[nb] == "O":
                O_type[nb] = "SO4"
                O_to_S[nb] = int(s_i)
                S_to_Os[int(s_i)].append(int(nb))

    heavy_pam = np.where((sp == "C") | (sp == "N"))[0]
    pam_O = []
    for o_i in idx_O:
        if o_i in O_type:
            continue
        if any(sp[nb] == "C" for nb in tree.query_ball_point(pos_w[o_i], 1.55)):
            O_type[o_i] = "PAM"
            pam_O.append(int(o_i))
        else:
            O_type[o_i] = "W"

    pam_heavy = sorted(list(heavy_pam) + pam_O)
    adj = defaultdict(list)
    if pam_heavy:
        sub_tree = cKDTree(pos_w[pam_heavy], boxsize=L)
        for a, b in sub_tree.query_pairs(1.85):
            u, v = pam_heavy[a], pam_heavy[b]
            adj[u].append(v)
            adj[v].append(u)

    atom_to_chain = {}
    cid = 0
    for u in pam_heavy:
        if u in atom_to_chain:
            continue
        stack = [u]
        atom_to_chain[u] = cid
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb not in atom_to_chain:
                    atom_to_chain[nb] = cid
                    stack.append(nb)
        cid += 1

    amide_id = 0
    O_pam_to_amide, N_pam_to_amide, amide_to_chain = {}, {}, {}
    for o_i in pam_O:
        c_nbrs = [nb for nb in adj[o_i] if sp[nb] == "C"]
        if c_nbrs:
            c_i = c_nbrs[0]
            n_nbrs = [nb for nb in adj[c_i] if sp[nb] == "N"]
            O_pam_to_amide[o_i] = amide_id
            amide_to_chain[amide_id] = atom_to_chain[o_i]
            for n_i in n_nbrs:
                N_pam_to_amide[n_i] = amide_id
            amide_id += 1

    idx_Ow = np.array([i for i in idx_O if O_type[i] == "W"], dtype=int)
    idx_OSO4 = np.array([i for i in idx_O if O_type[i] == "SO4"], dtype=int)
    idx_OPAM = np.array(sorted(pam_O), dtype=int)

    Ow_to_Hs, N_to_Hs = defaultdict(list), defaultdict(list)
    for h_i in idx_H:
        best, best_d = None, 9.9
        for nb in tree.query_ball_point(pos_w[h_i], 1.25):
            if sp[nb] in ("O", "N"):
                d = float(np.linalg.norm(pbc_vec(pos_w[nb], pos_w[h_i], L)))
                if d < best_d:
                    best_d, best = d, int(nb)
        if best is not None:
            if sp[best] == "O" and O_type.get(best) == "W":
                Ow_to_Hs[best].append(int(h_i))
            elif sp[best] == "N":
                N_to_Hs[best].append(int(h_i))

    return {
        "idx_Zn": idx_Zn, "idx_S": idx_S, "idx_N": idx_N,
        "idx_Ow": idx_Ow, "idx_OSO4": idx_OSO4, "idx_OPAM": idx_OPAM,
        "O_type": O_type, "O_to_S": O_to_S, "S_to_Os": S_to_Os,
        "atom_to_chain": atom_to_chain, "O_pam_to_amide": O_pam_to_amide,
        "N_pam_to_amide": N_pam_to_amide, "amide_to_chain": amide_to_chain,
        "Ow_to_Hs": Ow_to_Hs, "N_to_Hs": N_to_Hs,
    }


def analyze_system(label, xyz_path, n_sample=80, collect_q_hist=False):
    _, frames = read_extxyz_frames(xyz_path, n_sample=n_sample, start_frac=0.2)
    L0, sp0, pos0 = frames[0]
    topo = build_topology(sp0, pos0, L0)
    idx_Zn, idx_S, idx_N = topo["idx_Zn"], topo["idx_S"], topo["idx_N"]
    idx_Ow, idx_OSO4, idx_OPAM = topo["idx_Ow"], topo["idx_OSO4"], topo["idx_OPAM"]
    idx_Oall = np.concatenate([idx_Ow, idx_OSO4, idx_OPAM]) if len(idx_OPAM) else np.concatenate([idx_Ow, idx_OSO4])

    cn_cnt, dent_cnt, cluster_cnt = Counter(), Counter(), Counter()
    tau5_l, oct_l, q_vals_all, ww_perc = [], [], [], []
    sh2_pam_ge1 = same_chain_ssip = same_amide_ssip = same_amide_cip = 0
    so4_free_obs = so4_free_nh = so4_coord_obs = so4_coord_nh = zn_obs = 0

    for fi, (L, _, pos) in enumerate(frames):
        pos_w = pos % L
        tree_Oall = cKDTree(pos_w[idx_Oall], boxsize=L)
        tree_Ow = cKDTree(pos_w[idx_Ow], boxsize=L)
        zn_so4, so4_zn = defaultdict(set), defaultdict(set)
        amide_so4, chain_so4 = defaultdict(set), defaultdict(set)
        so4_nh_set = set()

        if len(idx_N) and len(idx_OSO4):
            tree_OSO4 = cKDTree(pos_w[idx_OSO4], boxsize=L)
            for n_i in idx_N:
                hs = topo["N_to_Hs"][int(n_i)]
                cid = topo["atom_to_chain"][int(n_i)]
                aid = topo["N_pam_to_amide"].get(int(n_i))
                for ci in tree_OSO4.query_ball_point(pos_w[n_i], 3.50):
                    o_s = int(idx_OSO4[ci])
                    if check_hb(pos_w, int(n_i), hs, o_s, L):
                        s_i = topo["O_to_S"][o_s]
                        so4_nh_set.add(s_i)
                        chain_so4[cid].add(s_i)
                        if aid is not None:
                            amide_so4[aid].add(s_i)

        coord_so4 = set()
        for zn_i in idx_Zn:
            zn_i = int(zn_i)
            zn_obs += 1
            o_nbrs = [int(idx_Oall[c]) for c in tree_Oall.query_ball_point(pos_w[zn_i], 2.80)]
            ow_l = [o for o in o_nbrs if topo["O_type"][o] == "W"]
            so4_o = [o for o in o_nbrs if topo["O_type"][o] == "SO4"]
            cn = len(o_nbrs)
            cn_cnt[cn] += 1
            s_cnt = Counter(topo["O_to_S"][o] for o in so4_o)
            for s_i, d in s_cnt.items():
                dent_cnt[d] += 1
                zn_so4[zn_i].add(s_i)
                so4_zn[s_i].add(zn_i)
                coord_so4.add(s_i)

            if cn in (5, 6):
                vecs = np.array([pbc_vec(pos_w[zn_i], pos_w[o], L) for o in o_nbrs])
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
                angs = np.sort(np.degrees(np.arccos(np.clip((vecs @ vecs.T)[np.triu_indices(cn, 1)], -1, 1))))
                if cn == 5:
                    tau5_l.append((angs[-1] - angs[-2]) / 60.0)
                else:
                    oct_l.append(float(np.mean((angs[:12] - 90.0) ** 2)))

            hit_am, hit_ch = set(), set()
            for ow_i in ow_l:
                hs = topo["Ow_to_Hs"][ow_i]
                for c in tree_Oall.query_ball_point(pos_w[ow_i], 3.50):
                    acc = int(idx_Oall[c])
                    if topo["O_type"].get(acc) == "PAM" and check_hb(pos_w, ow_i, hs, acc, L):
                        hit_ch.add(topo["atom_to_chain"][acc])
                        aid = topo["O_pam_to_amide"].get(acc)
                        if aid is not None:
                            hit_am.add(aid)
            if hit_ch:
                sh2_pam_ge1 += 1
            if any((s_i not in s_cnt) for cid in hit_ch for s_i in chain_so4.get(cid, ())):
                same_chain_ssip += 1
            if any((s_i not in s_cnt) for aid in hit_am for s_i in amide_so4.get(aid, ())):
                same_amide_ssip += 1
            if any((s_i in s_cnt) for aid in hit_am for s_i in amide_so4.get(aid, ())):
                same_amide_cip += 1

        for s_i in idx_S:
            s_i = int(s_i)
            if s_i in coord_so4:
                so4_coord_obs += 1
                if s_i in so4_nh_set:
                    so4_coord_nh += 1
            else:
                so4_free_obs += 1
                if s_i in so4_nh_set:
                    so4_free_nh += 1

        vis = set()
        for z in idx_Zn:
            z = int(z)
            if z in vis:
                continue
            q_bfs = [z]
            vis.add(z)
            cz, cs = [z], set()
            while q_bfs:
                cur = q_bfs.pop()
                for s_i in zn_so4[cur]:
                    if s_i not in cs:
                        cs.add(s_i)
                        for z2 in so4_zn[s_i]:
                            if z2 not in vis:
                                vis.add(z2)
                                cz.append(z2)
                                q_bfs.append(z2)
            nz, ns_c = len(cz), len(cs)
            if nz == 1 and ns_c == 0:
                cluster_cnt["SSIP_Zn1"] += 1
            elif nz == 1 and ns_c == 1:
                cluster_cnt["CIP_Zn1"] += 1
            elif nz == 1 and ns_c >= 2:
                cluster_cnt["MultiSO4_Zn1"] += 1
            elif nz == 2:
                cluster_cnt["Dimer_Zn2"] += 2
            else:
                cluster_cnt["TrimerPlus_Zn3p"] += nz

        if fi % 2 == 0:
            ow_pos = pos_w[idx_Ow]
            _, n4 = tree_Ow.query(ow_pos, k=5)
            v = ow_pos[n4[:, 1:5]] - ow_pos[:, None, :]
            v -= L * np.round(v / L)
            v /= np.linalg.norm(v, axis=2, keepdims=True)
            s = np.zeros(len(idx_Ow))
            for a in range(4):
                for b in range(a + 1, 4):
                    s += (np.sum(v[:, a, :] * v[:, b, :], axis=1) + 1.0 / 3.0) ** 2
            q_vals_all.append(1.0 - 0.375 * s)

            par = list(range(len(idx_Ow)))
            def find(x):
                while par[x] != x:
                    par[x] = par[par[x]]
                    x = par[x]
                return x

            for a, b in tree_Ow.query_pairs(3.50):
                oa, ob = int(idx_Ow[a]), int(idx_Ow[b])
                if check_hb(pos_w, oa, topo["Ow_to_Hs"][oa], ob, L) or check_hb(pos_w, ob, topo["Ow_to_Hs"][ob], oa, L):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        par[ra] = rb
            cc = Counter(find(x) for x in range(len(idx_Ow)))
            ww_perc.append(max(cc.values()) / len(idx_Ow) * 100.0)

    q_flat = np.concatenate(q_vals_all)
    q_hist = None
    if collect_q_hist:
        bins = np.linspace(0.0, 1.0, 51)
        h, edges = np.histogram(q_flat, bins=bins, density=True)
        q_hist = {
            "centers": [round(float(x), 3) for x in 0.5 * (edges[:-1] + edges[1:])],
            "density": [round(float(x), 4) for x in h],
        }

    return {
        "label": label,
        "CN5_pct": round(cn_cnt[5] / zn_obs * 100, 1),
        "CN6_pct": round(cn_cnt[6] / zn_obs * 100, 1),
        "tau5": round(float(np.mean(tau5_l)), 3) if tau5_l else None,
        "oct_var": round(float(np.mean(oct_l)), 1) if oct_l else None,
        "monodentate_SO4_pct": round(dent_cnt[1] / max(1, sum(dent_cnt.values())) * 100, 1),
        "SSIP_Zn1_pct": round(cluster_cnt["SSIP_Zn1"] / zn_obs * 100, 1),
        "CIP_Zn1_pct": round(cluster_cnt["CIP_Zn1"] / zn_obs * 100, 1),
        "MultiSO4_Zn1_pct": round(cluster_cnt["MultiSO4_Zn1"] / zn_obs * 100, 1),
        "Dimer_Zn2_pct": round(cluster_cnt["Dimer_Zn2"] / zn_obs * 100, 1),
        "TrimerPlus_Zn3p_pct": round(cluster_cnt["TrimerPlus_Zn3p"] / zn_obs * 100, 1),
        "Zn_2ndShell_PAM_pct": round(sh2_pam_ge1 / zn_obs * 100, 1),
        "Free_SO4_NH_pct": round(so4_free_nh / max(1, so4_free_obs) * 100, 1),
        "Coord_SO4_NH_pct": round(so4_coord_nh / max(1, so4_coord_obs) * 100, 1),
        "SameChain_Yoke_SSIP_pct": round(same_chain_ssip / zn_obs * 100, 1),
        "SameAmide_Yoke_SSIP_pct": round(same_amide_ssip / zn_obs * 100, 1),
        "SameAmide_CIP_ring_pct": round(same_amide_cip / zn_obs * 100, 1),
        "water_q_mean": round(float(np.mean(q_flat)), 4),
        "water_q_gt08_pct": round(float(np.mean(q_flat > 0.80)) * 100, 1),
        "water_q_lt05_pct": round(float(np.mean(q_flat < 0.50)) * 100, 1),
        "ww_percolation_pct": round(float(np.mean(ww_perc)), 1),
        "q_hist": q_hist,
    }


def analyze_300ps_yokes(xyz_3p30, start_frame=1200, n_frames=300):
    frames = read_consecutive_frames(xyz_3p30, start_frame=start_frame, n_frames=n_frames)
    L0, sp0, pos0 = frames[0]
    topo = build_topology(sp0, pos0, L0)
    idx_Zn, idx_N = topo["idx_Zn"], topo["idx_N"]
    idx_Ow, idx_OSO4, idx_OPAM = topo["idx_Ow"], topo["idx_OSO4"], topo["idx_OPAM"]
    idx_Oall = np.concatenate([idx_Ow, idx_OSO4, idx_OPAM])
    pos0_w = pos0 % L0
    tree0 = cKDTree(pos0_w, boxsize=L0)
    amide_atoms = {}
    for o_i, aid in topo["O_pam_to_amide"].items():
        c_i = [nb for nb in tree0.query_ball_point(pos0_w[o_i], 1.55) if sp0[nb] == "C"][0]
        n_i = [nb for nb in tree0.query_ball_point(pos0_w[c_i], 1.60) if sp0[nb] == "N"][0]
        amide_atoms[aid] = (o_i, c_i, n_i, topo["N_to_Hs"][n_i])

    angs, d_zns_l, d_wo_l, d_ns_l = [], [], [], []
    triple_occ = defaultdict(set)
    for fi, (L, _, pos) in enumerate(frames):
        pos_w = pos % L
        tree_Oall = cKDTree(pos_w[idx_Oall], boxsize=L)
        tree_OSO4 = cKDTree(pos_w[idx_OSO4], boxsize=L)
        am_s = defaultdict(list)
        for n_i in idx_N:
            hs = topo["N_to_Hs"][int(n_i)]
            aid = topo["N_pam_to_amide"].get(int(n_i))
            for ci in tree_OSO4.query_ball_point(pos_w[n_i], 3.50):
                o_s = int(idx_OSO4[ci])
                if check_hb(pos_w, int(n_i), hs, o_s, L):
                    am_s[aid].append((topo["O_to_S"][o_s], o_s, float(np.linalg.norm(pbc_vec(pos_w[n_i], pos_w[o_s], L)))))
        for zn_i in idx_Zn:
            zn_i = int(zn_i)
            o_nbrs = [int(idx_Oall[c]) for c in tree_Oall.query_ball_point(pos_w[zn_i], 2.80)]
            ow_l = [o for o in o_nbrs if topo["O_type"][o] == "W"]
            so4_1st = {topo["O_to_S"][o] for o in o_nbrs if topo["O_type"][o] == "SO4"}
            for ow_i in ow_l:
                hs = topo["Ow_to_Hs"][ow_i]
                for c in tree_Oall.query_ball_point(pos_w[ow_i], 3.50):
                    acc = int(idx_Oall[c])
                    if topo["O_type"].get(acc) == "PAM" and check_hb(pos_w, ow_i, hs, acc, L):
                        aid = topo["O_pam_to_amide"].get(acc)
                        for s_i, _, d_ns in am_s.get(aid, ()):
                            if s_i not in so4_1st:
                                _, c_p, _, _ = amide_atoms[aid]
                                v1 = pbc_vec(pos_w[c_p], pos_w[zn_i], L)
                                v2 = pbc_vec(pos_w[c_p], pos_w[s_i], L)
                                ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1))))
                                angs.append(ang)
                                d_zns_l.append(float(np.linalg.norm(pbc_vec(pos_w[zn_i], pos_w[s_i], L))))
                                d_wo_l.append(float(np.linalg.norm(pbc_vec(pos_w[ow_i], pos_w[acc], L))))
                                d_ns_l.append(d_ns)
                                triple_occ[(zn_i, aid, s_i)].add(fi)

    abins = np.linspace(40.0, 180.0, 29)
    ah, aedges = np.histogram(angs, bins=abins, density=True)
    top5 = sorted((len(v) for v in triple_occ.values()), reverse=True)[:5]
    return {
        "n_obs": len(angs),
        "angle_mean_deg": round(float(np.mean(angs)), 1),
        "angle_median_deg": round(float(np.median(angs)), 1),
        "angle_p10_deg": round(float(np.percentile(angs, 10)), 1),
        "angle_p90_deg": round(float(np.percentile(angs, 90)), 1),
        "d_Zn_S_mean_A": round(float(np.mean(d_zns_l)), 2),
        "d_Ow_OPAM_mean_A": round(float(np.mean(d_wo_l)), 2),
        "d_N_OSO4_mean_A": round(float(np.mean(d_ns_l)), 2),
        "top_triple_persistence_ps_of_300": top5,
        "angle_hist": {
            "centers": [round(float(x), 1) for x in 0.5 * (aedges[:-1] + aedges[1:])],
            "density": [round(float(x), 5) for x in ah],
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Reproduce Table S10 and Figure S17 metrics from GPUMD prod.xyz trajectories.")
    ap.add_argument("--traj-298k-dir", required=True, help="Directory containing <system>/prod.xyz (or <system>/Second/prod.xyz) at 298 K.")
    ap.add_argument("--traj-temp-dir", required=True, help="Directory containing <system>_253K/prod.xyz (or Second/prod.xyz) at 253 K.")
    ap.add_argument("--out-json", default="janus_yoke_complete_data.json", help="Output JSON summary path.")
    args = ap.parse_args()

    def locate(root, sub):
        for cand in (os.path.join(root, sub, "Second", "prod.xyz"), os.path.join(root, sub, "prod.xyz")):
            if os.path.exists(cand):
                return cand
        raise FileNotFoundError(f"Trajectory not found under {os.path.join(root, sub)}")

    records = []
    for sys_name in ["1-P0", "2-P1.5", "3-P3.0", "4-P4.5", "5-P6.0", "7-Z1.5", "8-Z4.5", "9-Z6.0"]:
        records.append(analyze_system(f"{sys_name}_298K", locate(args.traj_298k_dir, sys_name), n_sample=80, collect_q_hist=False))
    for sys_name in ["1-P0", "2-P1.5", "3-P3.0", "4-P4.5", "5-P6.0"]:
        records.append(analyze_system(f"{sys_name}_253K", locate(args.traj_temp_dir, f"{sys_name}_253K"), n_sample=50, collect_q_hist=True))

    yoke_300ps = analyze_300ps_yokes(locate(args.traj_298k_dir, "3-P3.0"))
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"systems": records, "yoke_300ps_3P30": yoke_300ps}, f, indent=2)
    print(f"Wrote {args.out_json} ({len(records)} state points).")


if __name__ == "__main__":
    main()
