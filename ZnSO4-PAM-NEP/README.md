# Machine-Learning Molecular Dynamics of Aqueous $\text{ZnSO}_4$–PAM Hydrogel Electrolytes (NEP-4 + 17-Pair Flexible ZBL)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Engine: GPUMD](https://img.shields.io/badge/MD%20Engine-GPUMD-brightgreen.svg)](https://github.com/brucefan1983/GPUMD)
[![Potential: NEP-4 + ZBL](https://img.shields.io/badge/Potential-NEP--4%20%2B%2017--pair%20ZBL-orange.svg)](01_potential/nep.txt)

This repository provides the complete computational reproducibility package—including the production **NEP-4 + 17-pair flexible ZBL** machine-learning interatomic potential, full **13,421-frame** DFT training dataset, independent zero-overlap **150-frame** DFT validation set, GPUMD input files for all **38 formal molecular dynamics trajectories**, quantitative analysis summaries, and portable execution/verification scripts—supporting the manuscript:

> **Machine-Learning Molecular Dynamics Reveals Hydrogel-Mediated Solvation Restructuring, Hydrogen-Bond Frustration, and Anti-Freezing Transport in Aqueous ZnSO₄–PAM Electrolytes**

---

## Key Highlights.

- **Six-element aqueous polymer–salt potential (`H, O, Zn, S, C, N`)**: Trained via 5 rounds of active learning (`7,488 → 13,421` DFT frames) against PAW-PBE+D3(BJ) (`ENCUT = 520 eV`) reference calculations.
- **Custom 17-pair flexible ZBL short-range core**: Active on all 17 heavy/ionic pairs and disabled on the 4 covalent hydrogen pairs (`H–H`, `H–O`, `H–C`, `H–N`) to guarantee zero bond-cleavage events across all 38 formal trajectories while preserving accurate $\text{O–H}$ / $\text{N–H}$ / $\text{C–H}$ vibrational spectra.
- **Verified out-of-sample generalization** on an independent, zero-overlap 150-frame DFT test set (`24,990` atoms across 10 unseen compositions at `253`, `298`, and `338 K`):

| Metric | Energy (`meV/atom`) | Force (`meV/Å`) | Virial (`meV/atom`) | Stress (`GPa`) |
| :--- | :---: | :---: | :---: | :---: |
| **RMSE** | **4.66** | **68.59** | **5.53** | **0.100** |
| **MAE** | 3.92 | 49.17 | 4.14 | 0.074 |
| **$R^2$** | 0.9994 | 0.9923 | 0.9777 | 0.9772 |

---

## Repository Structure

```text
ZnSO4-PAM-NEP-MLMD/
├── README.md                          # Project documentation, tables, and reproducibility guide
├── LICENSE                            # MIT License
├── SHA256SUMS.txt                     # Cryptographic checksums for all tracked computational files
├── 01_potential/
│   ├── nep.txt                        # Canonical Round-5 NEP-4 + ZBL production potential (413 KB)
│   ├── nep.in                         # Final NEP-4 training hyperparameters (Round 5)
│   ├── zbl.in                         # Custom 17-pair flexible ZBL repulsive cutoffs (r_in, r_out)
│   └── training_logs/                 # Active-learning Rounds 1–5 nep.in, loss.out & Round-5 parity logs
├── 02_datasets/
│   ├── vasp_inputs/                   # Representative VASP INCAR, KPOINTS & PAW_PBE pseudopotential versions
│   ├── train_13421frames.xyz.xz.part_* # Complete 13,421-frame DFT training set (3 x <=20 MB xz parts, 44.3 MB total)
│   ├── test_150frames.xyz             # Independent zero-overlap 150-frame DFT test set (2.78 MB)
│   ├── test_150_metadata.csv          # Per-frame composition box, temperature (253/298/338 K) & DFT audit table
│   └── test_150_outputs/              # NEP-4 test-set predictions (energy, force, stress, virial)
├── 03_md_inputs/
│   ├── 298K_9systems/                 # Orthogonal 9-system matrix (1-P0 to 9-Z6.0): model.xyz, restart_298K.xyz, run_298K.in
│   ├── MultiTemp_253_338K/            # 20 multi-temperature runs (5 PAM x 253/278/318/338 K): run_*.in & final_restarts/
│   └── VDOS_NVE_298K/                 # 9 pure-NVE vibrational density of states runs (0.5 fs, 24 ps): run_vdos.in
├── 04_analyzed_data/
│   ├── formal_298K_summary.json       # Complete 9-system 298 K solvation, H-bond, bond-integrity & transport audit
│   ├── formal_temp_summary.json       # Complete 20-run (253–338 K) multi-temperature thermodynamic, solvation & transport audit
│   ├── formal_vdos_summary.json       # Complete 9-system VDOS peak & NVE energy conservation audit
│   └── validation_metrics.json        # Test-150 accuracy, ZBL pair table, covalent bond bounds & kinetic lifetimes
└── 05_scripts/
    ├── run_298K.sh                    # Portable GPUMD launcher for the 9 formal 298 K trajectories
    ├── run_multitemp.sh               # Portable GPUMD launcher for the 20 multi-temperature trajectories
    ├── run_vdos.sh                    # Portable GPUMD launcher for the 9 pure-NVE VDOS trajectories
    ├── analyze_trajectory.py          # Post-processing code (RDF/CN, SSIP/CIP/AGG, H-bonds, MSD/D/sigma_NE, VDOS)
    └── verify_repo.py                 # Standalone Python 3 verification script (checksums, frame counts & inputs)
```

---

## Orthogonal Electrolyte Composition Matrix (298 K Formal MD)

All nine electrolyte boxes follow an orthogonal two-axis design centered on `3-P3.0` (`24 ZnSO₄ + 8 PAM₁₂ + 1445 H₂O`), where `PAM₁₂` denotes a 12-monomer polyacrylamide chain (`854 Da`).

| System | Series | $\text{ZnSO}_4$ | $\text{PAM}_{12}$ | $\text{H}_2\text{O}$ | Total Atoms | Equil. Box $L$ ($\text{Å}$) | Density $\rho$ ($\text{g cm}^{-3}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1-P0` | Primary PAM (0.0 g) | 24 | 0 | 1445 | 4,479 | 34.66 | 1.193 |
| `2-P1.5` | Primary PAM (1.5 g) | 24 | 4 | 1445 | 4,967 | 35.71 | 1.216 |
| `3-P3.0` | Center (3.0 g PAM / 3.0 g Salt) | 24 | 8 | 1445 | 5,455 | 36.71 | 1.233 |
| `4-P4.5` | Primary PAM (4.5 g) | 24 | 12 | 1445 | 5,943 | 37.64 | 1.251 |
| `5-P6.0` | Primary PAM (6.0 g) | 24 | 16 | 1445 | 6,431 | 38.56 | 1.262 |
| `6-Z0` | Salt Series (0.0 g Salt) | 0 | 8 | 1277 | 4,807 | 35.34 | 1.123 |
| `7-Z1.5` | Salt Series (1.5 g Salt) | 12 | 8 | 1361 | 5,131 | 36.04 | 1.181 |
| `8-Z4.5` | Salt Series (4.5 g Salt) | 36 | 8 | 1529 | 5,779 | 37.37 | 1.280 |
| `9-Z6.0` | Salt Series (6.0 g Salt) | 48 | 8 | 1613 | 6,103 | 38.00 | 1.320 |

---

## Formal MD Simulation Protocols (38 Trajectories, 75.5 ns Total)

1. **298 K Composition Sweep (`9` runs × `3.92 ns` = `35.28 ns`, `27.0 ns` production)**
   - 6-stage protocol (`03_md_inputs/298K_9systems/run_298K.in`): 20 ps low-$T$ relaxation (50 K, $\Delta t = 0.2\text{ fs}$) → 50 ps NVT heating (50→298 K, $\Delta t = 0.5\text{ fs}$) → 150 ps NPT compression (298 K, 1 bar) → 300 ps NVT mixing → 400 ps NPT equilibration → **3.0 ns NPT formal production** (`npt_scr`, 298 K, 1 bar).
2. **Multi-Temperature Sweep (`20` runs × `2.00 ns` = `40.00 ns`, `30.0 ns` production)**
   - Covers all 5 primary PAM loadings (`1-P0` through `5-P6.0`) at `253`, `278`, `318`, and `338 K` starting from the equilibrated `restart_298K.xyz` boxes (`03_md_inputs/MultiTemp_253_338K/run_*.in`): 100 ps NVT ramp → 400 ps NPT equilibration → **1.5 ns NPT production**.
3. **Vibrational Density of States (`9` runs × `29 ps` = `0.26 ns`, `216 ps` pure NVE)**
   - All 9 formulations starting from `restart_298K.xyz` (`03_md_inputs/VDOS_NVE_298K/run_vdos.in`): 5 ps NVT settle at 298 K → **24 ps pure NVE** ($\Delta t = 0.5\text{ fs}$, velocities dumped every 6 steps = 3.0 fs, Nyquist frequency 5,559 $\text{cm}^{-1}$).

---

## Quick Start & Reproducibility

### 1. Verify Repository Integrity & Dataset Frame Counts
```bash
python3 05_scripts/verify_repo.py
```

### 2. Reassemble & Decompress the Full 13,421-Frame Training Set
```bash
cat 02_datasets/train_13421frames.xyz.xz.part_* | xz -dc > 02_datasets/train_13421frames.xyz
# Produces 02_datasets/train_13421frames.xyz (13,421 extended-XYZ frames, ~200 MB)
```

### 3. Run Formal GPUMD Simulations
Ensure [GPUMD](https://github.com/brucefan1983/GPUMD) (`gpumd` binary supporting NEP-4 + flexible ZBL) is available on `PATH`, or specify `GPUMD_BIN=/path/to/gpumd`:

```bash
# Dry-run verification of all inputs without launching MD
bash 05_scripts/run_298K.sh --check
bash 05_scripts/run_multitemp.sh --check
bash 05_scripts/run_vdos.sh --check

# Launch a single system (e.g., center formulation 3-P3.0 at 298 K)
bash 05_scripts/run_298K.sh 3-P3.0

# Launch full production queues (writes outputs under runs/, leaving 03_md_inputs/ untouched)
bash 05_scripts/run_298K.sh
bash 05_scripts/run_multitemp.sh
bash 05_scripts/run_vdos.sh
```

### 4. Post-Process MD Trajectories
```bash
python3 05_scripts/analyze_trajectory.py solvation runs/298K/3-P3.0/prod.xyz --rcut 2.65
python3 05_scripts/analyze_trajectory.py hbonds    runs/298K/3-P3.0/prod.xyz --stride 10
python3 05_scripts/analyze_trajectory.py transport runs/298K/3-P3.0/prod.xyz --dt-ps 1.0 --temp 298
python3 05_scripts/analyze_trajectory.py vdos      runs/VDOS/3-P3.0/vdos.xyz --dt-fs 3.0
```

> **DFT Pseudopotentials**: Proprietary VASP `POTCAR` files are omitted for license compliance; exact `PAW_PBE` versions (`H 15Jun2001`, `O 08Apr2002`, `Zn 06Sep2000`, `S 06Sep2000`, `C 08Apr2002`, `N 08Apr2002`) are documented in [02_datasets/vasp_inputs/README.md](02_datasets/vasp_inputs/README.md).

---

## Active-Learning Dataset Evolution

| Round | Cumulative Training Frames | Key Additions |
| :---: | :---: | :--- |
| `round01` | 7,488 | Initial baseline solvation clusters, bulk $\text{ZnSO}_4$–$\text{H}_2\text{O}$ & PAM–$\text{H}_2\text{O}$ configurations |
| `round02` | 11,201 | Expanded high-concentration salt, PAM oligomer & mixed-solvation frames (+3,713) |
| `round03` | 11,251 | Targeted short-range repulsive / interfacial refinement (+50) |
| `round04` | 12,981 | Multi-temperature MD active learning + custom 17-pair flexible ZBL introduction (+1,730) |
| `round05` | **13,421** | High-loading PAM / high-salt / extreme-temperature (253–338 K) active-learning closure (+440) |

---

## Data Availability Note

Because raw atomic trajectories (`prod.xyz` and 3-fs `vdos.xyz`) total ~43 GB and exceed GitHub's single-file and repository size limits, raw trajectories are not hosted directly in this Git repository. All initial configurations, equilibrated restart structures, potential parameters, complete DFT training/test datasets, run scripts, and quantitative audit summaries required to reproduce every simulation and reported metric are provided here. Full raw trajectories are available from the corresponding author upon reasonable request.

---

## License

This repository is released under the [MIT License](LICENSE). If you use this potential, dataset, or simulation setup in your work, please cite the accompanying manuscript and [GPUMD](https://github.com/brucefan1983/GPUMD).
