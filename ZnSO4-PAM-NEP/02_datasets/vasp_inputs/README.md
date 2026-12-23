# VASP DFT Reference Labeling Settings

All 13,421 training configurations and 150 independent validation configurations were labeled using spin-restricted single-point density functional theory (DFT) in VASP with the PAW-PBE exchange–correlation functional and DFT-D3(BJ) dispersion correction (`IVDW = 12`, `ENCUT = 520 eV`, `EDIFF = 1e-6 eV`, `PREC = Accurate`, `LASPH = .TRUE.`, `ADDGRID = .TRUE.`, Gamma-only k-point sampling).

## PAW Pseudopotential Specifications (`POTCAR` omitted for VASP license compliance)

In compliance with VASP Software GmbH licensing terms, proprietary `POTCAR` files are not redistributed in this repository. Exact reproducibility is achieved by concatenating the following official VASP `PAW_PBE` pseudopotentials:

| Element | VASP `PAW_PBE` `TITEL` |
| :---: | :--- |
| **H** | `PAW_PBE H 15Jun2001` |
| **O** | `PAW_PBE O 08Apr2002` |
| **Zn** | `PAW_PBE Zn 06Sep2000` |
| **S** | `PAW_PBE S 06Sep2000` |
| **C** | `PAW_PBE C 08Apr2002` |
| **N** | `PAW_PBE N 08Apr2002` |
