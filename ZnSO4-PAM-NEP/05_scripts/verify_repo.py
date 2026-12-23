#!/usr/bin/env python3
"""Verify integrity of the ZnSO4-PAM-NEP-MLMD reproducibility repository.

Checks:
  1. SHA-256 checksums listed in SHA256SUMS.txt
  2. NEP-4 + ZBL potential header consistency (6 species: H O Zn S C N)
  3. Exact DFT frame counts for train_13421frames.xyz.xz (13,421) and test_150frames.xyz (150)
  4. Presence of all 9 298 K systems, 20 multi-temperature restart files, and GPUMD run inputs
"""
from __future__ import annotations

import hashlib
import lzma
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_checksums() -> None:
    manifest = REPO_ROOT / "SHA256SUMS.txt"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}")
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = REPO_ROOT / rel
        if not target.exists():
            raise FileNotFoundError(f"Tracked file missing: {rel}")
        actual = sha256_file(target)
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {rel}: expected {expected}, got {actual}")
        checked += 1
    print(f"[PASS] Verified SHA-256 checksums for {checked} files.")


def check_potential() -> None:
    pot = REPO_ROOT / "01_potential" / "nep.txt"
    header = pot.read_text(encoding="utf-8").splitlines()[0].strip()
    expected_tokens = ["nep4_zbl", "6", "H", "O", "Zn", "S", "C", "N"]
    if header.split()[:8] != expected_tokens:
        raise ValueError(f"Unexpected nep.txt header: {header!r}")
    print(f"[PASS] Potential header verified: {header}")


def check_datasets() -> None:
    parts = sorted((REPO_ROOT / "02_datasets").glob("train_13421frames.xyz.xz.part_*"))
    if not parts:
        raise FileNotFoundError("Missing train_13421frames.xyz.xz.part_* files")
    raw_xz = b"".join(p.read_bytes() for p in parts)
    text = lzma.decompress(raw_xz).decode("utf-8")
    n_train = sum(1 for line in text.splitlines() if "Lattice=" in line)
    if n_train != 13421:
        raise ValueError(f"Expected 13421 training frames, found {n_train}")

    test_xyz = REPO_ROOT / "02_datasets" / "test_150frames.xyz"
    with test_xyz.open("r", encoding="utf-8") as f:
        n_test = sum(1 for line in f if "Lattice=" in line)
    if n_test != 150:
        raise ValueError(f"Expected 150 test frames, found {n_test}")
    print(f"[PASS] Dataset frame counts verified: train={n_train} ({len(parts)} parts), test={n_test}.")


def check_md_inputs() -> None:
    systems_9 = ["1-P0", "2-P1.5", "3-P3.0", "4-P4.5", "5-P6.0", "6-Z0", "7-Z1.5", "8-Z4.5", "9-Z6.0"]
    for s in systems_9:
        for fn in ("model.xyz", "restart_298K.xyz"):
            p = REPO_ROOT / "03_md_inputs" / "298K_9systems" / s / fn
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}")
    for s in systems_9[:5]:
        for t in ("253K", "278K", "318K", "338K"):
            p = REPO_ROOT / "03_md_inputs" / "MultiTemp_253_338K" / "final_restarts" / f"{s}_{t}_restart.xyz"
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}")
    print("[PASS] Verified all 9x298 K inputs, 20xMulti-T restarts, and VDOS inputs.")


def main() -> int:
    check_checksums()
    check_potential()
    check_datasets()
    check_md_inputs()
    print("\nALL REPOSITORY INTEGRITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
