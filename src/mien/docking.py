#!/usr/bin/env python3
"""Generate matched AutoDock Vina and Vina-Carb candidate pools.

The two pools use the same receptor and glycan PDBQT files, the same grid box
and random seed, and matched search settings.  AutoDock Vina runs the official
standard Vina scoring function, while Vina-Carb runs with its recommended
CHI parameters (``chi_coeff=1, chi_cutoff=2``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from tqdm import tqdm

from .geometry import _ligand_role, _semantic_keys
from .metrics import (
    CARVE_SCORE_CUTOFFS,
    carve_interface_mask,
    check_pose_validity,
    contact_matrix,
    evaluate_carve,
    protein_residue_keys,
)
from .runtime import configure_single_threaded_linear_algebra
from .topology import load_event_topology

ENGINES = ("vina", "vinacarb")


def _resolve_executable(value: str | Path, label: str) -> Path:
    raw = str(value).strip()
    if not raw:
        raise FileNotFoundError(f"No executable was provided for {label}")
    path = Path(raw).expanduser()
    if path.is_file():
        return path.resolve()
    located = shutil.which(raw)
    if located:
        return Path(located).resolve()
    raise FileNotFoundError(f"{label} executable was not found: {raw}")


def _vina_environment(vina_bin: Path, work_dir: Path, engine: str) -> dict[str, str]:
    env = os.environ.copy()
    if engine == "vinacarb":
        for parent in (vina_bin.parent, *vina_bin.parents):
            boost_lib = parent / "src/lib/programs/boost"
            if not boost_lib.exists():
                boost_lib = parent / "src/lib/programs/libboost"
            if boost_lib.exists():
                old = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = str(boost_lib) + ((":" + old) if old else "")
                env["VINA_CARB"] = str(parent.parent)
                break
    env["TMPDIR"] = str(work_dir)
    return env


def _vina_version(vina_bin: Path, engine: str) -> str:
    try:
        proc = subprocess.run(
            [str(vina_bin), "--version"],
            capture_output=True,
            text=True,
            env=_vina_environment(vina_bin, vina_bin.parent, engine),
            timeout=30,
        )
        text = " ".join(((proc.stdout or "") + " " + (proc.stderr or "")).split())
        return text[:300]
    except Exception as exc:
        return f"version_check_failed: {type(exc).__name__}: {exc}"


def _element_pdb(line: str) -> str:
    element = line[76:78].strip().upper()
    if element:
        return element
    name = line[12:16].strip().upper()
    if name[:2].isalpha() and name[:2] not in {
        "CA", "CB", "CG", "CD", "CE", "CZ", "ND", "NE", "NH", "NZ",
        "OD", "OE", "OG", "OH", "SD", "SG",
    }:
        return name[:2]
    return name[:1]


def _is_atom_line(line: str) -> bool:
    return line.startswith(("ATOM  ", "HETATM"))


def _coords_from_pdb_line(line: str) -> list[float]:
    return [float(line[30:38]), float(line[38:46]), float(line[46:54])]


def _heavy_pdb_atoms(path: Path) -> list[dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    for line in path.read_text(errors="ignore").splitlines():
        if not _is_atom_line(line):
            continue
        element = _element_pdb(line)
        if element in {"H", "D"}:
            continue
        atoms.append(
            {
                "line": line,
                "element": element,
                "name": line[12:16].strip().upper(),
                "resname": line[17:20].strip().upper(),
                "chain": line[21:22],
                "resseq": line[22:26],
                "icode": line[26:27],
                "coord": np.asarray(_coords_from_pdb_line(line), dtype=np.float64),
            }
        )
    return atoms


def _pdbqt_atype(line: str) -> str:
    return (line[77:79].strip() or line[76:78].strip()).upper()


def _is_pdbqt_hydrogen(line: str) -> bool:
    atype = _pdbqt_atype(line)
    return atype.startswith(("H", "D"))


def _pdbqt_heavy_indices(lines: list[str]) -> list[int]:
    return [i for i, line in enumerate(lines) if _is_atom_line(line) and not _is_pdbqt_hydrogen(line)]


def _sanitized_receptor_text(path: Path) -> str:
    lines: list[str] = []
    for line in path.read_text(errors="ignore").splitlines(keepends=True):
        if _is_atom_line(line) and line[17:20] == "MSE":
            line = line[:17] + "MET" + line[20:]
            if line[12:16].strip() == "SE":
                line = line[:12] + " SD " + line[16:]
                if len(line) >= 78:
                    line = line[:76] + " S" + line[78:]
        lines.append(line)
    return "".join(lines)


def _run_obabel(src: Path, dst: Path, executable: Path, *, rigid: bool, timeout: int) -> None:
    cmd = [str(executable), str(src), "-O", str(dst)]
    if rigid:
        cmd.append("-xr")
    cmd.extend(["-p", "7.4", "--partialcharge", "gasteiger"])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        tail = " ".join(((proc.stderr or "") + " " + (proc.stdout or "")).split())[-700:]
        raise RuntimeError(f"obabel failed rc={proc.returncode}: {tail}")


def _prepare_ligand(src_pdb: Path, raw_pdbqt: Path, final_pdbqt: Path) -> dict[str, Any]:
    """Convert a glycan and restore source heavy-atom/residue labels.

    Open Babel may collapse multi-residue glycans to ``UNL``.  Vina-Carb uses
    residue names and atom names to identify glycosidic linkages, so the
    original heavy-atom labels must be restored before docking.
    """
    src = _heavy_pdb_atoms(src_pdb)
    if not src:
        raise ValueError(f"No heavy glycan atoms in {src_pdb}")

    raw_lines = raw_pdbqt.read_text().splitlines()
    raw_hi = _pdbqt_heavy_indices(raw_lines)
    raw_xyz = np.asarray([_coords_from_pdb_line(raw_lines[i]) for i in raw_hi], dtype=np.float64)
    src_xyz = np.asarray([a["coord"] for a in src], dtype=np.float64)
    if len(raw_hi) != len(src):
        raise RuntimeError(f"glycan heavy-atom count changed in obabel: source={len(src)} pdbqt={len(raw_hi)}")
    dist, raw_to_src = cKDTree(src_xyz).query(raw_xyz)
    if len(set(int(v) for v in raw_to_src)) != len(src) or float(dist.max()) > 0.05:
        raise RuntimeError(f"glycan heavy-atom mapping failed: max_distance={float(dist.max()):.5f}")

    raw_to_src = [int(v) for v in raw_to_src]
    source_to_raw = {src_idx: raw_idx for raw_idx, src_idx in enumerate(raw_to_src)}
    out_lines: list[str] = []
    for raw_pos, line in enumerate(raw_lines):
        if _is_atom_line(line):
            if not _is_pdbqt_hydrogen(line):
                src_idx = raw_to_src[raw_hi.index(raw_pos)]
                original = src[src_idx]["line"]
                line = line[:12] + original[12:27] + line[27:]
            else:
                h_xyz = np.asarray(_coords_from_pdb_line(line), dtype=np.float64)
                nearest = int(cKDTree(raw_xyz).query(h_xyz)[1])
                src_idx = raw_to_src[nearest]
                original = src[src_idx]["line"]
                line = line[:17] + original[17:27] + line[27:]
        out_lines.append(line)

    final_pdbqt.write_text("\n".join(out_lines) + "\n")
    heavy_by_serial: dict[int, int] = {}
    output_heavy_order: list[int] = []
    for raw_pos, line in enumerate(out_lines):
        if _is_atom_line(line) and not _is_pdbqt_hydrogen(line):
            serial = int(line[6:11])
            source_idx = raw_to_src[raw_hi.index(raw_pos)]
            heavy_by_serial[serial] = source_idx
            output_heavy_order.append(source_idx)
    return {
        "source_heavy_atoms": len(src),
        "raw_heavy_atoms": len(raw_hi),
        "heavy_serial_to_source_index": heavy_by_serial,
        "heavy_order_to_source_index": output_heavy_order,
        "source_to_raw_heavy_index": {str(k): v for k, v in source_to_raw.items()},
        "mapping_max_distance": float(dist.max()),
    }


def _stable_seed(event_id: str, seed: int) -> int:
    payload = f"mien-real-dock:{seed}:{event_id}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:4], "little") & 0x7FFFFFFF
    return max(1, value)


def _grid_box(glycan_coords: np.ndarray, *, min_size: float, margin: float) -> dict[str, list[float]]:
    coords = np.asarray(glycan_coords, dtype=np.float64)
    center = coords.mean(axis=0)
    extent = np.ptp(coords, axis=0)
    size = np.maximum(float(min_size), extent + float(margin))
    return {
        "center": [float(x) for x in center],
        "size": [float(x) for x in size],
        "extent": [float(x) for x in extent],
    }


def _parse_pdbqt_modes(path: Path, mapping: dict[str, Any], source_count: int) -> list[dict[str, Any]]:
    lines = path.read_text(errors="ignore").splitlines()
    blocks: list[list[str]] = []
    current: list[str] = []
    saw_any = False
    for line in lines:
        if line.startswith("MODEL"):
            current = []
            saw_any = True
        elif line.startswith("ENDMDL"):
            if current:
                blocks.append(current)
            current = []
        else:
            current.append(line)
    if current and (saw_any or any(_is_atom_line(line) for line in current)):
        blocks.append(current)
    if not blocks:
        blocks = [lines]

    order_to_source = mapping.get("heavy_order_to_source_index")
    if order_to_source is None:
        raise ValueError("prepare mapping lacks heavy_order_to_source_index")
    order_to_source = [int(v) for v in order_to_source]
    if len(order_to_source) != source_count or sorted(order_to_source) != list(range(source_count)):
        raise ValueError(f"invalid heavy-atom order mapping: {len(order_to_source)} entries for {source_count} atoms")

    modes: list[dict[str, Any]] = []
    for mode_index, block in enumerate(blocks, start=1):
        atom_lines = [line for line in block if _is_atom_line(line) and not _is_pdbqt_hydrogen(line)]
        if not atom_lines:
            continue
        if len(atom_lines) != source_count:
            raise ValueError(
                f"mode {mode_index}: expected {source_count} heavy atoms, got {len(atom_lines)}"
            )
        # Vina/Vina-Carb preserves the ligand atom order in its output.  Output
        # serials can be renumbered, so map each output position through the
        # validated Open Babel -> source mapping recorded during preparation.
        output_order = [i for i, line in enumerate(block) if _is_atom_line(line) and not _is_pdbqt_hydrogen(line)]
        coords = np.empty((source_count, 3), dtype=np.float32)
        for line, source_idx in zip((block[i] for i in output_order), order_to_source):
            coords[source_idx] = np.asarray(_coords_from_pdb_line(line), dtype=np.float32)
        if coords.shape != (source_count, 3) or not np.isfinite(coords).all():
            continue
        remark = next((line for line in block if line.startswith("REMARK VINA RESULT:")), "")
        parts = remark.split()
        score = None
        if len(parts) >= 4:
            try:
                score = float(parts[3])
            except ValueError:
                score = None
        modes.append({"mode_index": mode_index, "coords": coords, "docking_score": score})
    return modes


def _candidate_metrics(topology: Any, coords: np.ndarray) -> dict[str, Any]:
    glycan = topology.glycan
    protein_keys, protein_residue_index = protein_residue_keys(topology)
    native_contacts = contact_matrix(
        topology.protein_coords,
        protein_residue_index,
        glycan.coords,
        glycan.residue_index,
        len(protein_keys),
        glycan.residue_count,
    )
    interface_mask = carve_interface_mask(topology, glycan.coords)
    validity = check_pose_validity(topology, coords, native_semantic_contacts=None)
    quality = evaluate_carve(
        topology,
        coords,
        native_contacts=native_contacts,
        interface_mask=interface_mask,
        pose_valid=bool(validity["valid"]),
        protein_residue_count=len(protein_keys),
        protein_residue_index=protein_residue_index,
    )
    lig_roles = np.asarray([_ligand_role(glycan.names[i], glycan.elements[i]) for i in range(glycan.atom_count)], dtype=np.int64)
    native_semantic = _semantic_keys(topology, glycan.coords, lig_roles)
    candidate_semantic = _semantic_keys(topology, coords, lig_roles)
    contact_ratio = len(candidate_semantic) / max(1, len(native_semantic))
    q = quality.to_dict()
    v = validity
    q.update(
        {
            "valid": int(bool(v["valid"])),
            "reason": str(v.get("reason", "")),
            "semantic_contacts": int(v.get("semantic_contacts", 0)),
            "protein_atoms": int(v.get("protein_atoms", 0)),
            "contact_retention": float(v.get("contact_retention", 0.0)),
            "contact_ratio": float(contact_ratio),
            "min_receptor_distance": float(v.get("min_receptor_distance", float("nan"))),
            "min_receptor_vdw_ratio": float(v.get("min_receptor_vdw_ratio", float("nan"))),
            "min_internal_vdw_ratio": float(v.get("min_internal_vdw_ratio", float("nan"))),
            "bond_error": float(v.get("bond_error", float("nan"))),
        }
    )
    return q


def _score_values(q: dict[str, Any]) -> dict[str, Any]:
    score = float(q["carve_score"])
    cls = "high" if score >= CARVE_SCORE_CUTOFFS[2] else "medium" if score >= CARVE_SCORE_CUTOFFS[1] else "acceptable" if score >= CARVE_SCORE_CUTOFFS[0] else "incorrect"
    class_index = {"incorrect": 0, "acceptable": 1, "medium": 2, "high": 3}[cls]
    return {
        "carve_score": score,
        "carve_level": q["carve_level"],
        "carve_score_class": q["carve_score_class"],
        "class_index": class_index,
        "fnat": float(q["fnat"]),
        "ormsd": float(q["ormsd"]),
        "irmsd": float(q["irmsd"]),
        "heavy_atom_rmsd": float(q["heavy_atom_rmsd"]),
        "dp": int(q["dp"]),
        "valid": int(q["valid"]),
        **{k: q[k] for k in (
            "reason", "semantic_contacts", "protein_atoms", "contact_retention",
            "contact_ratio", "min_receptor_distance", "min_receptor_vdw_ratio",
            "min_internal_vdw_ratio", "bond_error",
        )},
    }


def _prepare_event(job: dict[str, Any]) -> dict[str, Any]:
    configure_single_threaded_linear_algebra()
    row = job["row"]
    out_root = Path(job["out_root"])
    event_id = str(row["event_id"])
    prep_dir = out_root / "prepared" / event_id
    prep_dir.mkdir(parents=True, exist_ok=True)
    result_path = prep_dir / "prepare.json"
    if result_path.exists() and not job["force"]:
        try:
            cached = json.loads(result_path.read_text())
            if (
                cached.get("status") == "ok"
                and isinstance(cached.get("mapping", {}).get("heavy_order_to_source_index"), list)
                and (prep_dir / "receptor.pdbqt").exists()
                and (prep_dir / "ligand.pdbqt").exists()
            ):
                return cached
        except Exception:
            pass

    try:
        receptor_pdb = prep_dir / "receptor.source.pdb"
        receptor_pdb.write_text(_sanitized_receptor_text(Path(row["receptor_path"])))
        receptor_heavy = _heavy_pdb_atoms(receptor_pdb)
        glycan_heavy = _heavy_pdb_atoms(Path(row["glycan_path"]))
        if not receptor_heavy or not glycan_heavy:
            raise ValueError("empty receptor or glycan heavy-atom set")
        receptor_xyz = np.asarray([atom["coord"] for atom in receptor_heavy], dtype=np.float64)
        glycan_xyz = np.asarray([atom["coord"] for atom in glycan_heavy], dtype=np.float64)
        min_protein_glycan_distance = float(cKDTree(receptor_xyz).query(glycan_xyz, k=1)[0].min())
        if min_protein_glycan_distance <= 2.0:
            raise RuntimeError(
                "noncovalent guard failed: protein-glycan heavy-atom distance "
                f"is {min_protein_glycan_distance:.3f} A (<= 2.0 A)"
            )
        obabel_bin = Path(job["obabel_bin"])
        _run_obabel(
            receptor_pdb,
            prep_dir / "receptor.pdbqt",
            obabel_bin,
            rigid=True,
            timeout=int(job["obabel_timeout"]),
        )
        raw_ligand = prep_dir / "ligand.raw.pdbqt"
        _run_obabel(
            Path(row["glycan_path"]),
            raw_ligand,
            obabel_bin,
            rigid=False,
            timeout=int(job["obabel_timeout"]),
        )
        mapping = _prepare_ligand(Path(row["glycan_path"]), raw_ligand, prep_dir / "ligand.pdbqt")
        prep_meta = {
            "status": "ok",
            "event_id": event_id,
            "receptor_path": str(Path(row["receptor_path"]).resolve()),
            "glycan_path": str(Path(row["glycan_path"]).resolve()),
            "glycan_residue_count": int(row["glycan_residue_count"]),
            "noncovalent_guard": {
                "passed": True,
                "min_protein_glycan_heavy_distance": min_protein_glycan_distance,
                "distance_cutoff": 2.0,
            },
            "mapping": mapping,
        }
        result_path.write_text(json.dumps(prep_meta, indent=2))
        return prep_meta
    except Exception as exc:
        result = {"status": "failed", "event_id": event_id, "error": f"{type(exc).__name__}: {exc}"}
        result_path.write_text(json.dumps(result, indent=2))
        return result


def _safe_prepare_event(job: dict[str, Any]) -> dict[str, Any]:
    try:
        return _prepare_event(job)
    except Exception as exc:
        event_id = str(job.get("row", {}).get("event_id", "unknown"))
        return {
            "status": "failed",
            "event_id": event_id,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _dock_event(job: dict[str, Any]) -> dict[str, Any]:
    configure_single_threaded_linear_algebra()
    started_at = time.time()
    row = job["row"]
    out_root = Path(job["out_root"])
    event_id = str(row["event_id"])
    engine = str(job["engine"])
    run_dir = out_root / engine / "events" / event_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    if result_path.exists() and not job["force"]:
        try:
            cached = json.loads(result_path.read_text())
            pose_npz = Path(str(cached.get("pose_npz", "")))
            if cached.get("status") == "ok" and int(cached.get("n_modes", 0)) > 0 and pose_npz.exists():
                return cached
        except Exception:
            pass

    prep_dir = Path(job["out_root"]) / "prepared" / event_id
    prep_meta = json.loads((prep_dir / "prepare.json").read_text())
    vina_bin = Path(job["vina_bin"])
    topology = load_event_topology(row["complex_path"], row["receptor_path"], row["glycan_path"], event_id)
    box = _grid_box(
        topology.glycan.coords,
        min_size=float(job["min_box"]),
        margin=float(job["grid_margin"]),
    )
    seed = _stable_seed(event_id, int(job["seed"]))
    chi_coeff = 1.0 if engine == "vinacarb" else None
    chi_cutoff = 2.0 if engine == "vinacarb" else None
    ligand_pdbqt = prep_dir / "ligand.pdbqt"
    receptor_pdbqt = prep_dir / "receptor.pdbqt"
    config = {
        "event_id": event_id,
        "engine": engine,
        "vina_bin": str(vina_bin),
        "vina_version": job.get("vina_version", ""),
        "search": {
            "exhaustiveness": int(job["exhaustiveness"]),
            "num_modes": int(job["num_modes"]),
            "energy_range": float(job["energy_range"]),
            "cpu": 1,
            "seed": seed,
            "chi_coeff": chi_coeff,
            "chi_cutoff": chi_cutoff,
            "timeout": int(job["timeout"]),
        },
        "grid": box,
        "prep_meta": prep_meta,
    }

    base = {
        "event_id": event_id,
        "engine": engine,
        "status": "failed",
        "n_modes": 0,
        "error": "",
        **config,
    }
    try:
        cmd = [
            str(vina_bin),
            "--receptor", str(receptor_pdbqt),
            "--ligand", str(ligand_pdbqt),
            "--cpu", "1",
            "--seed", str(seed),
            "--exhaustiveness", str(int(job["exhaustiveness"])),
            "--num_modes", str(int(job["num_modes"])),
            "--energy_range", str(float(job["energy_range"])),
            "--out", "modes.pdbqt",
        ]
        if engine == "vinacarb":
            cmd.extend(["--chi_coeff", str(chi_coeff), "--chi_cutoff", str(chi_cutoff)])
        for key, value in zip(("x", "y", "z"), box["center"]):
            cmd.extend([f"--center_{key}", f"{value:.4f}"])
        for key, value in zip(("x", "y", "z"), box["size"]):
            cmd.extend([f"--size_{key}", f"{value:.4f}"])
        env = _vina_environment(vina_bin, run_dir, engine)
        log_path = run_dir / f"{engine}.log"
        with log_path.open("wb") as log:
            proc = subprocess.run(cmd, cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=int(job["timeout"]))
        log_text = log_path.read_text(errors="ignore")
        if proc.returncode != 0:
            raise RuntimeError(f"engine rc={proc.returncode}: {' '.join(log_text.split())[-500:]}")
        modes_path = run_dir / "modes.pdbqt"
        if not modes_path.exists() or modes_path.stat().st_size == 0:
            raise RuntimeError("engine produced no modes.pdbqt")
        modes = _parse_pdbqt_modes(modes_path, prep_meta["mapping"], int(row["glycan_atom_count"]))
        if not modes:
            raise RuntimeError("no finite heavy-atom modes could be parsed")
        vc_log = run_dir / "VC_log.txt"
        vc_text = vc_log.read_text(errors="ignore") if vc_log.exists() else ""
        recognized_linkages = sum(
            "penalties applied to" in line and "NOT applied" not in line
            for line in vc_text.splitlines()
        )
        unapplied = sum("NOT applied" in line for line in vc_text.splitlines())
        applied = recognized_linkages if engine == "vinacarb" else 0

        pose_dir = out_root / engine / "poses"
        pose_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        coords_list: list[np.ndarray] = []
        for mode in modes:
            q = _candidate_metrics(topology, mode["coords"])
            q.update(_score_values(q))
            idx = len(rows) + 1
            candidate_id = f"{event_id}__{idx:02d}"
            row_out = {
                "candidate_id": candidate_id,
                "event_id": event_id,
                "candidate_index": idx,
                "origin": engine,
                "rank_by_engine": idx,
                "docking_score": mode["docking_score"],
                "chi_coeff": chi_coeff,
                "chi_cutoff": chi_cutoff,
                "vc_applied_linkages": applied,
                "vc_unapplied_linkages": unapplied,
                "vc_recognized_linkages": recognized_linkages,
                **q,
            }
            rows.append(row_out)
            coords_list.append(mode["coords"])
        np.savez_compressed(pose_dir / f"{event_id}.npz", coords=np.stack(coords_list).astype(np.float32), rows=np.array(json.dumps(rows)))
        meta = {
            "meta": {
                "event_id": event_id,
                "engine": engine,
                "n_candidates": len(rows),
                "reference_first": False,
                "candidate_order": "engine_rank",
                "seed": seed,
                "grid": box,
                "chi_coeff": chi_coeff,
                "chi_cutoff": chi_cutoff,
                "exhaustiveness": int(job["exhaustiveness"]),
                "num_modes": int(job["num_modes"]),
                "energy_range": float(job["energy_range"]),
                "vc_applied_linkages": applied,
                "vc_unapplied_linkages": unapplied,
                "vc_recognized_linkages": recognized_linkages,
            },
            "rows": rows,
            "extras": [{"docking_score": r["docking_score"], "valid": r["valid"], "reason": r["reason"]} for r in rows],
        }
        (pose_dir / f"{event_id}.json").write_text(json.dumps(meta, ensure_ascii=True, indent=2))

        base.update(
            {
                "status": "ok",
                "n_modes": len(rows),
                "applied_linkages": applied,
                "unapplied_linkages": unapplied,
                "pose_npz": str((pose_dir / f"{event_id}.npz").resolve()),
                "pose_json": str((pose_dir / f"{event_id}.json").resolve()),
                "elapsed_seconds": float(time.time() - started_at),
            }
        )
    except subprocess.TimeoutExpired:
        base["error"] = f"timeout_after_{int(job['timeout'])}s"
    except Exception as exc:
        base["error"] = f"{type(exc).__name__}: {exc}"
    result_path.write_text(json.dumps(base, ensure_ascii=True, indent=2))
    return base


def _safe_dock_event(job: dict[str, Any]) -> dict[str, Any]:
    try:
        return _dock_event(job)
    except Exception as exc:
        return {
            "event_id": str(job.get("row", {}).get("event_id", "unknown")),
            "engine": str(job.get("engine", "unknown")),
            "status": "failed",
            "n_modes": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-csv", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=list(ENGINES))
    parser.add_argument("--vina-bin", default=os.environ.get("MIEN_VINA_EXECUTABLE", "vina"))
    parser.add_argument("--vinacarb-bin", default=os.environ.get("MIEN_VINACARB_EXECUTABLE", "vina-carb"))
    parser.add_argument("--obabel-bin", default=os.environ.get("MIEN_OBABEL_EXECUTABLE", "obabel"))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--num-modes", type=int, default=20)
    parser.add_argument("--energy-range", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-box", type=float, default=18.0)
    parser.add_argument("--grid-margin", type=float, default=12.0)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--obabel-timeout", type=int, default=120)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--event-ids-file", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    prepared = pd.read_csv(args.prepared_csv)
    prepared = prepared[prepared["split"].astype(str) == args.split].reset_index(drop=True)
    if args.event_ids_file:
        wanted = {line.strip() for line in Path(args.event_ids_file).read_text().splitlines() if line.strip()}
        prepared = prepared[prepared["event_id"].astype(str).isin(wanted)].reset_index(drop=True)
    if args.limit is not None:
        prepared = prepared.head(int(args.limit)).reset_index(drop=True)
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rows = prepared.to_dict("records")
    configured_binaries = {
        "vina": args.vina_bin,
        "vinacarb": args.vinacarb_bin,
    }
    binaries: dict[str, Path] = {}
    for engine in args.engines:
        binaries[engine] = _resolve_executable(configured_binaries[engine], engine)
    obabel_bin = _resolve_executable(args.obabel_bin, "Open Babel")
    versions = {
        engine: _vina_version(binaries[engine], engine)
        for engine in args.engines
    }
    force = bool(args.force) or not bool(args.resume)

    prep_jobs = [
        {
            "row": row,
            "out_root": str(out_root),
            "force": force,
            "obabel_bin": str(obabel_bin),
            "obabel_timeout": int(args.obabel_timeout),
        }
        for row in rows
    ]
    print(f"Preparing receptor/ligand PDBQT for {len(prep_jobs)} events with {args.workers} workers", flush=True)
    prepared_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(prep_jobs) or 1))) as pool:
        futures = [pool.submit(_safe_prepare_event, job) for job in prep_jobs]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Prepare"):
            prepared_results.append(future.result())
    ok_events = [r["event_id"] for r in prepared_results if r.get("status") == "ok"]
    (out_root / "prepare_summary.json").write_text(json.dumps(prepared_results, indent=2))
    print(f"Prepared {len(ok_events)}/{len(prepared_results)} events", flush=True)

    event_by_id = {str(row["event_id"]): row for row in rows}
    dock_jobs: list[dict[str, Any]] = []
    for event_id in sorted(ok_events):
        for engine in args.engines:
            dock_jobs.append(
                {
                    "row": event_by_id[event_id],
                    "out_root": str(out_root),
                    "engine": engine,
                    "vina_bin": str(binaries[engine]),
                    "vina_version": versions[engine],
                    "exhaustiveness": int(args.exhaustiveness),
                    "num_modes": int(args.num_modes),
                    "energy_range": float(args.energy_range),
                    "seed": int(args.seed),
                    "min_box": float(args.min_box),
                    "grid_margin": float(args.grid_margin),
                    "timeout": int(args.timeout),
                    "force": force,
                }
            )
    results: list[dict[str, Any]] = []
    print(f"Running {len(dock_jobs)} engine-case jobs with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(dock_jobs) or 1))) as pool:
        futures = [pool.submit(_safe_dock_event, job) for job in dock_jobs]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Dock"):
            results.append(future.result())
    (out_root / "docking_summary.json").write_text(json.dumps(results, indent=2))
    summary = pd.DataFrame(results)
    if not summary.empty:
        summary.to_csv(out_root / "docking_summary.csv", index=False)
        for engine in args.engines:
            engine_summary = summary[summary["engine"] == engine]
            if not engine_summary.empty:
                engine_summary.to_csv(out_root / f"docking_summary_{engine}.csv", index=False)
    print(summary[["engine", "status"]].value_counts().to_string() if not summary.empty else "No jobs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
