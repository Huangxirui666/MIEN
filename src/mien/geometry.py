"""Candidate pose generation without MD: rigid, torsion, and joint perturbations."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.spatial.transform import Rotation

from .metrics import (
    carve_interface_mask,
    check_pose_validity,
    contact_matrix,
    evaluate_carve,
    protein_residue_keys,
)
from .topology import EventTopology, _ligand_role, semantic_contacts

CLASS_INDEX = {"incorrect": 0, "acceptable": 1, "medium": 2, "high": 3}
ORIGIN_CODE = {"reference": 0, "rigid": 1, "torsion": 2, "joint": 3}
_RANDOMIZATION_DOMAIN = "mien-v2"
_ORDER_DOMAIN = "mien-v2-order-v1"


def stable_seed(event_id: str, seed: int = 42) -> int:
    payload = f"{_RANDOMIZATION_DOMAIN}:{seed}:{event_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


def candidate_order_token(
    event_id: str,
    seed: int,
    origin: str,
    coords: np.ndarray,
) -> str:
    """Deterministic candidate order independent of target/CARVE values."""
    digest = hashlib.sha256()
    digest.update(f"{_ORDER_DOMAIN}:{int(seed)}:{event_id}:{origin}:".encode("utf-8"))
    digest.update(np.round(np.asarray(coords, dtype=np.float64), 5).astype("<f4").tobytes())
    return digest.hexdigest()


def _rotate_around_axis(points: np.ndarray, origin: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-8:
        return points.copy()
    rot = Rotation.from_rotvec(axis / norm * float(angle)).as_matrix()
    return (points - origin) @ rot.T + origin


def _principal_axis(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0)
    cov = centered.T @ centered
    _, vecs = np.linalg.eigh(cov)
    axis = vecs[:, -1]
    k = int(np.argmax(np.abs(axis)))
    if axis[k] < 0:
        axis = -axis
    return axis / max(np.linalg.norm(axis), 1e-8)


def rigid_pose(
    topology: EventTopology,
    rng: np.random.Generator,
    *,
    angle_deg: float | None = None,
    long_axis: bool | None = None,
    translation: float | None = None,
) -> np.ndarray:
    glycan = topology.glycan
    points = glycan.coords.astype(np.float64)
    center = points.mean(axis=0)
    is_oligo = glycan.residue_count >= 2
    use_axis = bool(is_oligo and rng.random() < 0.55) if long_axis is None else bool(long_axis and is_oligo)
    # Anchoring a rotation at one glycan residue mimics pocket-local docking
    # moves and prevents nearly every sample from colliding with the receptor.
    anchor_residue = None
    if rng.random() < 0.65:
        anchor_residue = int(rng.integers(glycan.residue_count))
        atoms = glycan.residue_index == anchor_residue
        pivot = points[atoms].mean(axis=0)
    else:
        pivot = center
    if angle_deg is None:
        # Stratify over native-competition and far orientations.
        # Concentrate sampling near the native pose, while retaining far
        # rotations needed for medium/acceptable/incorrect supervision.
        u = rng.random()
        if u < 0.38:
            angle_deg = float(rng.uniform(0.0, 20.0))
        elif u < 0.68:
            angle_deg = float(rng.uniform(20.0, 70.0))
        elif u < 0.88:
            angle_deg = float(rng.uniform(70.0, 140.0))
        else:
            angle_deg = float(rng.uniform(140.0, 180.0))
    if translation is None:
        mode = rng.random()
        if mode < 0.55:
            shift = np.zeros(3)
        elif mode < 0.88:
            shift = rng.normal(size=3)
            shift *= rng.uniform(0.25, 1.5) / max(np.linalg.norm(shift), 1e-8)
        else:
            shift = rng.normal(size=3)
            shift *= rng.uniform(1.5, 3.0) / max(np.linalg.norm(shift), 1e-8)
    else:
        shift = np.zeros(3) if translation == 0 else rng.normal(size=3)
        shift *= translation / max(np.linalg.norm(shift), 1e-8)
    if use_axis:
        axis0 = _principal_axis(points)
        # Most samples stay near the long axis; every fourth is transverse.
        if rng.random() < 0.25:
            noise = rng.normal(size=3)
            axis = noise - np.dot(noise, axis0) * axis0
            axis /= max(np.linalg.norm(axis), 1e-8)
        else:
            noise = rng.normal(size=3)
            side = noise - np.dot(noise, axis0) * axis0
            side /= max(np.linalg.norm(side), 1e-8)
            tilt = math.radians(rng.uniform(0.0, 25.0))
            axis = math.cos(tilt) * axis0 + math.sin(tilt) * side
            if rng.random() < 0.5:
                axis = -axis
    else:
        axis = rng.normal(size=3)
        axis /= max(np.linalg.norm(axis), 1e-8)
    rot = Rotation.from_rotvec(axis * math.radians(angle_deg)).as_matrix()
    return ((points - pivot) @ rot.T + pivot + shift).astype(np.float32)


def torsion_pose(
    topology: EventTopology,
    rng: np.random.Generator,
    *,
    max_torsions: int = 2,
    min_angle_deg: float = 30.0,
    max_angle_deg: float = 150.0,
) -> np.ndarray | None:
    glycan = topology.glycan
    if glycan.residue_count < 2 or not glycan.cross_bonds:
        return None
    points = glycan.coords.astype(np.float64).copy()
    root_residue = 0
    # Group rotatable C-O bonds around each bridging oxygen.
    bridges: dict[int, list[tuple[int, int]]] = {}
    for i, j in glycan.cross_bonds:
        o = i if glycan.elements[i] == "O" else j if glycan.elements[j] == "O" else None
        if o is not None:
            bridges.setdefault(o, []).append((int(i), int(j)))
    bridge_ids = list(bridges)
    if not bridge_ids:
        return None
    rng.shuffle(bridge_ids)
    chosen = bridge_ids[: min(max_torsions, len(bridge_ids))]
    changed = False
    for o in chosen:
        # Choose one of the two sigma bonds around O; rotate the component that
        # excludes the reducing-end root residue.
        bond = bridges[o][int(rng.integers(len(bridges[o])))]
        a, b = bond
        graph = glycan.backbone_tree.copy()
        if not graph.has_edge(a, b):
            continue
        graph.remove_edge(a, b)
        try:
            components = list(nx.connected_components(graph))
        except nx.NetworkXError:
            continue
        root_nodes = {i for i in range(glycan.atom_count) if int(glycan.residue_index[i]) == root_residue}
        moving = next((comp for comp in components if not comp.intersection(root_nodes)), None)
        if not moving or len(moving) == glycan.atom_count:
            continue
        moving_idx = np.fromiter(moving, dtype=np.int64)
        angle = math.radians(rng.uniform(min_angle_deg, max_angle_deg))
        if rng.random() < 0.5:
            angle = -angle
        points[moving_idx] = _rotate_around_axis(points[moving_idx], points[a], points[b] - points[a], angle)
        changed = True
    return points.astype(np.float32) if changed else None


def joint_pose(topology: EventTopology, rng: np.random.Generator) -> np.ndarray | None:
    internal = torsion_pose(topology, rng, max_torsions=2)
    if internal is None:
        return rigid_pose(topology, rng)
    center = internal.mean(axis=0)
    angle = math.radians(float(rng.uniform(0.0, 180.0)))
    axis = rng.normal(size=3)
    axis /= max(np.linalg.norm(axis), 1e-8)
    rot = Rotation.from_rotvec(axis * angle).as_matrix()
    shift = rng.normal(size=3)
    shift *= float(rng.uniform(0.0, 2.0)) / max(np.linalg.norm(shift), 1e-8)
    return ((internal - center) @ rot.T + center + shift).astype(np.float32)


def _semantic_keys(topology: EventTopology, coords: np.ndarray, lig_roles: np.ndarray) -> set[tuple[int, int, str]]:
    tree = getattr(topology, "_protein_tree", None)
    pi, li, polar, chpi = semantic_contacts(
        topology.protein_coords, topology.protein_roles, coords, lig_roles, protein_tree=tree
    )
    keys: set[tuple[int, int, str]] = set()
    for p, l, is_p, is_c in zip(pi.tolist(), li.tolist(), polar.tolist(), chpi.tolist()):
        if is_p:
            keys.add((int(p), int(l), "p"))
        if is_c:
            keys.add((int(p), int(l), "c"))
    return keys


def _candidate_record(
    topology: EventTopology,
    coords: np.ndarray,
    origin: str,
    *,
    native_semantic: set[tuple[int, int, str]],
    native_contacts: np.ndarray,
    interface_mask: np.ndarray,
    protein_residue_index: np.ndarray,
    protein_residue_count: int,
    lig_roles: np.ndarray,
    min_contact_retention: float = 0.20,
) -> dict[str, Any] | None:
    validity = check_pose_validity(
        topology,
        coords,
        native_semantic_contacts=native_semantic,
        min_contact_retention=min_contact_retention,
    )
    if not bool(validity["valid"]):
        return None
    quality = evaluate_carve(
        topology,
        coords,
        native_contacts=native_contacts,
        interface_mask=interface_mask,
        pose_valid=True,
        protein_residue_count=protein_residue_count,
        protein_residue_index=protein_residue_index,
    )
    contacts = _semantic_keys(topology, coords, lig_roles)
    contact_ratio = len(contacts) / max(1, len(native_semantic))
    return {
        "coords": coords.astype(np.float32),
        "origin": origin,
        "quality": quality.to_dict(),
        "validity": validity,
        "contact_ratio": float(contact_ratio),
    }


def _select_candidates(
    pool: list[dict[str, Any]],
    reference: dict[str, Any],
    *,
    target: int,
    quotas: dict[str, int],
    dedup_rmsd: float,
) -> list[dict[str, Any]]:
    def pose_rmsd(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))

    selected: list[dict[str, Any]] = [reference]
    remaining = [
        card for card in pool
        if card is not reference and pose_rmsd(card["coords"], reference["coords"]) >= dedup_rmsd
    ]
    # Keep only the best duplicate within every 0.5 A neighborhood.
    remaining.sort(key=lambda c: (-c["quality"]["carve_score"], abs(math.log(max(c["contact_ratio"], 1e-6)))))
    unique: list[dict[str, Any]] = []
    for card in remaining:
        if all(pose_rmsd(card["coords"], other["coords"]) >= dedup_rmsd for other in selected + unique):
            unique.append(card)
    remaining = unique

    def preference(card: dict[str, Any], picked: list[dict[str, Any]]) -> tuple[float, float, float]:
        contact_target = -abs(math.log(max(card["contact_ratio"], 1e-6) / 1.0))
        clash = card["validity"]["min_receptor_vdw_ratio"]
        diversity = min(
            (pose_rmsd(card["coords"], other["coords"]) for other in picked),
            default=10.0,
        )
        origin_bonus = 0.25 if all(other["origin"] != card["origin"] for other in picked) else 0.0
        return (contact_target + 0.15 * diversity + origin_bonus, clash, card["quality"]["carve_score"])

    counts: dict[str, int] = {"high": 1, "medium": 0, "acceptable": 0, "incorrect": 0}
    for cls in ("high", "medium", "acceptable", "incorrect"):
        candidates = [c for c in remaining if c["quality"]["carve_score_class"] == cls]
        while candidates and counts[cls] < quotas.get(cls, 0) and len(selected) < target:
            best = max(candidates, key=lambda c: preference(c, selected))
            candidates = [c for c in candidates if c is not best]
            selected.append(best)
            counts[cls] += 1

    # Quotas are hard maxima.  A complex with few valid candidates keeps a
    # smaller pool instead of being padded with redundant high-quality poses.
    return selected


def generate_event_candidates(
    topology: EventTopology,
    *,
    target: int = 16,
    trials: int = 384,
    seed: int = 42,
    quotas: dict[str, int] | None = None,
    dedup_rmsd: float = 0.50,
) -> dict[str, Any]:
    if int(target) < 2:
        raise ValueError("target must be at least 2 so every event has one non-reference candidate")
    if quotas is None:
        # The high quota includes the reference candidate occupying slot 0.
        quotas = {"high": 1, "medium": 0, "acceptable": 0, "incorrect": 0}
        for i in range(int(target) - 1):
            quotas[("medium", "acceptable", "incorrect", "high")[i % 4]] += 1
    else:
        quotas = dict(quotas)
    if sum(quotas.values()) != target:
        raise ValueError("quota sum must equal target")
    rng = np.random.default_rng(stable_seed(topology.event_id, seed))
    glycan = topology.glycan
    lig_roles = np.array(
        [_ligand_role(glycan.names[i], glycan.elements[i]) for i in range(glycan.atom_count)],
        dtype=np.int64,
    )
    protein_keys, protein_residue_index = protein_residue_keys(topology)
    protein_residue_count = len(protein_keys)
    native_contacts = contact_matrix(
        topology.protein_coords,
        protein_residue_index,
        glycan.coords,
        glycan.residue_index,
        protein_residue_count,
        glycan.residue_count,
    )
    native_semantic = _semantic_keys(topology, glycan.coords, lig_roles)
    interface_mask = carve_interface_mask(topology, glycan.coords)
    reference = _candidate_record(
        topology,
        glycan.coords,
        "reference",
        native_semantic=native_semantic,
        native_contacts=native_contacts,
        interface_mask=interface_mask,
        protein_residue_index=protein_residue_index,
        protein_residue_count=protein_residue_count,
        lig_roles=lig_roles,
    )
    if reference is None:
        raise RuntimeError(f"Reference structure failed validity gate: {topology.event_id}")
    pool: list[dict[str, Any]] = []
    failures = {"rigid": 0, "torsion": 0, "joint": 0}
    for trial in range(trials):
        u = trial % 10
        origin = "torsion" if u < 3 else "joint" if u < 6 else "rigid"
        if origin == "rigid":
            coords = rigid_pose(topology, rng)
        elif origin == "torsion":
            coords = torsion_pose(topology, rng)
        else:
            coords = joint_pose(topology, rng)
        if coords is None:
            failures[origin] += 1
            continue
        card = _candidate_record(
            topology,
            coords,
            origin,
            native_semantic=native_semantic,
            native_contacts=native_contacts,
            interface_mask=interface_mask,
            protein_residue_index=protein_residue_index,
            protein_residue_count=protein_residue_count,
            lig_roles=lig_roles,
        )
        if card is None:
            failures[origin] += 1
        else:
            pool.append(card)
    selected = _select_candidates(
        pool,
        reference,
        target=target,
        quotas=quotas,
        dedup_rmsd=dedup_rmsd,
    )
    return pack_candidates(topology, selected, seed, failures)


def pack_candidates(topology: EventTopology, selected: list[dict[str, Any]],
                    seed: int, failures: dict[str, int]) -> dict[str, Any]:
    # Preserve the reference first.  Order the remaining candidates by a pose
    # digest that does not use CARVE or any other target value, so file order
    # cannot leak supervision into tie handling.
    ref = selected[0]
    others = selected[1:]
    for card in others:
        card["order_token"] = candidate_order_token(
            topology.event_id, seed, str(card["origin"]), card["coords"]
        )
    others.sort(key=lambda c: c["order_token"])
    selected = [ref] + others
    coords = np.stack([c["coords"] for c in selected]).astype(np.float32)
    rows = []
    extras = []
    for idx, card in enumerate(selected):
        q = card["quality"]
        v = card["validity"]
        cid = f"{topology.event_id}__{idx:02d}"
        cls = CLASS_INDEX[q["carve_score_class"]]
        rows.append({
            "candidate_id": cid,
            "event_id": topology.event_id,
            "candidate_index": idx,
            "origin": card["origin"],
            "carve_score": q["carve_score"],
            "carve_level": q["carve_level"],
            "carve_score_class": q["carve_score_class"],
            "class_index": cls,
            "fnat": q["fnat"],
            "ormsd": q["ormsd"],
            "irmsd": q["irmsd"],
            "heavy_atom_rmsd": q["heavy_atom_rmsd"],
            "dp": q["dp"],
            "valid": 1,
            "semantic_contacts": v["semantic_contacts"],
            "contact_retention": v["contact_retention"],
            "contact_ratio": card["contact_ratio"],
            "min_receptor_distance": v["min_receptor_distance"],
            "min_receptor_vdw_ratio": v["min_receptor_vdw_ratio"],
            "min_internal_vdw_ratio": v["min_internal_vdw_ratio"],
            "bond_error": v["bond_error"],
        })
        extras.append({
            "origin": card["origin"],
            "validity": v,
            "quality": q,
        })
    meta = {
        "event_id": topology.event_id,
        "n_candidates": len(selected),
        "reference_first": True,
        "candidate_order": "sha256_pose_digest_independent_of_target",
        "seed": seed,
        "class_counts": {name: sum(r["carve_score_class"] == name for r in rows) for name in CLASS_INDEX},
        "trial_failures": failures,
    }
    return {"coords": coords, "rows": rows, "meta": meta, "extras": extras}


def save_event_candidates(result: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    event_id = result["meta"]["event_id"]
    path = out / f"{event_id}.npz"
    staging_path = path.with_suffix(".npz.partial")
    with staging_path.open("wb") as f:
        np.savez_compressed(f, coords=result["coords"], rows=np.array(json.dumps(result["rows"])))
    staging_path.replace(path)
    meta_path = out / f"{event_id}.json"
    meta_path.write_text(json.dumps({"meta": result["meta"], "rows": result["rows"], "extras": result["extras"]}, ensure_ascii=False, indent=2))
    return path


def load_event_candidates(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as payload:
        coords = payload["coords"]
        rows = json.loads(str(payload["rows"].item()))
    meta_payload = json.loads(path.with_suffix(".json").read_text())
    return {
        "coords": coords,
        "rows": rows,
        "meta": meta_payload["meta"],
        "extras": meta_payload["extras"],
    }
