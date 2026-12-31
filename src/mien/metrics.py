"""Official CARVE metrics plus structural-validity checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from .topology import EventTopology, GlycanTopology, _ligand_role, _vdw, semantic_contacts

CARVE_SCORE_CUTOFFS = (0.3009, 0.5316, 0.8174)
RMSD_THRESHOLDS = {
    1: (0.75, 1.25, 2.00),
    2: (1.00, 1.50, 3.00),
}
RMSD_THRESHOLDS_LONG = (2.00, 3.00, 4.00)
FNAT_THRESHOLDS = (0.80, 0.50, 0.20)
CARVE_SIGMAS = (1.60, 1.84, 1.60)  # Fnat, iRMSD, oRMSD


def rmsd(candidate: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None) -> float:
    candidate = np.asarray(candidate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        candidate = candidate[m]
        reference = reference[m]
    if candidate.size == 0:
        return float("inf")
    return float(np.sqrt(np.mean(np.sum((candidate - reference) ** 2, axis=-1))))


def rmsd_thresholds(dp: int) -> tuple[float, float, float]:
    if dp <= 1:
        return RMSD_THRESHOLDS[1]
    if dp == 2:
        return RMSD_THRESHOLDS[2]
    return RMSD_THRESHOLDS_LONG


def carve_interface_mask(
    topology: EventTopology,
    reference_coords: np.ndarray,
) -> np.ndarray:
    """Ring atoms of monosaccharides whose centroid lies within 8 A of a Cbeta/GLY CA."""
    glycan = topology.glycan
    anchors: list[np.ndarray] = []
    for atom in topology.protein_atoms:
        if atom.resname == "GLY" and atom.name == "CA":
            anchors.append(atom.coord)
        elif atom.resname != "GLY" and atom.name == "CB":
            anchors.append(atom.coord)
    if not anchors:
        return glycan.ring_mask.copy()
    anchor_arr = np.stack(anchors).astype(np.float32)
    interface_residues: set[int] = set()
    for r in range(glycan.residue_count):
        ring_atoms = np.flatnonzero((glycan.residue_index == r) & glycan.ring_mask)
        atoms = ring_atoms if len(ring_atoms) else np.flatnonzero(glycan.residue_index == r)
        if not len(atoms):
            continue
        centroid = np.asarray(reference_coords, dtype=np.float32)[atoms].mean(axis=0)
        if float(np.linalg.norm(anchor_arr - centroid[None, :], axis=1).min()) <= 8.0:
            interface_residues.add(r)
    mask = np.isin(glycan.residue_index, np.array(sorted(interface_residues), dtype=np.int64)) & glycan.ring_mask
    if mask.any():
        return mask
    return glycan.ring_mask.copy() if glycan.ring_mask.any() else np.ones(glycan.atom_count, dtype=bool)


def protein_residue_keys(topology: EventTopology) -> tuple[list[tuple[str, int, str]], np.ndarray]:
    keys: list[tuple[str, int, str]] = []
    lookup: dict[tuple[str, int, str], int] = {}
    idx = np.empty(len(topology.protein_atoms), dtype=np.int64)
    for i, atom in enumerate(topology.protein_atoms):
        key = atom.residue_id
        if key not in lookup:
            lookup[key] = len(keys)
            keys.append(key)
        idx[i] = lookup[key]
    return keys, idx


def contact_matrix(
    protein_coords: np.ndarray,
    protein_residue_index: np.ndarray,
    glycan_coords: np.ndarray,
    glycan_residue_index: np.ndarray,
    n_protein_residues: int,
    n_glycan_residues: int,
    cutoff: float = 4.0,
    protein_tree: cKDTree | None = None,
) -> np.ndarray:
    matrix = np.zeros((n_protein_residues, n_glycan_residues), dtype=bool)
    if len(protein_coords) == 0 or len(glycan_coords) == 0:
        return matrix
    tree = protein_tree or cKDTree(protein_coords)
    neighbors = tree.query_ball_point(glycan_coords, r=float(cutoff))
    for lig_atom, p_atoms in enumerate(neighbors):
        if not p_atoms:
            continue
        gr = int(glycan_residue_index[lig_atom])
        for pa in p_atoms:
            matrix[int(protein_residue_index[pa]), gr] = True
    return matrix


def boundary_distance(error: float, high: float, medium: float, acceptable: float) -> float:
    if error <= high:
        return float(error / high)
    if error <= medium:
        return 1.0 + (error - high) / (medium - high)
    return 2.0 + (error - medium) / (acceptable - medium)


def carve_score(fnat: float, ormsd: float, irmsd: float, dp: int) -> float:
    high, medium, acceptable = rmsd_thresholds(dp)
    distances = (
        boundary_distance(1.0 - float(fnat), 0.20, 0.50, 0.80),
        boundary_distance(float(irmsd), high, medium, acceptable),
        boundary_distance(float(ormsd), high, medium, acceptable),
    )
    similarities = [1.0 / (1.0 + (d / sigma) ** 2) for d, sigma in zip(distances, CARVE_SIGMAS)]
    return float(3.0 / sum(1.0 / max(s, 1e-12) for s in similarities))


def carve_score_class(score: float) -> str:
    if score >= CARVE_SCORE_CUTOFFS[2]:
        return "high"
    if score >= CARVE_SCORE_CUTOFFS[1]:
        return "medium"
    if score >= CARVE_SCORE_CUTOFFS[0]:
        return "acceptable"
    return "incorrect"


def carve_level(fnat: float, ormsd: float, irmsd: float, dp: int) -> str:
    high, medium, acceptable = rmsd_thresholds(dp)
    if fnat >= FNAT_THRESHOLDS[0] and ormsd <= high and irmsd <= high:
        return "high"
    if fnat >= FNAT_THRESHOLDS[1] and ormsd <= medium and irmsd <= medium:
        return "medium"
    if fnat >= FNAT_THRESHOLDS[2] and ormsd <= acceptable and irmsd <= acceptable:
        return "acceptable"
    return "incorrect"


@dataclass(frozen=True)
class PoseQuality:
    carve_score: float
    carve_level: str
    carve_score_class: str
    fnat: float
    ormsd: float
    irmsd: float
    heavy_atom_rmsd: float
    dp: int
    valid: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_carve(
    topology: EventTopology,
    candidate_coords: np.ndarray,
    *,
    reference_coords: np.ndarray | None = None,
    native_contacts: np.ndarray | None = None,
    interface_mask: np.ndarray | None = None,
    pose_valid: bool | None = None,
    protein_residue_count: int | None = None,
    protein_residue_index: np.ndarray | None = None,
    protein_tree: cKDTree | None = None,
) -> PoseQuality:
    glycan = topology.glycan
    reference = glycan.coords if reference_coords is None else np.asarray(reference_coords, dtype=np.float32)
    candidate = np.asarray(candidate_coords, dtype=np.float32)
    pro_coords = topology.protein_coords
    if protein_residue_index is None or protein_residue_count is None:
        _keys, protein_residue_index = protein_residue_keys(topology)
        protein_residue_count = len(_keys)
    dp = max(1, glycan.residue_count)
    tree = protein_tree or getattr(topology, "_protein_tree", None) or cKDTree(pro_coords)
    topology._protein_tree = tree  # type: ignore[attr-defined]
    candidate_contacts = contact_matrix(
        pro_coords,
        protein_residue_index,
        candidate,
        glycan.residue_index,
        protein_residue_count,
        dp,
        protein_tree=tree,
    )
    if native_contacts is None:
        native_contacts = contact_matrix(
            pro_coords,
            protein_residue_index,
            reference,
            glycan.residue_index,
            protein_residue_count,
            dp,
            protein_tree=tree,
        )
    native_contacts = np.asarray(native_contacts, dtype=bool)
    total = int(native_contacts.sum())
    fnat = float((native_contacts & candidate_contacts).sum() / total) if total else 0.0
    if not glycan.scaffold_mask.any():
        raise ValueError(f"Glycan scaffold is empty for event {topology.event_id}")
    ormsd = rmsd(candidate, reference, glycan.scaffold_mask)
    heavy_atom_rmsd = rmsd(candidate, reference)
    imask = carve_interface_mask(topology, reference) if interface_mask is None else np.asarray(interface_mask, dtype=bool)
    irmsd = rmsd(candidate, reference, imask)
    score = carve_score(fnat, ormsd, irmsd, dp)
    valid = 1.0 if pose_valid is not False else 0.0
    return PoseQuality(
        carve_score=score,
        carve_level=carve_level(fnat, ormsd, irmsd, dp),
        carve_score_class=carve_score_class(score),
        fnat=fnat,
        ormsd=ormsd,
        irmsd=irmsd,
        heavy_atom_rmsd=heavy_atom_rmsd,
        dp=dp,
        valid=valid,
    )


def _nonbonded_pairs(glycan: GlycanTopology, min_separation: int = 4) -> tuple[np.ndarray, np.ndarray]:
    graph = nx.Graph()
    graph.add_nodes_from(range(glycan.atom_count))
    graph.add_edges_from((int(i), int(j)) for i, j, _ in glycan.bonds.tolist())
    distances = dict(nx.all_pairs_shortest_path_length(graph, cutoff=min_separation - 1))
    pairs_i, pairs_j = [], []
    for i in range(glycan.atom_count):
        close = distances.get(i, {})
        for j in range(i + 1, glycan.atom_count):
            if j not in close:
                pairs_i.append(i)
                pairs_j.append(j)
    return np.asarray(pairs_i, dtype=np.int64), np.asarray(pairs_j, dtype=np.int64)


def check_pose_validity(
    topology: EventTopology,
    candidate_coords: np.ndarray,
    *,
    native_semantic_contacts: set[tuple[int, int, str]] | None = None,
    min_semantic_contacts: int = 3,
    min_contact_retention: float = 0.20,
    min_distance: float = 2.0,
    min_vdw_ratio: float = 0.75,
    max_bond_error: float = 0.02,
) -> dict[str, float | int | bool | str]:
    """Physical and contact gates independent of CARVE labels."""
    glycan = topology.glycan
    coords = np.asarray(candidate_coords, dtype=np.float32)
    if coords.shape != glycan.coords.shape or not np.isfinite(coords).all():
        return {"valid": False, "reason": "nonfinite_or_shape"}
    pro = topology.protein_coords
    rec = topology.receptor_coords
    if len(pro):
        tree = getattr(topology, "_protein_tree", None)
        if tree is None:
            tree = cKDTree(pro)
            topology._protein_tree = tree  # type: ignore[attr-defined]
        s = tree.sparse_distance_matrix(cKDTree(coords), 5.0, output_type="coo_matrix")
        if s.nnz:
            min_dist = float(s.data.min())
            min_ratio = float((s.data / (np.array([_vdw(a.element) for a in topology.protein_atoms])[s.row] + np.array([_vdw(e) for e in glycan.elements])[s.col])).min())
        else:
            min_dist, min_ratio = 5.0, 1.0
    else:
        min_dist, min_ratio = 5.0, 1.0
    rec_min_dist, rec_min_ratio = 5.0, 1.0
    if len(rec):
        rt = getattr(topology, "_receptor_tree", None)
        if rt is None:
            rt = cKDTree(rec)
            topology._receptor_tree = rt  # type: ignore[attr-defined]
        rs = rt.sparse_distance_matrix(cKDTree(coords), 5.0, output_type="coo_matrix")
        if rs.nnz:
            lig_radii = np.array([_vdw(e) for e in glycan.elements], dtype=np.float32)
            rec_min_dist = float(rs.data.min())
            rec_min_ratio = float((rs.data / (topology.receptor_radii[rs.row] + lig_radii[rs.col])).min())
    d0 = np.linalg.norm(glycan.coords[:, None, :] - glycan.coords[None, :, :], axis=-1)
    dc = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    bond_error = float(np.max(np.abs(dc - d0)[glycan.bonds[:, 0], glycan.bonds[:, 1]])) if len(glycan.bonds) else 0.0
    ni, nj = getattr(glycan, "_nonbonded_pairs", (None, None))
    if ni is None:
        ni, nj = _nonbonded_pairs(glycan)
        glycan._nonbonded_pairs = (ni, nj)  # type: ignore[attr-defined]
    internal_ratio = 1.0
    if len(ni):
        radii = np.array([_vdw(e) for e in glycan.elements], dtype=np.float32)
        internal_ratio = float((dc[ni, nj] / (radii[ni] + radii[nj])).min())
    lig_roles = np.array(
        [_ligand_role(glycan.names[i], glycan.elements[i]) for i in range(glycan.atom_count)],
        dtype=np.int64,
    )
    tree = getattr(topology, "_protein_tree", None)
    pi, li, polar, chpi = semantic_contacts(pro, topology.protein_roles, coords, lig_roles, protein_tree=tree)
    contact_keys: set[tuple[int, int, str]] = set()
    for p, l, is_p, is_c in zip(pi.tolist(), li.tolist(), polar.tolist(), chpi.tolist()):
        if is_p:
            contact_keys.add((int(p), int(l), "p"))
        if is_c:
            contact_keys.add((int(p), int(l), "c"))
    if native_semantic_contacts is None:
        npi, nli, npolar, nchpi = semantic_contacts(pro, topology.protein_roles, glycan.coords, lig_roles, protein_tree=tree)
        native_semantic_contacts = set()
        for p, l, is_p, is_c in zip(npi.tolist(), nli.tolist(), npolar.tolist(), nchpi.tolist()):
            if is_p:
                native_semantic_contacts.add((int(p), int(l), "p"))
            if is_c:
                native_semantic_contacts.add((int(p), int(l), "c"))
    retention = len(contact_keys & native_semantic_contacts) / max(1, len(native_semantic_contacts))
    protein_atoms = len(set(pi.tolist()))
    reasons: list[str] = []
    if bond_error > max_bond_error:
        reasons.append("bond_length")
    if rec_min_dist <= min_distance or rec_min_ratio < min_vdw_ratio:
        reasons.append("receptor_clash")
    if len(ni) and internal_ratio < min_vdw_ratio:
        reasons.append("internal_clash")
    if len(pi) < min_semantic_contacts or protein_atoms < 2:
        reasons.append("insufficient_semantic_contacts")
    if retention < min_contact_retention:
        reasons.append("contact_retention")
    return {
        "valid": len(reasons) == 0,
        "reason": ";".join(reasons) if reasons else "ok",
        "min_receptor_distance": rec_min_dist,
        "min_receptor_vdw_ratio": rec_min_ratio,
        "min_protein_distance": min_dist,
        "min_protein_vdw_ratio": min_ratio,
        "min_internal_vdw_ratio": internal_ratio,
        "bond_error": bond_error,
        "semantic_contacts": len(contact_keys),
        "protein_atoms": protein_atoms,
        "contact_retention": float(retention),
    }
