"""Collision-validated decoys, candidate pools, and batch loading for ranking."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Batch

from .contact_geometry import ContactGeometry, FEATURES
from .geometry import _semantic_keys
from .local_decoys import relax_local_poses
from .metrics import (
    carve_interface_mask,
    check_pose_validity,
    contact_matrix,
    evaluate_carve,
    protein_residue_keys,
)
from .pocket import POCKET_SCHEMA, bind_pockets, synthetic_pocket
from .graph_schema import GRAPH_CACHE_VERSION
from .topology import EventTopology, _ligand_role, _vdw, build_candidate_graph, minimal_interface_graph


def _full_ratio(topology: EventTopology, coords: np.ndarray) -> float | None:
    if topology.full_receptor_coords is None:
        return None
    tree = getattr(topology, "_ranking_full_tree", None)
    if tree is None:
        tree = cKDTree(topology.full_receptor_coords)
        topology._ranking_full_tree = tree  # type: ignore[attr-defined]
    d, idx = tree.query(coords)
    radii = np.asarray([_vdw(e) for e in topology.glycan.elements], dtype=np.float64)
    return float((d / (topology.full_receptor_radii[idx] + radii)).min())


def _reference_context(topology: EventTopology) -> dict[str, Any]:
    gly = topology.glycan
    lig_roles = np.asarray([_ligand_role(n, e) for n, e in zip(gly.names, gly.elements)], dtype=np.int64)
    keys, res_idx = protein_residue_keys(topology)
    native_contacts = contact_matrix(
        topology.protein_coords,
        res_idx,
        gly.coords,
        gly.residue_index,
        len(keys),
        gly.residue_count,
    )
    return {
        "lig_roles": lig_roles,
        "res_idx": res_idx,
        "res_count": len(keys),
        "native_contacts": native_contacts,
        "native_semantic": _semantic_keys(topology, gly.coords, lig_roles),
        "interface_mask": carve_interface_mask(topology, gly.coords),
    }


def _repair_coords(topology: EventTopology, coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gly = topology.glycan
    if topology.full_receptor_coords is not None:
        tree = getattr(topology, "_ranking_full_tree", None)
        if tree is None:
            tree = cKDTree(topology.full_receptor_coords)
            topology._ranking_full_tree = tree  # type: ignore[attr-defined]
        rec = topology.full_receptor_coords
        radii = topology.full_receptor_radii
    else:
        tree = getattr(topology, "_ranking_rec_tree", None)
        if tree is None:
            tree = cKDTree(topology.receptor_coords)
            topology._ranking_rec_tree = tree  # type: ignore[attr-defined]
        rec = topology.receptor_coords
        radii = topology.receptor_radii
    lig_radii = np.asarray([_vdw(e) for e in gly.elements], dtype=np.float32)
    return relax_local_poses(coords[None].astype(np.float32), tree, rec, radii, lig_radii, rng)[0]


def _candidate_card(
    topology: EventTopology,
    coords: np.ndarray,
    context: dict[str, Any],
    *,
    hard_floor: float,
) -> dict[str, Any] | None:
    validity = check_pose_validity(
        topology,
        coords,
        native_semantic_contacts=context["native_semantic"],
        min_semantic_contacts=3,
        min_contact_retention=0.0,
        min_distance=2.0,
        min_vdw_ratio=hard_floor,
        max_bond_error=0.02,
    )
    full_ratio = _full_ratio(topology, coords)
    effective_ratio = min(float(validity["min_receptor_vdw_ratio"]), float(full_ratio)) if full_ratio is not None else float(validity["min_receptor_vdw_ratio"])
    if not bool(validity["valid"]) or effective_ratio < hard_floor:
        return None
    quality = evaluate_carve(
        topology,
        coords,
        native_contacts=context["native_contacts"],
        interface_mask=context["interface_mask"],
        pose_valid=True,
        protein_residue_count=context["res_count"],
        protein_residue_index=context["res_idx"],
    ).to_dict()
    contacts = _semantic_keys(topology, coords, context["lig_roles"])
    validity = dict(validity)
    validity["min_full_vdw_ratio"] = full_ratio
    validity["effective_vdw_ratio"] = effective_ratio
    return {
        "coords": np.asarray(coords, dtype=np.float32),
        "origin": "",
        "quality": quality,
        "validity": validity,
        "contact_ratio": len(contacts) / max(1, len(context["native_semantic"])),
    }


def filter_and_repair_pool(
    topology: EventTopology,
    base: dict[str, Any],
    *,
    seed: int = 42,
    relax_all: bool = False,
    hard_floor: float = 0.75,
    preferred_floor: float = 0.82,
    dedup_rmsd: float = 0.35,
) -> dict[str, Any]:
    """Re-screen every artificial pose; repair and reject overlaps uniformly."""
    eid = topology.event_id
    if (base["meta"].get("event_id") != eid or not base.get("rows")
            or base["rows"][0].get("origin") != "reference"):
        raise ValueError(f"Expected reference-first payload for {eid}")
    context = _reference_context(topology)
    rng = np.random.default_rng(seed)
    kept: list[dict[str, Any]] = []
    counts = Counter()
    for idx, (coords, old_row) in enumerate(zip(base["coords"], base["rows"])):
        is_reference = idx == 0 or old_row.get("origin") == "reference"
        if is_reference:
            card = _candidate_card(topology, coords, context, hard_floor=hard_floor)
            if card is None:
                raise ValueError(f"Reference fails geometry gate: {eid}")
            card["origin"] = "reference"
            card["repaired"] = False
            kept.append(card)
            counts["reference"] += 1
            continue

        initial = _candidate_card(topology, coords, context, hard_floor=hard_floor)
        initial_ratio = None if initial is None else float(initial["validity"]["effective_vdw_ratio"])
        needs_repair = relax_all or initial is None or initial_ratio is None or initial_ratio < preferred_floor
        card = initial
        repaired = False
        if needs_repair:
            counts["repair_attempted"] += 1
            trial = _repair_coords(topology, coords, rng)
            candidate = _candidate_card(topology, trial, context, hard_floor=hard_floor)
            if candidate is not None:
                card = candidate
                repaired = True
            elif card is None:
                counts["repair_failed"] += 1
                continue
        if card is None:
            counts["rejected_geometry"] += 1
            continue
        effective = float(card["validity"]["effective_vdw_ratio"])
        if effective < preferred_floor:
            counts["rejected_overlap_floor"] += 1
            continue
        card["origin"] = str(old_row.get("origin", "rigid"))
        card["repaired"] = repaired
        card["local_added"] = bool(old_row.get("local_added", False))
        card["parent_candidate_id"] = old_row.get("parent_candidate_id")
        if kept and min(
            float(np.sqrt(np.mean(np.sum((card["coords"] - other["coords"]) ** 2, axis=1))))
            for other in kept
        ) < dedup_rmsd:
            counts["rejected_duplicate"] += 1
            continue
        kept.append(card)
        counts["accepted"] += 1

    rows, extras, coords_list = [], [], []
    for idx, card in enumerate(kept):
        cid = f"{eid}__{idx:02d}"
        q = card["quality"]
        v = card["validity"]
        row = {
            "candidate_id": cid,
            "event_id": eid,
            "candidate_index": idx,
            "origin": card["origin"],
            "carve_score": q["carve_score"],
            "carve_level": q["carve_level"],
            "carve_score_class": q["carve_score_class"],
            "class_index": int({"incorrect": 0, "acceptable": 1, "medium": 2, "high": 3}[q["carve_score_class"]]),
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
            "min_full_vdw_ratio": v.get("min_full_vdw_ratio"),
            "effective_vdw_ratio": v["effective_vdw_ratio"],
            "bond_error": v["bond_error"],
            "geometry_repaired": bool(card.get("repaired", False)),
            "local_added": bool(card.get("local_added", False)),
            "parent_candidate_id": card.get("parent_candidate_id"),
        }
        rows.append(row)
        extras.append({"origin": card["origin"], "validity": v, "quality": q})
        coords_list.append(card["coords"])
    if len(rows) < 2:
        raise ValueError(f"Too few valid candidates after geometry screening: {eid} ({len(rows)})")
    meta = {
        "event_id": eid,
        "n_candidates": len(rows),
        "reference_first": True,
        "candidate_order": "ranking_filtered_geometry_order",
        "seed": seed,
        "ranking_filter": {
            "hard_floor": hard_floor,
            "preferred_floor": preferred_floor,
            "relax_all": bool(relax_all),
            "counts": dict(counts),
        },
    }
    return {"coords": np.stack(coords_list).astype(np.float32), "rows": rows, "meta": meta, "extras": extras}


def cache_graph_and_pocket(
    topology: EventTopology,
    payload: dict[str, Any],
    event_row: dict[str, Any],
    graph_dir: str | Path,
    pocket_dir: str | Path,
) -> None:
    graph_dir, pocket_dir = Path(graph_dir), Path(pocket_dir)
    graph_dir.mkdir(parents=True, exist_ok=True)
    pocket_dir.mkdir(parents=True, exist_ok=True)
    eid = topology.event_id
    graphs = []
    geometry = ContactGeometry(topology)
    for coords, row in zip(payload["coords"], payload["rows"]):
        targets = {
            "carve_score": float(row["carve_score"]),
            "carve_level": str(row["carve_level"]),
            "carve_score_class": str(row["carve_score_class"]),
            "class_index": int(row["class_index"]),
            "fnat": float(row["fnat"]),
            "log1p_ormsd": float(math.log1p(float(row["ormsd"]))),
            "log1p_irmsd": float(math.log1p(float(row["irmsd"]))),
            "origin": str(row["origin"]),
            "contact_ratio": float(row["contact_ratio"]),
        }
        graph = build_candidate_graph(
            topology,
            coords,
            event_id=eid,
            candidate_id=str(row["candidate_id"]),
            targets=targets,
            neighborhood="expanded",
        )
        graph = geometry.attach(graph)
        graph.split = str(event_row["split"])
        graph.homology_cluster = str(event_row["homology_cluster"])
        graph.entry_id = str(event_row["entry_id"])
        graphs.append(graph)
    pack = {
        "event_id": eid,
        "schema_version": GRAPH_CACHE_VERSION,
        "graphs": graphs,
        "rows": payload["rows"],
        "meta": payload["meta"],
        "graph_neighborhood": "expanded",
        "contact_geometry_names": FEATURES,
    }
    graph_path = graph_dir / f"{eid}.pt"
    staging_path = graph_path.with_suffix(".pt.partial")
    torch.save(pack, staging_path)
    staging_path.replace(graph_path)
    pocket = synthetic_pocket(topology.protein_atoms, pack)
    torch.save({
        "pocket": pocket,
        "event_id": eid,
        "candidate_ids": [g.candidate_id for g in graphs],
        "schema": POCKET_SCHEMA,
        "source_mtime": graph_path.stat().st_mtime_ns,
        "info": {"residues": pocket.num_nodes, "directed_edges": pocket.num_edges},
    }, pocket_dir / f"{eid}.pt")


def _rows_band(rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    bands = {"high": [], "medium": [], "acceptable": [], "low": []}
    for i, row in enumerate(rows):
        q = float(row["carve_score"])
        if q >= 0.8174:
            bands["high"].append(i)
        elif q >= 0.5:
            bands["medium"].append(i)
        elif q >= 0.2:
            bands["acceptable"].append(i)
        else:
            bands["low"].append(i)
    return bands


def blind_indices(rows):
    """Never admit the experimental pose through an anchor or fallback."""
    return [i for i, row in enumerate(rows)
            if row['origin'] != 'reference' and int(row.get('candidate_index', i)) != 0]


def sample_pool_indices(
    rows: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    pool_size: int = 16,
    difficulty: str | None = None,
    include_reference_prob: float = 0.25,
    feature_match: bool = True,
) -> list[int]:
    """Choose a ranking pool without using candidate order as a shortcut."""
    n = len(rows)
    if n < 2:
        return []
    eligible = blind_indices(rows)
    if not eligible:
        return []
    bands = {name: [i for i in indices if i in eligible]
             for name, indices in _rows_band(rows).items()}
    choices = ["high", "medium", "acceptable", "low"]
    probs = np.asarray([0.35, 0.25, 0.30, 0.10], dtype=float)
    if difficulty is None:
        difficulty = str(rng.choice(choices, p=probs / probs.sum()))
    # Match geometry to the event's best pose, including for all-low pools.
    # The anchor is only a sampling reference and is not included unless the
    # selected difficulty allows it.
    best_idx = max(eligible, key=lambda i: float(rows[i]['carve_score']))
    anchor_idx = best_idx if feature_match else int(
        (bands.get(difficulty) or bands["high"] or eligible)[0]
    )
    anchor = rows[anchor_idx]
    selected = [anchor_idx] if difficulty == "high" and anchor_idx in bands["high"] else []

    def score_match(i: int) -> float:
        r = rows[i]
        ac = float(anchor.get("semantic_contacts", 0.0))
        rc = float(r.get("semantic_contacts", 0.0))
        av = float(anchor.get("effective_vdw_ratio", anchor.get("min_receptor_vdw_ratio", 0.0)))
        rv = float(r.get("effective_vdw_ratio", r.get("min_receptor_vdw_ratio", 0.0)))
        return 2.0 * abs(math.log((rc + 1.0) / (ac + 1.0))) + 2.0 * abs(rv - av)

    allowed = {
        "high": ["medium", "acceptable", "low", "high"],
        "medium": ["medium", "acceptable", "low"],
        "acceptable": ["acceptable", "low"],
        "low": ["low"],
    }[difficulty]
    if difficulty == "high" and rng.random() < include_reference_prob:
        refs = [i for i, r in enumerate(rows) if r.get("origin") == "reference"]
        if refs:
            selected = [refs[0]]
    candidates = [
        i for i in range(n)
        if i not in selected and rows[i].get("origin") != "reference"
        and any(i in bands[b] for b in allowed)
    ]
    if feature_match and candidates:
        candidates.sort(key=lambda i: (score_match(i), str(rows[i].get("candidate_id", i))))
        ac = float(anchor.get("semantic_contacts", 0.0))
        av = float(anchor.get("effective_vdw_ratio", anchor.get("min_receptor_vdw_ratio", 0.0)))
        strict = [
            i for i in candidates
            if abs(float(rows[i].get("semantic_contacts", 0.0)) - ac) <= max(2.0, 0.15 * ac)
            and abs(float(rows[i].get("effective_vdw_ratio", rows[i].get("min_receptor_vdw_ratio", 0.0))) - av) <= 0.10
        ]
        chosen = strict[: max(0, pool_size - len(selected))]
        if len(selected) + len(chosen) < 2:
            # Preserve at least a pairwise ranking example when a strict window
            # has fewer than two candidates; use the closest unmatched poses.
            chosen.extend(i for i in candidates if i not in chosen)
            chosen = chosen[: max(1, pool_size - len(selected))]
    else:
        chosen = list(candidates)
        rng.shuffle(chosen)
        chosen = chosen[: max(0, pool_size - len(selected))]
    selected.extend(chosen)
    selected = selected[:pool_size]
    if len(selected) < 2:
        return []
    rng.shuffle(selected)
    return selected


def sample_rmsd_pool_indices(
    rows: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    pool_size: int = 16,
    feature_match: bool = True,
) -> list[int]:
    """Build a blind pool spanning RMSD hit bands for Top-1/Top-5 training."""
    eligible = blind_indices(rows)
    if len(eligible) < 2:
        return []
    anchor_idx = min(eligible, key=lambda i: float(rows[i].get("heavy_atom_rmsd", 1e9)))
    anchor = rows[anchor_idx]
    bands = {"lt1": [], "1to2": [], "2to4": [], "ge4": []}
    for i in eligible:
        r = float(rows[i].get("heavy_atom_rmsd", 1e9))
        band = "lt1" if r < 1.0 else "1to2" if r < 2.0 else "2to4" if r < 4.0 else "ge4"
        bands[band].append(i)

    def match(i: int) -> tuple[float, str]:
        row = rows[i]
        ac = float(anchor.get("semantic_contacts", 0.0))
        rc = float(row.get("semantic_contacts", 0.0))
        av = float(anchor.get("effective_vdw_ratio", anchor.get("min_receptor_vdw_ratio", 0.0)))
        rv = float(row.get("effective_vdw_ratio", row.get("min_receptor_vdw_ratio", 0.0)))
        return (
            abs(math.log((rc + 1.0) / (ac + 1.0))) + abs(rv - av),
            str(row.get("candidate_id", i)),
        )

    quotas = {"lt1": 3, "1to2": 3, "2to4": 4, "ge4": 4}
    selected: list[int] = []
    for band, quota in quotas.items():
        candidates = bands[band]
        if feature_match:
            candidates = sorted(candidates, key=match)
        else:
            candidates = list(candidates)
            rng.shuffle(candidates)
        for i in candidates[: max(0, pool_size - len(selected))]:
            if i not in selected:
                selected.append(i)
        if len(selected) >= pool_size:
            break
    if len(selected) < 2:
        return []
    selected = selected[:pool_size]
    rng.shuffle(selected)
    return selected


class RankingPackCache:
    """Read-only in-memory cache of per-event graph and pocket packs.

    The cache stores the same tensors returned by torch.load, so epoch order,
    sampling RNG, and model math stay unchanged. It removes repeated disk reads
    when the same event cache is traversed across epochs.
    """

    def __init__(
        self,
        graph_dir: str | Path,
        pocket_dir: str | Path,
        event_ids: list[str],
        *,
        expected_split: str | None = None,
        minimal_interface: bool = False,
    ):
        self.graph_dir = Path(graph_dir)
        self.pocket_dir = Path(pocket_dir)
        self.graphs: dict[str, dict[str, Any]] = {}
        self.pockets: dict[str, dict[str, Any]] = {}
        self.blind_index_sets: dict[str, set[int]] = {}
        if minimal_interface:
            from tqdm import tqdm
            event_ids = tqdm(event_ids, desc=f'Minimal interface ({expected_split})')
        for raw in event_ids:
            eid = str(raw)
            graph_path = self.graph_dir / f"{eid}.pt"
            pocket_path = self.pocket_dir / f"{eid}.pt"
            pack = torch.load(graph_path, map_location="cpu")
            item = torch.load(pocket_path, map_location="cpu")
            rows = pack.get("rows", [])
            graphs = pack.get("graphs", [])
            if len(graphs) != len(rows):
                raise ValueError(f"Graph/row count mismatch: {eid}")
            if any(g.candidate_id != r["candidate_id"] or g.event_id != eid
                   for g, r in zip(graphs, rows)):
                raise ValueError(f"Graph/row candidate mismatch: {eid}")
            if (pack.get("event_id") != eid or item.get("event_id") != eid
                    or item.get("schema") != POCKET_SCHEMA
                    or item.get("candidate_ids") != [r["candidate_id"] for r in rows]
                    or item.get("source_mtime") != graph_path.stat().st_mtime_ns):
                raise ValueError(f"Pocket/graph cache mismatch: {eid}")
            if expected_split is not None and any(g.split != expected_split for g in graphs):
                raise ValueError(f"Unexpected split in cache for {eid}")
            if minimal_interface:
                pack['graphs'] = [minimal_interface_graph(g) for g in graphs]
                pack['graph_neighborhood'] = 'minimal'
            self.graphs[eid] = pack
            self.pockets[eid] = item
            self.blind_index_sets[eid] = set(blind_indices(rows))

    def __len__(self) -> int:
        return len(self.graphs)


def load_selected_batch(
    event_ids: list[str],
    selections: dict[str, list[int]],
    *,
    graph_dir: str | Path,
    pocket_dir: str | Path,
    device: torch.device | str = "cpu",
    blind: bool = False,
    expected_split: str | None = None,
    pack_cache: RankingPackCache | None = None,
    model_inputs_only: bool = False,
) -> tuple[Any, torch.Tensor, list[int], list[dict[str, Any]]]:
    graphs, pockets, sizes, rows = [], [], [], []
    for eid in event_ids:
        if pack_cache is None:
            pack = torch.load(Path(graph_dir) / f"{eid}.pt", map_location="cpu")
            item = torch.load(Path(pocket_dir) / f"{eid}.pt", map_location="cpu")
            blind_pool = set(blind_indices(pack['rows'])) if blind else None
        else:
            pack = pack_cache.graphs[eid]
            item = pack_cache.pockets[eid]
            blind_pool = pack_cache.blind_index_sets[eid] if blind else None
        indices = selections[eid]
        if blind and (not indices or len(set(indices)) != len(indices)
                      or not set(indices).issubset(blind_pool)):
            raise ValueError(f'Unsafe blind selection: {eid}')
        if not indices:
            continue
        selected_graphs = [pack["graphs"][i] for i in indices]
        if pack_cache is None and (item.get('event_id') != eid or pack['event_id'] != eid
                or item['schema'] != POCKET_SCHEMA
                or item['candidate_ids'] != [r['candidate_id'] for r in pack['rows']]
                or item['source_mtime'] != (Path(graph_dir) / f'{eid}.pt').stat().st_mtime_ns):
            raise ValueError(f"Pocket/graph mismatch: {eid}")
        if any(g.candidate_id != pack['rows'][i]['candidate_id'] or g.event_id != eid
               or (expected_split is not None and g.split != expected_split)
               or (blind and g.targets['origin'] == 'reference')
               for i, g in zip(indices, selected_graphs)):
            raise ValueError(f"Pocket/graph mismatch: {eid}")
        graphs.extend(selected_graphs)
        pockets.append(item["pocket"])
        sizes.append(len(selected_graphs))
        rows.extend(pack["rows"][i] for i in indices)
    if not graphs:
        raise ValueError("Empty selected ranking batch")
    # Training reads targets separately. Avoid collating nested metadata and
    # copying it to CUDA, but keep the default batch intact for other callers.
    exclude = ['targets', 'event_id', 'candidate_id', 'graph_neighborhood',
               'split', 'homology_cluster', 'entry_id'] if model_inputs_only else None
    batch = Batch.from_data_list(graphs, exclude_keys=exclude)
    bind_pockets(batch, pockets, sizes)
    batch = batch.to(device, non_blocking=model_inputs_only)
    targets = torch.tensor([float(g.targets["carve_score"]) for g in graphs], dtype=torch.float32, device=device)
    return batch, targets, sizes, rows
