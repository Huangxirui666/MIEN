"""Score and rank candidate glycan poses in a fixed protein pocket."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from .checkpoint import load_checkpoint
from .contact_geometry import ContactGeometry
from .model import MIENRanker
from .pocket import bind_pockets, build_pocket
from .runtime import resolve_device
from .topology import AA3, EventTopology, build_candidate_graph, load_event_topology


SCORE_TIE_ATOL = 1e-12


@dataclass(frozen=True)
class CandidateAtom:
    coord: np.ndarray
    name: str
    resname: str
    chain: str
    resseq: int
    icode: str
    element: str

    @property
    def key(self) -> tuple[str, int, str, str]:
        return (self.chain, self.resseq, self.icode, self.resname)

    @property
    def atom_key(self) -> tuple[str, int, str, str, str]:
        return (*self.key, self.name)


@dataclass
class LoadedRanker:
    name: str
    path: Path
    model: MIENRanker
    metadata: dict[str, Any]


def tie_break_identifier(event_id: str, candidate_id: str) -> str:
    """Deterministic identifier used only to order near-equal scores."""
    return hashlib.sha256(f"{event_id}\0{candidate_id}".encode("utf-8")).hexdigest()


def rank_candidate_indices(
    scores: np.ndarray,
    event_id: str,
    candidate_ids: Sequence[str],
    *,
    tie_atol: float = SCORE_TIE_ATOL,
) -> list[int]:
    """Sort by descending score and break near ties by SHA-256 identifier."""
    by_score = sorted(range(len(scores)), key=lambda index: -float(scores[index]))
    ordered: list[int] = []
    start = 0
    while start < len(by_score):
        anchor = float(scores[by_score[start]])
        end = start + 1
        while end < len(by_score) and abs(float(scores[by_score[end]]) - anchor) <= tie_atol:
            end += 1
        group = by_score[start:end]
        group.sort(key=lambda index: tie_break_identifier(event_id, candidate_ids[index]))
        ordered.extend(group)
        start = end
    return ordered


def _infer_element(line: str, name: str) -> str:
    raw = line[76:78].strip().upper() if len(line) >= 78 else ""
    valid = {"C", "N", "O", "P", "S", "H", "D", "F", "CL", "BR", "I"}
    if raw in valid:
        return "H" if raw == "D" else raw
    letters = "".join(character for character in name if character.isalpha()).upper()
    if letters.startswith(("CL", "BR")):
        return letters[:2]
    for element in ("C", "N", "O", "P", "S", "H", "D", "F", "I"):
        if letters.startswith(element):
            return "H" if element == "D" else element
    atom_type = line[70:80].strip().upper() if len(line) >= 70 else ""
    token = atom_type.split()[-1] if atom_type.split() else ""
    if token.startswith("HD"):
        return "H"
    for prefix, element in (("OA", "O"), ("NA", "N"), ("SA", "S"), ("A", "C")):
        if token.startswith(prefix):
            return element
    return letters[:1] or "X"


def _parse_candidate_atoms(path: str | Path) -> list[CandidateAtom]:
    atoms: list[CandidateAtom] = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        name = line[12:16].strip().upper()
        element = _infer_element(line, name)
        if element in {"H", "D"}:
            continue
        coordinate = np.asarray(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])],
            dtype=np.float32,
        )
        atoms.append(
            CandidateAtom(
                coord=coordinate,
                name=name,
                resname=line[17:20].strip().upper(),
                chain=line[21:22].strip() or "_",
                resseq=int(line[22:26]),
                icode=line[26:27].strip(),
                element=element,
            )
        )
    if not atoms:
        raise ValueError(f"No heavy atoms found in candidate PDB: {path}")
    return atoms


def _select_candidate_glycan(
    atoms: list[CandidateAtom], topology: EventTopology
) -> list[CandidateAtom]:
    glycan = topology.glycan
    exact = [atom for atom in atoms if atom.key in topology.glycan_template_keys]
    if len(exact) == glycan.atom_count:
        return exact
    allowed_resnames = {name.upper() for name in glycan.resnames}
    matching = [atom for atom in atoms if atom.resname in allowed_resnames]
    if len(matching) == glycan.atom_count:
        return matching
    nonprotein = [atom for atom in atoms if atom.resname not in set(AA3)]
    if len(nonprotein) == glycan.atom_count:
        return nonprotein
    raise ValueError(
        f"Could not isolate {glycan.atom_count} glycan heavy atoms from candidate: "
        f"found exact={len(exact)}, resname_match={len(matching)}, "
        f"nonprotein={len(nonprotein)}"
    )


def _group_residues(
    items: list[Any], key_function
) -> list[tuple[tuple[str, int, str, str], list[int]]]:
    grouped: dict[tuple[str, int, str, str], list[int]] = {}
    for index, item in enumerate(items):
        grouped.setdefault(key_function(item), []).append(index)
    return list(grouped.items())


def _bond_error(glycan, coordinates: np.ndarray) -> float:
    if not len(glycan.bonds):
        return 0.0
    reference_distance = np.linalg.norm(
        glycan.coords[glycan.bonds[:, 0]] - glycan.coords[glycan.bonds[:, 1]],
        axis=1,
    )
    candidate_distance = np.linalg.norm(
        coordinates[glycan.bonds[:, 0]] - coordinates[glycan.bonds[:, 1]],
        axis=1,
    )
    return float(np.max(np.abs(candidate_distance - reference_distance)))


def load_candidate_glycan_coords(
    candidate_path: str | Path,
    topology: EventTopology,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map candidate heavy-atom coordinates onto the reference glycan topology."""
    atoms = _select_candidate_glycan(_parse_candidate_atoms(candidate_path), topology)
    glycan = topology.glycan
    if len(atoms) != glycan.atom_count:
        raise ValueError(
            f"Candidate has {len(atoms)} heavy glycan atoms; "
            f"reference topology requires {glycan.atom_count}"
        )

    atom_lookup = {atom.atom_key: atom.coord for atom in atoms}
    if len(atom_lookup) == len(atoms):
        ordered: list[np.ndarray] = []
        for index in range(glycan.atom_count):
            key = (*glycan.residue_keys[index], glycan.names[index])
            if key not in atom_lookup:
                ordered = []
                break
            ordered.append(atom_lookup[key])
        if ordered:
            coordinates = np.stack(ordered).astype(np.float32)
            return coordinates, {
                "mapping_method": "reference_residue_and_atom_keys",
                "bond_error": _bond_error(glycan, coordinates),
            }

    reference_groups = _group_residues(
        range(glycan.atom_count), lambda index: glycan.residue_keys[int(index)]
    )
    candidate_groups = _group_residues(atoms, lambda atom: atom.key)
    mapping: dict[int, int] | None = None
    method = ""

    reference_names = [
        glycan.resnames[reference_indices[0]]
        for _key, reference_indices in reference_groups
    ]
    candidate_names = [
        atoms[candidate_indices[0]].resname
        for _key, candidate_indices in candidate_groups
    ]
    if len(reference_groups) == len(candidate_groups) and reference_names == candidate_names:
        mapping = {index: index for index in range(len(reference_groups))}
        method = "ordered_residue_and_atom_names"

    if mapping is None and len(reference_groups) == len(candidate_groups):
        reference_signatures = [
            (
                glycan.resnames[reference_indices[0]],
                tuple(sorted(glycan.names[index] for index in reference_indices)),
            )
            for _key, reference_indices in reference_groups
        ]
        candidate_signatures = [
            (
                atoms[candidate_indices[0]].resname,
                tuple(sorted(atoms[index].name for index in candidate_indices)),
            )
            for _key, candidate_indices in candidate_groups
        ]
        queues: dict[tuple[str, tuple[str, ...]], deque[int]] = defaultdict(deque)
        for candidate_index, signature in enumerate(candidate_signatures):
            queues[signature].append(candidate_index)
        candidate_mapping: dict[int, int] = {}
        for reference_index, signature in enumerate(reference_signatures):
            if queues[signature]:
                candidate_mapping[reference_index] = queues[signature].popleft()
        if len(candidate_mapping) == len(reference_groups):
            mapping = candidate_mapping
            method = "residue_signature_and_atom_names"

    if mapping is None and len(reference_groups) == len(candidate_groups):
        mapping = {index: index for index in range(len(reference_groups))}
        method = "ordered_residue_atom_order"

    if mapping is not None:
        coordinates_out = np.full((glycan.atom_count, 3), np.nan, dtype=np.float32)
        for reference_index, (_reference_key, reference_indices) in enumerate(reference_groups):
            candidate_indices = candidate_groups[mapping[reference_index]][1]
            candidate_atoms = [atoms[index] for index in candidate_indices]
            name_lookup = {atom.name: atom for atom in candidate_atoms}
            can_match_names = (
                len(name_lookup) == len(candidate_atoms)
                and all(glycan.names[index] in name_lookup for index in reference_indices)
            )
            for position, reference_atom_index in enumerate(reference_indices):
                if can_match_names:
                    coordinates_out[reference_atom_index] = name_lookup[
                        glycan.names[reference_atom_index]
                    ].coord
                elif len(candidate_atoms) == len(reference_indices):
                    coordinates_out[reference_atom_index] = candidate_atoms[position].coord
        if np.isfinite(coordinates_out).all():
            return coordinates_out, {
                "mapping_method": method,
                "bond_error": _bond_error(glycan, coordinates_out),
            }

    coordinates = np.stack([atom.coord for atom in atoms]).astype(np.float32)
    return coordinates, {
        "mapping_method": "flat_atom_order_fallback",
        "bond_error": _bond_error(glycan, coordinates),
    }


def collect_candidate_files(items: Iterable[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for item in items:
        value = str(item)
        path = Path(item)
        if path.is_dir():
            found = sorted(
                candidate
                for pattern in ("*.pdb", "*.ent", "*.pdbqt")
                for candidate in path.glob(pattern)
            )
            paths.extend(found)
        elif path.exists():
            paths.append(path)
        else:
            matches = sorted(Path(match) for match in glob.glob(value))
            if not matches:
                raise FileNotFoundError(f"Candidate path or glob matched nothing: {value}")
            paths.extend(matches)

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    if not unique:
        raise ValueError("No candidate PDB/PDBQT files were supplied")
    return unique


def load_rankers(
    checkpoint_paths: Sequence[str | Path],
    *,
    device: torch.device,
) -> list[LoadedRanker]:
    if not checkpoint_paths:
        raise ValueError("At least one checkpoint is required")
    loaded: list[LoadedRanker] = []
    used_names: set[str] = set()
    for path_value in checkpoint_paths:
        path = Path(path_value).resolve()
        model, metadata = load_checkpoint(None, path, map_location=device)
        model = model.to(device)
        model.eval()
        seed = metadata.get("seed")
        base_name = f"seed{seed}" if seed is not None else path.stem
        name = base_name
        suffix = 2
        while name in used_names:
            name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(name)
        loaded.append(LoadedRanker(name=name, path=path, model=model, metadata=metadata))
    return loaded


@torch.no_grad()
def score_graphs(
    model: MIENRanker,
    graphs: list[Any],
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 64,
    pocket=None,
) -> list[float]:
    """Return one raw MIEN ranking score per graph."""
    model.eval()
    scores: list[float] = []
    step = max(1, int(batch_size))
    for start in range(0, len(graphs), step):
        batch = Batch.from_data_list(graphs[start:start + step])
        if model.pocket is not None:
            if pocket is None:
                raise ValueError(
                    "Build the shared pocket from the complete candidate pool first."
                )
            bind_pockets(batch, [pocket], [batch.num_graphs])
        batch = batch.to(device)
        output = model(batch)
        batch_scores = model.ranking_score(output).detach().cpu().numpy()
        scores.extend(float(value) for value in batch_scores)
        del batch, output
    return scores


def build_candidate_graphs(
    topology: EventTopology,
    files: Sequence[Path],
    *,
    event_id: str,
    models: Sequence[MIENRanker],
    graph_mode: str = "expanded",
) -> tuple[list[Any], list[dict[str, Any]], Any | None]:
    if graph_mode != "expanded":
        raise ValueError("The released MIEN checkpoints require expanded local graphs.")
    geometry = (
        ContactGeometry(topology)
        if any(model.use_contact_geometry for model in models)
        else None
    )
    graphs: list[Any] = []
    diagnostics: list[dict[str, Any]] = []
    for path in files:
        coordinates, diagnostic = load_candidate_glycan_coords(path, topology)
        graph = build_candidate_graph(
            topology,
            coordinates,
            event_id=event_id,
            candidate_id=path.stem,
            neighborhood=graph_mode,
        )
        graphs.append(geometry.attach(graph) if geometry is not None else graph)
        diagnostics.append({**diagnostic, "graph_neighborhood": graph_mode})
    pocket = None
    if any(model.pocket is not None for model in models):
        pocket = build_pocket(
            topology.protein_atoms,
            [graph.pos[graph.ligand_mask].numpy() for graph in graphs],
        )
    return graphs, diagnostics, pocket


def run_inference(
    *,
    checkpoints: Sequence[str | Path],
    reference_complex: str | Path,
    receptor: str | Path,
    reference_glycan: str | Path,
    candidates: Iterable[str | Path],
    out_csv: str | Path,
    event_id: str = "inference",
    device: str = "auto",
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    resolved_device = resolve_device(device)
    rankers = load_rankers(checkpoints, device=resolved_device)
    topology = load_event_topology(
        reference_complex, receptor, reference_glycan, event_id
    )
    files = collect_candidate_files(candidates)
    graphs, diagnostics, pocket = build_candidate_graphs(
        topology,
        files,
        event_id=event_id,
        models=[ranker.model for ranker in rankers],
        graph_mode="expanded",
    )

    per_model_scores: dict[str, list[float]] = {}
    for ranker in rankers:
        per_model_scores[ranker.name] = score_graphs(
            ranker.model,
            graphs,
            device=resolved_device,
            batch_size=batch_size,
            pocket=pocket,
        )

    ensemble_scores = np.mean(
        np.asarray(list(per_model_scores.values()), dtype=np.float64),
        axis=0,
    )
    candidate_ids = [path.stem for path in files]
    order = rank_candidate_indices(ensemble_scores, event_id, candidate_ids)

    rows: list[dict[str, Any]] = []
    for rank, index in enumerate(order, start=1):
        row: dict[str, Any] = {
            "rank": rank,
            "event_id": event_id,
            "candidate_id": candidate_ids[index],
            "candidate_path": str(files[index].resolve()),
            **diagnostics[index],
            "mien_score": float(ensemble_scores[index]),
        }
        for name, scores in per_model_scores.items():
            row[f"score_{name}"] = float(scores[index])
        rows.append(row)

    output_path = Path(out_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_fields = [
        "rank",
        "event_id",
        "candidate_id",
        "candidate_path",
        "mapping_method",
        "bond_error",
        "graph_neighborhood",
        "mien_score",
        *[f"score_{ranker.name}" for ranker in rankers],
    ]
    pd.DataFrame(rows, columns=ordered_fields).to_csv(output_path, index=False)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="Checkpoint path. Repeat to score with an ensemble.",
    )
    parser.add_argument("--reference-complex", required=True)
    parser.add_argument("--receptor", required=True)
    parser.add_argument("--reference-glycan", required=True)
    parser.add_argument(
        "--candidates",
        nargs="+",
        required=True,
        help="PDB/PDBQT files, directories, or glob patterns.",
    )
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--event-id", default="inference")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    rows = run_inference(
        checkpoints=args.checkpoint,
        reference_complex=args.reference_complex,
        receptor=args.receptor,
        reference_glycan=args.reference_glycan,
        candidates=args.candidates,
        out_csv=args.out_csv,
        event_id=args.event_id,
        device=args.device,
        batch_size=args.batch_size,
    )
    print(
        json.dumps(
            {
                "candidates": len(rows),
                "output": str(Path(args.out_csv).resolve()),
                "top_candidate": rows[0]["candidate_id"] if rows else None,
                "top_score": rows[0]["mien_score"] if rows else None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
