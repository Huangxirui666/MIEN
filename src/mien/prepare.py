"""Build the MIEN event table from a structure library.

This module never reads legacy CLIMBS split files or legacy role assignments.
It performs five auditable steps on the new library: eligibility, pocket-level
deduplication, reference-geometry quality control, homology clustering, and
cluster-held-out splitting.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import string
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def _bool(series: pd.Series) -> pd.Series:
    return series.map(lambda x: str(x).strip().lower() in {"true", "1", "1.0", "yes"})


def _norm_iupac(text: str) -> str:
    return str(text).replace("α", "a").replace("β", "b").replace(" ", "").strip()


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _extract_entry_sequences(args: tuple[str, str]) -> tuple[str, dict[str, str], str]:
    entry_id, cif_dir = args
    path = Path(cif_dir) / f"{entry_id}.cif.gz"
    if not path.exists():
        return entry_id, {}, "missing_cif"
    try:
        try:
            import gemmi  # type: ignore
        except ImportError as exc:
            raise ImportError("gemmi is required for sequence recovery; install it from environment.yml") from exc
        block = gemmi.cif.read(str(path)).sole_block()
        seq = {
            str(e): "".join(gemmi.cif.as_string(s).split()).upper()
            for e, s in block.find("_entity_poly.", ["entity_id", "pdbx_seq_one_letter_code_can"])
        }
        chains = {
            str(i): seq[str(e)]
            for i, e in block.find("_struct_asym.", ["id", "entity_id"])
            if str(e) in seq
        }
        return entry_id, chains, "ok"
    except Exception as exc:
        return entry_id, {}, f"error:{type(exc).__name__}:{exc}"


def load_sequences(entry_ids: Iterable[str], cif_dir: Path, cache_dir: Path, workers: int = 12) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(set(entry_ids))
    result: dict[str, dict[str, str]] = {}
    statuses: dict[str, str] = {}
    missing: list[str] = []
    for entry in ids:
        p = cache_dir / f"{entry}.json"
        if p.exists():
            try:
                payload = json.loads(p.read_text())
                if payload.get("status", "ok") == "ok":
                    result[entry] = payload["chains"]
                    statuses[entry] = "ok"
                    continue
            except Exception:
                pass
        missing.append(entry)
    if missing:
        workers = max(1, min(workers, len(missing)))
        with ProcessPoolExecutor(workers) as pool:
            for entry, chains, status in pool.map(_extract_entry_sequences, [(e, str(cif_dir)) for e in missing], chunksize=8):
                result[entry] = chains
                statuses[entry] = status
                (cache_dir / f"{entry}.json").write_text(json.dumps({"status": status, "chains": chains}, ensure_ascii=False))
    return result, statuses


THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def _extract_pdb_chain_sequences(path: str | Path) -> dict[str, str]:
    """Recover full protein-chain sequences from a processed receptor PDB."""
    sequences: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[tuple[int, str]]] = defaultdict(set)
    for line in Path(path).read_text(errors="ignore").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        resname = line[17:20].strip().upper()
        if resname not in THREE_TO_ONE:
            continue
        chain = line[21:22].strip() or "_"
        key = (int(line[22:26]), line[26:27].strip())
        if key in seen[chain]:
            continue
        seen[chain].add(key)
        sequences[chain].append(THREE_TO_ONE[resname])
    return {chain: "".join(values) for chain, values in sequences.items()}


# Only structural QC fields and the newly derived homology/split fields are
# exported. Legacy CLIMBS split, role, cluster, and selection columns are
# intentionally discarded so downstream code cannot accidentally use them.
BASE_OUTPUT_COLUMNS = [
    "event_id", "entry_id", "assembly_id", "assembly_source", "quality_tier",
    "resolution_num", "complex_path", "receptor_path", "glycan_path", "metadata_path",
    "glycan_iupac", "glycan_residue_count", "glycan_atom_count", "protein_residue_count",
    "protein_atom_count", "contact_residue_count", "contact_atom_pairs",
    "member_protein_chains", "contact_chains", "glycan_chains", "multi_chain",
    "core_graph", "screen", "label_mismatch", "mapping_review", "encoded",
    "linear_tree_links", "flags", "min_glycan_distance", "min_dist", "min_vdw_ratio",
    "pairs_lt075", "lig_nodes", "prot_nodes", "cross", "torsion_edges",
    "source", "full_receptor_path", "glycan_key",
]
OUTPUT_COLUMNS = [*BASE_OUTPUT_COLUMNS, "homology_cluster", "split"]


def _residue_sequence_and_pocket_center(lines: list[str], chain: str) -> tuple[list[tuple[tuple[str, int, str], str, np.ndarray | None]], str]:
    """Return residue sequence and Cbeta (or GLY CA) coordinates for pocket matching."""
    residues: list[tuple[tuple[str, int, str], str, np.ndarray | None]] = []
    resnames: list[str] = []
    seen: dict[tuple[str, int, str], int] = {}
    for line in lines:
        if not line.startswith("ATOM  "):
            continue
        if (line[21:22].strip() or "_") != chain:
            continue
        resname = line[17:20].strip().upper()
        key = (chain, int(line[22:26]), line[26:27].strip())
        if key not in seen:
            seen[key] = len(residues)
            residues.append((key, THREE_TO_ONE.get(resname, "X"), None))
            resnames.append(resname)
        atom_name = line[12:16].strip().upper()
        center_atom = "CA" if resnames[seen[key]] == "GLY" else "CB"
        if atom_name == center_atom:
            coords = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            residues[seen[key]] = (key, residues[seen[key]][1], np.array(coords, dtype=np.float32))
    return residues, "".join(r[1] for r in residues)


def _align_short_to_full(short: str, full: str) -> list[int | None]:
    if not short or not full:
        return [None] * len(short)
    if short == full:
        return list(range(len(short)))
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    try:
        aln = next(iter(aligner.align(short, full)))
    except StopIteration:
        return [None] * len(short)
    mapping: list[int | None] = [None] * len(short)
    for (s0, s1), (t0, _t1) in zip(aln.aligned[0], aln.aligned[1]):
        for offset in range(int(s1) - int(s0)):
            if int(s0) + offset < len(mapping):
                mapping[int(s0) + offset] = int(t0) + offset
    return mapping


def _kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    m0 = mobile.mean(axis=0)
    t0 = target.mean(axis=0)
    m = mobile - m0
    t = target - t0
    u, _s, vh = np.linalg.svd(m.T @ t)
    rot = u @ vh
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vh
    aligned = (m @ rot) + t0
    rms = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return rot, m0, rms


def _channel_sequences(row: dict[str, Any], sequences: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    meta = json.loads(Path(row["metadata_path"]).read_text())
    entry = str(row["entry_id"])
    event = str(row["event_id"])
    full_chains: dict[str, str] = {}
    for key in ("full_receptor_path", "receptor_path"):
        path = row.get(key)
        if path and Path(str(path)).exists():
            full_chains.update(_extract_pdb_chain_sequences(str(path)))
            if full_chains:
                break
    out: list[dict[str, str]] = []
    for ch in meta.get("chains", []):
        if int(ch.get("protein_atom_count", 0)) <= 0 or not str(ch.get("role", "")).startswith("contact"):
            continue
        source = str(ch["source_chain_id"])
        output = str(ch["output_chain_id"])
        full = full_chains.get(output, "")
        if not full:
            full = sequences.get(event, {}).get(output, "") or sequences.get(entry, {}).get(source, "")
        if not full:
            raise ValueError(f"Missing contact-chain sequence: entry={entry}, source_chain={source}")
        out.append({
            "output_chain": output,
            "source_chain": source,
            "sequence": full,
        })
    out.sort(key=lambda x: (x["sequence"], x["source_chain"], x["output_chain"]))
    return out


def pocket_descriptor(row: dict[str, Any], sequences: dict[str, dict[str, str]]) -> dict[str, Any] | None:
    channels = _channel_sequences(row, sequences)
    if not channels:
        return None
    complex_lines = Path(row["complex_path"]).read_text(errors="ignore").splitlines()
    glycan_lines = Path(row["glycan_path"]).read_text(errors="ignore").splitlines()
    gcoords = np.array([
        [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        for line in glycan_lines if line.startswith(("ATOM  ", "HETATM"))
    ], dtype=np.float32)
    if not len(gcoords):
        return None
    gtree = cKDTree(gcoords)
    pocket_centers: dict[tuple[int, int], np.ndarray] = {}
    contact_mask: list[tuple[int, tuple[str, int, str]]] = []
    for slot, ch in enumerate(channels):
        residues, short = _residue_sequence_and_pocket_center(complex_lines, ch["output_chain"])
        mapping = _align_short_to_full(short, ch["sequence"])
        # all heavy atoms of this output chain; query against glycan tree to mark pocket residues.
        atoms: list[tuple[tuple[str, int, str], tuple[float, float, float]]] = []
        for line in complex_lines:
            if not line.startswith("ATOM  ") or (line[21:22].strip() or "_") != ch["output_chain"]:
                continue
            if line[76:78].strip().upper() == "H":
                continue
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float32)
            atoms.append(((line[21:22].strip() or "_", int(line[22:26]), line[26:27].strip()), xyz))
        near_res: set[tuple[str, int, str]] = set()
        if atoms:
            tree = cKDTree(np.stack([a[1] for a in atoms]))
            hit = tree.query_ball_point(gcoords, r=8.0)
            for atom_indices in hit:
                for ai in atom_indices:
                    near_res.add(atoms[ai][0])
        for idx, residue in enumerate(residues):
            if residues[idx][2] is None:
                continue
            full_pos = mapping[idx]
            if full_pos is None:
                continue
            if residue[0] in near_res:
                pocket_centers[(slot, int(full_pos))] = residues[idx][2]
                contact_mask.append((slot, residue[0]))
    if len(pocket_centers) < 2:
        return None
    glycan_key = str(row.get("glycan_key", "")).strip()
    if not glycan_key.startswith("g2:"):
        from .glycan_identity import glycan_identity_key_from_path

        glycan_key = glycan_identity_key_from_path(row["glycan_path"])
    return {
        "channels": channels,
        "pocket_centers": pocket_centers,
        "centroid": np.mean(np.stack(list(pocket_centers.values())), axis=0),
        "glycan_centroid": gcoords.mean(axis=0),
        "bucket": (
            glycan_key,
            tuple(ch["sequence"] for ch in channels),
        ),
    }


def _same_pocket(a: dict[str, Any], b: dict[str, Any], *, center_rmsd: float = 1.25, site_dist: float = 2.0) -> tuple[bool, float, float]:
    common = sorted(set(a["pocket_centers"]) & set(b["pocket_centers"]))
    if not common:
        return False, float("inf"), float("inf")
    min_res = min(len(a["pocket_centers"]), len(b["pocket_centers"]))
    if len(common) < max(3, int(math.ceil(0.55 * min_res))):
        return False, float("inf"), float("inf")
    pa = np.stack([a["pocket_centers"][k] for k in common])
    pb = np.stack([b["pocket_centers"][k] for k in common])
    rot, ob, r = _kabsch(pa, pb)  # align a onto b
    aligned_centroid = (a["centroid"] - ob) @ rot + pb.mean(axis=0)
    d = float(np.linalg.norm(aligned_centroid - b["centroid"]))
    return (r <= center_rmsd and d <= site_dist), r, d


class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb


_WORKER_SEQUENCES: dict[str, dict[str, str]] = {}


def _init_pocket_worker(sequences: dict[str, dict[str, str]]) -> None:
    global _WORKER_SEQUENCES
    _WORKER_SEQUENCES = sequences


def _pocket_descriptor_worker(row: dict[str, Any]) -> dict[str, Any] | None:
    return pocket_descriptor(row, _WORKER_SEQUENCES)


def _glycan_key_one(row: dict[str, Any]) -> tuple[str, str]:
    from .glycan_identity import glycan_identity_key_from_path

    event_id = str(row["event_id"])
    try:
        return event_id, glycan_identity_key_from_path(row["glycan_path"])
    except Exception:
        return event_id, ""


def canonicalize_glycan_keys(frame: pd.DataFrame, workers: int = 12) -> pd.DataFrame:
    """Ensure the pocket deduplication bucket uses structure-based glycan keys."""
    frame = frame.copy()
    if "glycan_key" not in frame.columns:
        frame["glycan_key"] = ""
    keys = frame["glycan_key"].fillna("").astype(str)
    need = ~keys.str.startswith("g2:")
    if need.any():
        records = frame.loc[need].to_dict("records")
        workers = max(1, min(int(workers), len(records) or 1))
        with ProcessPoolExecutor(workers) as pool:
            values = list(pool.map(_glycan_key_one, records, chunksize=16))
        mapping = dict(values)
        frame.loc[need, "glycan_key"] = frame.loc[need, "event_id"].astype(str).map(mapping).fillna("")
    if frame["glycan_key"].eq("").any():
        bad = frame.loc[frame["glycan_key"].eq(""), "event_id"].astype(str).head(10).tolist()
        raise RuntimeError(f"Could not compute canonical glycan identity for events: {bad}")
    return frame


def pocket_deduplicate(frame: pd.DataFrame, sequences: dict[str, dict[str, str]], out_dir: Path, workers: int = 12) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, int]]:
    descs: list[dict[str, Any] | None] = []
    records = frame.to_dict("records")
    with ProcessPoolExecutor(max(1, workers), initializer=_init_pocket_worker, initargs=(sequences,)) as pool:
        descs = list(pool.map(_pocket_descriptor_worker, records, chunksize=8))
    buckets: dict[Any, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, (desc, _row) in enumerate(zip(descs, frame.to_dict("records"))):
        if desc is not None:
            buckets[desc["bucket"]].append((idx, desc))
    duplicate_of: dict[str, str] = {}
    audit: list[dict[str, Any]] = []
    for bucket, items in buckets.items():
        if len(items) < 2:
            continue
        # Pairwise compare only within the same sequence+glycan bucket.
        dsu = DSU(len(items))
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                same, rms, dist = _same_pocket(items[i][1], items[j][1])
                if same:
                    dsu.union(i, j)
        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(len(items)):
            groups[dsu.find(i)].append(i)
        for group in groups.values():
            if len(group) < 2:
                continue
            group_rows = [frame.iloc[items[i][0]] for i in group]
            chosen = sorted(group, key=lambda i: (float(frame.iloc[items[i][0]]["resolution_num"]), str(frame.iloc[items[i][0]]["event_id"])))[0]
            kept_id = str(frame.iloc[items[chosen][0]]["event_id"])
            for g in group:
                if g == chosen:
                    continue
                duplicate_of[str(frame.iloc[items[g][0]]["event_id"])] = kept_id
                audit.append({
                    "duplicate_event_id": frame.iloc[items[g][0]]["event_id"],
                    "kept_event_id": kept_id,
                    "entry_id": frame.iloc[items[g][0]]["entry_id"],
                    "glycan_iupac": frame.iloc[items[g][0]]["glycan_iupac"],
                    "glycan_key": frame.iloc[items[g][0]].get("glycan_key", ""),
                    "reason": "same_contact_sequence_glycan_and_pocket",
                })
    kept = frame[~frame["event_id"].isin(duplicate_of)].copy()
    _write_csv(out_dir / "pocket_duplicates.csv", audit, ["duplicate_event_id", "kept_event_id", "entry_id", "glycan_iupac", "glycan_key", "reason"])
    missing_ids = [
        str(frame.iloc[i]["event_id"])
        for i, desc in enumerate(descs)
        if desc is None
    ]
    return kept.reset_index(drop=True), audit, {
        "input": len(frame),
        "kept": len(kept),
        "duplicates": len(audit),
        "missing_descriptor": len(missing_ids),
        "missing_descriptor_event_ids": missing_ids[:20],
    }


def _glycan_rings_complete(glycan: Any) -> bool:
    return all(
        bool(((glycan.residue_index == r) & glycan.ring_mask).any())
        for r in range(glycan.residue_count)
    )


def _reference_geometry_one(row: dict[str, Any]) -> dict[str, Any]:
    """Apply the candidate physical-validity gate to an experimental reference."""
    from .metrics import check_pose_validity
    from .topology import load_event_topology

    event_id = str(row["event_id"])
    try:
        topology = load_event_topology(
            row["complex_path"],
            row["receptor_path"],
            row["glycan_path"],
            event_id,
        )
        validity = check_pose_validity(topology, topology.glycan.coords)
        ring_complete = _glycan_rings_complete(topology.glycan)
        reasons = []
        if not bool(validity["valid"]):
            reasons.append(str(validity["reason"]))
        if not ring_complete:
            reasons.append("incomplete_sugar_ring")
        return {
            "event_id": event_id,
            "valid": not reasons,
            "reason": ";".join(reasons) if reasons else "ok",
            "min_receptor_distance": float(validity["min_receptor_distance"]),
            "min_receptor_vdw_ratio": float(validity["min_receptor_vdw_ratio"]),
            "min_internal_vdw_ratio": float(validity["min_internal_vdw_ratio"]),
            "bond_error": float(validity["bond_error"]),
            "semantic_contacts": int(validity["semantic_contacts"]),
            "protein_atoms": int(validity["protein_atoms"]),
        }
    except Exception as exc:
        return {
            "event_id": event_id,
            "valid": False,
            "reason": f"exception:{type(exc).__name__}:{exc}",
            "min_receptor_distance": float("nan"),
            "min_receptor_vdw_ratio": float("nan"),
            "min_internal_vdw_ratio": float("nan"),
            "bond_error": float("nan"),
            "semantic_contacts": 0,
            "protein_atoms": 0,
        }


def reference_geometry_filter(
    frame: pd.DataFrame,
    *,
    workers: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Drop references that fail the same physical-validity gate as generated poses."""
    jobs = frame.to_dict("records")
    workers = max(1, min(int(workers), len(jobs) or 1))
    with ProcessPoolExecutor(workers) as pool:
        checks = list(pool.map(_reference_geometry_one, jobs, chunksize=8))
    check_frame = pd.DataFrame(checks).set_index("event_id")
    valid_ids = set(check_frame.index[check_frame["valid"].astype(bool)])
    kept = frame[frame["event_id"].astype(str).isin(valid_ids)].copy().reset_index(drop=True)
    excluded = frame[~frame["event_id"].astype(str).isin(valid_ids)].copy().reset_index(drop=True)
    excluded = excluded.merge(
        check_frame.reset_index(),
        on="event_id",
        how="left",
        validate="one_to_one",
    )
    excluded = excluded.loc[:, [
        *BASE_OUTPUT_COLUMNS,
        "valid",
        "reason",
        "min_receptor_distance",
        "min_receptor_vdw_ratio",
        "min_internal_vdw_ratio",
        "bond_error",
        "semantic_contacts",
        "protein_atoms",
    ]]
    reason_counts = check_frame.loc[~check_frame["valid"].astype(bool), "reason"].value_counts().to_dict()
    return kept, excluded, {
        "input": len(frame),
        "kept": len(kept),
        "excluded": len(excluded),
        "reasons": reason_counts,
    }


def _write_fasta(path: Path, seqs: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for key, seq in sorted(seqs.items()):
            f.write(f">{key}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i:i + 80] + "\n")


def _run_mmseqs(
    seqs: dict[str, str],
    work_dir: Path,
    mmseqs: str,
    threads: int = 16,
    min_identity: float = 0.5,
    min_short_coverage: float = 0.8,
) -> tuple[list[tuple[str, str, float, float, int, int]], dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    query = work_dir / "query.fasta"
    target = work_dir / "target.fasta"
    hits = work_dir / "hits.tsv"
    mmseqs_work = work_dir / "mmseqs_work"
    _write_fasta(query, seqs)
    shutil.copyfile(query, target)
    if mmseqs_work.exists():
        shutil.rmtree(mmseqs_work)
    cmd = [
        mmseqs, "easy-search", str(query), str(target), str(hits), str(mmseqs_work),
        # Search permissively and apply the exact identity/coverage rule below.
        # A strict E-value can miss short but highly similar carbohydrate-binding
        # protein chains, which would place homologs in different splits.
        "--min-seq-id", "0", "-c", "0", "--cov-mode", "0",
        "-s", "7.5", "-e", "1000", "--max-seqs", "10000",
        "--threads", str(threads), "--format-output",
        "query,target,fident,alnlen,qlen,tlen,qcov,tcov",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"MMseqs failed: {' '.join(cmd)}\n{proc.stderr[-2000:]}")
    # easy-search queries the same FASTA against itself, so every homolog pair
    # is reported twice. Keep one canonical undirected edge with the best score.
    best_edges: dict[tuple[str, str], tuple[str, str, float, float, int, int]] = {}
    for line in hits.read_text().splitlines() if hits.exists() else []:
        parts = line.split("\t")
        if len(parts) < 8:
            continue
        q, t = parts[0], parts[1]
        if q == t:
            continue
        fident = float(parts[2])
        alnlen, qlen, tlen = int(parts[3]), int(parts[4]), int(parts[5])
        qcov, tcov = float(parts[6]), float(parts[7])
        shorter_cov = qcov if qlen <= tlen else tcov
        if fident >= min_identity and shorter_cov >= min_short_coverage:
            a, b = sorted((q, t))
            candidate = (a, b, fident, shorter_cov, alnlen, min(qlen, tlen))
            current = best_edges.get((a, b))
            if current is None or (candidate[2], candidate[3], candidate[4]) > (current[2], current[3], current[4]):
                best_edges[(a, b)] = candidate
    edges = sorted(best_edges.values())
    return edges, {
        "command": cmd,
        "edge_count": len(edges),
        "n_sequences": len(seqs),
        "identity_threshold": min_identity,
        "shorter_coverage_threshold": min_short_coverage,
    }


def _greedy_split(events: pd.DataFrame, cluster_key: str, *, seed: int = 42, fracs: dict[str, float] = {"train": 0.8, "val": 0.1, "test": 0.1}) -> pd.DataFrame:
    work = events.copy()
    work["_stratum"] = work.apply(
        lambda r: f"{_size_stratum(int(r['glycan_residue_count']))}|multi={bool(r['multi_chain'])}",
        axis=1,
    )
    totals = work["_stratum"].value_counts().to_dict()
    clusters = []
    for cid, sub in work.groupby(cluster_key):
        counts = sub["_stratum"].value_counts().to_dict()
        clusters.append((str(cid), len(sub), counts))
    # Fill held-out folds with a capped, deterministic greedy allocation.
    # Training receives the remainder; this avoids both held-out folds filling
    # first and large homology clusters drifting into val/test.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clusters)).tolist()
    clusters = [clusters[i] for i in order]
    total_events = len(work)
    capacities = {"val": int(round(fracs["val"] * total_events)), "test": int(round(fracs["test"] * total_events))}
    current = {"val": Counter(), "test": Counter()}
    overall = {"val": 0, "test": 0}
    assigned: dict[str, str] = {}

    def stratum_deficit(split: str, counts: dict[str, int]) -> float:
        value = 0.0
        for stratum, total in totals.items():
            if total < 8:
                continue
            target = fracs[split] * total
            s = current[split].get(stratum, 0) + counts.get(stratum, 0)
            value += abs(s - target) / max(1.0, target)
        return value

    for cid, n, counts in clusters:
        choices = [s for s in ("val", "test") if overall[s] + n <= capacities[s]]
        if choices:
            # Balance val/test composition while respecting exact event caps.
            choice = min(choices, key=lambda s: (stratum_deficit(s, counts), abs(capacities[s] - (overall[s] + n)), s))
        else:
            choice = "train"
        assigned[cid] = choice
        if choice in current:
            overall[choice] += n
            current[choice].update(counts)
    work["split"] = work[cluster_key].astype(str).map(assigned)
    return work.drop(columns=["_stratum"])


def _size_stratum(dp: int) -> str:
    if dp <= 1:
        return "mono"
    if dp == 2:
        return "di"
    if dp <= 6:
        return "oligo"
    return "long"


def prepare_dataset(
    audit_dir: str | Path | None,
    data_dir: str | Path | None,
    out_dir: str | Path,
    *,
    input_csv: str | Path | None = None,
    cif_dir: str | Path | None = None,
    mmseqs: str = "mmseqs",
    workers: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sequences: dict[str, dict[str, str]] = {}
    statuses: dict[str, str] = {}

    if input_csv is not None:
        frame = pd.read_csv(input_csv, low_memory=False)
        if "reason" in frame.columns:
            frame = frame[frame["reason"].astype(str).eq("ok")].drop(columns=["reason"]).copy()
        for name, default in (
            ("core_graph", True), ("screen", True),
            ("label_mismatch", False), ("mapping_review", False),
        ):
            if name not in frame.columns:
                frame[name] = default
            frame[name] = _bool(frame[name])
        for name in ("resolution_num", "cross", "prot_nodes", "encoded", "linear_tree_links"):
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
        frame["flags"] = frame.get("flags", "").fillna("")
        if "source" not in frame.columns:
            frame["source"] = "RCSB"
        if "full_receptor_path" not in frame.columns:
            frame["full_receptor_path"] = ""
        if "glycan_key" not in frame.columns:
            frame["glycan_key"] = ""
        frame = frame.reset_index(drop=True)
        flow: list[dict[str, Any]] = [
            {"step": "combined_screened", "count": len(frame)},
            {"step": "sequence_recovered", "count": len(frame), "entries": int(frame["entry_id"].nunique())},
        ]
    else:
        if audit_dir is None or data_dir is None:
            raise ValueError("audit_dir and data_dir are required when input_csv is not provided")
        audit_dir = Path(audit_dir)
        data_dir = Path(data_dir)
        partition = pd.read_csv(audit_dir / "extension/partition_all.csv")
        links = pd.read_csv(audit_dir / "extension/link_coverage.csv")
        frame = partition.merge(links, on="event_id", how="inner", suffixes=("", "_link"))
        flow = [{"step": "new_library_events", "count": len(frame)}]

        bool_names = ["core_graph", "screen", "label_mismatch", "mapping_review"]
        for name in bool_names:
            frame[name] = _bool(frame[name])
        for name in ("resolution_num", "cross", "prot_nodes", "encoded", "linear_tree_links"):
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
        frame["flags"] = frame["flags"].fillna("")
        ok = (
            frame["core_graph"]
            & frame["screen"]
            & ~frame["label_mismatch"]
            & ~frame["mapping_review"]
            & (frame["resolution_num"] <= 3.5)
            & (frame["cross"] >= 3)
            & (frame["prot_nodes"] >= 2)
            & frame["flags"].eq("")
            & (frame["encoded"] == frame["linear_tree_links"])
        )
        frame = frame.loc[ok].copy().reset_index(drop=True)
        frame["source"] = "RCSB"
        frame["full_receptor_path"] = ""
        frame["glycan_key"] = ""
        flow.append({"step": "eligibility_and_complete_links", "count": len(frame)})

        if cif_dir is None:
            candidates = [
                data_dir / "rcsb_proglydb_reconstruction/structures",
                data_dir.parent / "rcsb_proglydb_reconstruction/structures",
                data_dir.parents[1] / "rcsb_proglydb_reconstruction/structures",
            ]
            cif_path = next((p for p in candidates if p.exists()), candidates[0])
        else:
            cif_path = Path(cif_dir)
        sequence_cache = out_dir / "sequence_cache"
        sequences, statuses = load_sequences(frame["entry_id"].astype(str).unique(), cif_path, sequence_cache, workers=workers)
        flow.append({
            "step": "sequence_recovered",
            "count": int(frame["entry_id"].astype(str).map(lambda e: bool(sequences.get(e))).sum()),
            "entries": int(sum(1 for e in frame["entry_id"].unique() if sequences.get(str(e)))),
        })

    frame = canonicalize_glycan_keys(frame, workers=workers)
    kept, duplicates, dedup_summary = pocket_deduplicate(frame, sequences, out_dir, workers=workers)
    if dedup_summary["missing_descriptor"]:
        raise RuntimeError(
            "Pocket descriptors were incomplete; refusing to build a leaky split. "
            f"Examples: {dedup_summary['missing_descriptor_event_ids']}"
        )
    flow.append({"step": "pocket_deduplicated", "count": len(kept)})
    kept.loc[:, BASE_OUTPUT_COLUMNS].to_csv(out_dir / "events_post_pocket_dedup.csv", index=False)

    kept, geometry_excluded, geometry_summary = reference_geometry_filter(kept, workers=workers)
    geometry_excluded.to_csv(out_dir / "excluded_reference_geometry.csv", index=False)
    kept.loc[:, BASE_OUTPUT_COLUMNS].to_csv(out_dir / "events_post_geometry_qc.csv", index=False)
    flow.append({"step": "reference_geometry_qc", "count": len(kept)})

    # Build unique sequence identifiers and all-event sequence sets.
    seq_ids: dict[str, str] = {}
    sequences_by_id: dict[str, str] = {}
    event_seq_ids: dict[str, list[str]] = {}
    event_channels: dict[str, list[dict[str, str]]] = {}
    for row in kept.to_dict("records"):
        chans = _channel_sequences(row, sequences)
        event_channels[str(row["event_id"])] = chans
        ids = []
        for ch in chans:
            seq = ch["sequence"]
            if seq not in seq_ids:
                sid = hashlib.sha256(seq.encode()).hexdigest()[:16]
                seq_ids[seq] = sid
                sequences_by_id[sid] = seq
            ids.append(seq_ids[seq])
        event_seq_ids[str(row["event_id"])] = sorted(set(ids))
    mm_dir = out_dir / "mmseqs"
    edges, mm_summary = _run_mmseqs(sequences_by_id, mm_dir, mmseqs, threads=max(1, workers))
    seq_keys = sorted(sequences_by_id)
    key_to_idx = {k: i for i, k in enumerate(seq_keys)}
    dsu = DSU(len(seq_keys))
    for q, t, *_ in edges:
        dsu.union(key_to_idx[q], key_to_idx[t])
    # PDB-level grouping prevents different contact proteins of one structure from crossing splits.
    for _entry, sub in kept.groupby("entry_id"):
        ids = []
        for eid in sub["event_id"].astype(str):
            ids.extend(event_seq_ids.get(eid, []))
        ids = sorted(set(ids))
        for sid in ids[1:]:
            dsu.union(key_to_idx[ids[0]], key_to_idx[sid])
    cluster_roots = {k: (seq_keys[dsu.find(key_to_idx[k])], dsu.find(key_to_idx[k])) for k in seq_keys}
    root_to_cluster = {root: f"HC{i:05d}" for i, root in enumerate(sorted({r for _, r in cluster_roots.values()}))}
    def cluster_for_event(eid: str) -> str | None:
        roots = [cluster_roots[s][1] for s in event_seq_ids.get(eid, [])]
        return root_to_cluster[min(roots)] if roots else None

    kept["homology_cluster"] = kept["event_id"].astype(str).map(cluster_for_event)
    # Cluster IDs are assigned deterministically below if an event had no resolved chain.
    missing = kept["homology_cluster"].isna()
    if missing.any():
        for eid in kept.loc[missing, "event_id"].astype(str):
            kept.loc[kept["event_id"].astype(str) == eid, "homology_cluster"] = f"HC_fallback_{hashlib.sha256(eid.encode()).hexdigest()[:10]}"

    split = _greedy_split(kept, "homology_cluster", seed=seed)
    split_path = out_dir / "prepared_events.csv"
    public_split = split.loc[:, OUTPUT_COLUMNS]
    public_split.to_csv(split_path, index=False)
    _write_csv(
        out_dir / "homology_edges.csv",
        [{"sequence_a": q, "sequence_b": t, "identity": f, "shorter_coverage": c, "alignment_length": al, "shorter_length": sl} for q, t, f, c, al, sl in edges],
        ["sequence_a", "sequence_b", "identity", "shorter_coverage", "alignment_length", "shorter_length"],
    )
    split_stats: dict[str, Any] = {}
    for name, sub in public_split.groupby("split"):
        split_stats[name] = {
            "events": len(sub),
            "pdbs": int(sub["entry_id"].nunique()),
            "clusters": int(sub["homology_cluster"].nunique()),
            "size_classes": sub["glycan_residue_count"].map(lambda n: _size_stratum(int(n))).value_counts().to_dict(),
            "multi_chain": int(sub["multi_chain"].sum()),
        }
    evidence = {
        "seed": seed,
        "policy": {
            "no_legacy_split": True,
            "source_library": str(input_csv) if input_csv is not None else str(data_dir),
            "eligibility": "core_graph & screen & no mapping/label review & resolution<=3.5 & cross>=3 & prot_nodes>=2 & complete/unambiguous phi-psi links",
            "pocket_dedup": "same contact chain sequences + structure-derived glycan graph key (chemistry, linkage positions, branching, and anomeric face) + aligned pocket Cbeta/GLY-CA RMSD<=1.25 A and site centroid<=2.0 A",
            "reference_geometry_qc": "experimental reference passes the same semantic-contact, receptor-vdw and internal-vdw physical validity gate used for generated candidates",
            "homology": "MMseqs2 easy-search (-s 7.5, -e 1000), then >=50% identity and >=80% coverage of the shorter aligned sequence; connected components; PDB-coupled",
            "split": "cluster-held-out greedy 80/10/10 stratified by glycan size and multi-chain status",
        },
        "flow": flow,
        "pocket_dedup": dedup_summary,
        "reference_geometry_qc": geometry_summary,
        "mmseqs": mm_summary,
        "splits": split_stats,
        "unresolved_entries": {k: v for k, v in statuses.items() if v != "ok"},
        "outputs": {
            "events": str(split_path),
            "duplicates": str(out_dir / "pocket_duplicates.csv"),
            "excluded_reference_geometry": str(out_dir / "excluded_reference_geometry.csv"),
            "homology_edges": str(out_dir / "homology_edges.csv"),
        },
        "legacy_split_columns_exported": [],
    }
    (out_dir / "prepare_summary.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    return evidence


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare a MIEN dataset without importing external splits")
    ap.add_argument("--audit-dir", default=None, help="Directory containing extension/partition_all.csv and link_coverage.csv")
    ap.add_argument("--data-dir", default=None, help="Structure library root; no external split files are read")
    ap.add_argument("--input-csv", default=None, help="Pre-screened combined event table, e.g. combined_inventory/screened.csv")
    ap.add_argument("--out-dir", default="data/prepared")
    ap.add_argument("--cif-dir", default=None, help="Optional directory of *.cif.gz files for sequence recovery")
    ap.add_argument("--mmseqs", default=os.environ.get("MMSEQS", "mmseqs"), help="MMseqs2 executable or MMSEQS environment variable")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    summary = prepare_dataset(
        args.audit_dir,
        args.data_dir,
        args.out_dir,
        input_csv=args.input_csv,
        cif_dir=args.cif_dir,
        mmseqs=args.mmseqs,
        workers=args.workers,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
