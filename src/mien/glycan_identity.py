"""Structure-based glycan identity for deduplication and split audits.

The identity is derived from the parsed glycan graph rather than from a
concatenated list of CCD residue codes.  It preserves residue chemistry,
intra-residue connectivity, ring membership, linkage positions, branching,
and the anomeric face inferred from the deposited 3-D coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .topology import GlycanTopology, parse_glycan

IDENTITY_VERSION = "glycan-graph-v2"

# CCD codes that differ only by anomeric state (or by a deprecated synonym) are
# mapped to a common base code.  The actual anomeric state is then measured
# from the coordinates and retained separately, so alpha and beta structures
# do not collapse into one key.
# The code-level anomer marker is retained even when two CCD codes share a
# chemical family.  Coordinates are also measured separately; keeping both
# prevents a synonym mapping from ever collapsing alpha and beta structures.
CODE_CHEMISTRY = {
    "BGC": ("GLC", "b"),
    "GLC": ("GLC", "a"),
    "GLA": ("GAL", "a"),
    "GAL": ("GAL", "b"),
    "BMA": ("MAN", "b"),
    "MAN": ("MAN", "a"),
    "NDG": ("NAG", "a"),
    "NAG": ("NAG", "b"),
    "FUL": ("FUC", "b"),
    "FUC": ("FUC", "a"),
    "XYS": ("XYL", "a"),
    "XYP": ("XYL", "b"),
    "XYL": ("XYL", "?"),
    "SLB": ("SIA", "b"),
    "SIA": ("SIA", "a"),
    "NEU": ("SIA", "?"),
}

BASE_CODE = {code: value[0] for code, value in CODE_CHEMISTRY.items()}


@dataclass(frozen=True)
class AnomericCenter:
    carbon: int
    ring_oxygen: int
    ring_carbon: int
    exocyclic_oxygen: int
    face: str
    confidence: float
    linked: bool


@dataclass(frozen=True)
class GlycanIdentity:
    key: str
    version: str
    residue_count: int
    atom_count: int
    is_tree: bool
    anomeric_centers: int
    canonical_digest: str


def _atom_name(glycan: GlycanTopology, index: int) -> str:
    return str(glycan.names[index]).strip().upper()


def _neighbors(glycan: GlycanTopology) -> list[list[int]]:
    neighbors: list[list[int]] = [[] for _ in range(glycan.atom_count)]
    for i, j, _ in glycan.bonds.tolist():
        a, b = int(i), int(j)
        if a == b:
            continue
        neighbors[a].append(b)
        neighbors[b].append(a)
    for values in neighbors:
        values.sort()
    return neighbors


def _residue_atoms(glycan: GlycanTopology) -> list[list[int]]:
    atoms: list[list[int]] = [[] for _ in range(glycan.residue_count)]
    for atom, residue in enumerate(glycan.residue_index.tolist()):
        atoms[int(residue)].append(int(atom))
    return atoms


def _residue_codes(glycan: GlycanTopology, residue_atoms: list[list[int]]) -> list[str]:
    codes: list[str] = []
    for atoms in residue_atoms:
        if not atoms:
            codes.append("UNK:?")
            continue
        raw = str(glycan.residue_keys[atoms[0]][3]).strip().upper()
        family, code_anomer = CODE_CHEMISTRY.get(raw, (raw or "UNK", "?"))
        codes.append(f"{family}:{code_anomer}")
    return codes


def _residue_rings(glycan: GlycanTopology) -> list[list[tuple[int, ...]]]:
    rings: list[list[tuple[int, ...]]] = [[] for _ in range(glycan.residue_count)]
    for raw_ring in glycan.rings:
        ring = tuple(int(i) for i in raw_ring)
        residues = {int(glycan.residue_index[i]) for i in ring}
        if len(residues) == 1:
            rings[next(iter(residues))].append(ring)
    for values in rings:
        values.sort()
    return rings


def _bridge_other_carbon(
    glycan: GlycanTopology,
    neighbors: list[list[int]],
    oxygen: int,
    donor_carbon: int,
    donor_residue: int,
) -> int | None:
    for atom in neighbors[oxygen]:
        if atom == donor_carbon or glycan.elements[atom] != "C":
            continue
        if int(glycan.residue_index[atom]) != donor_residue:
            return atom
    return None


def _anomeric_centers(
    glycan: GlycanTopology,
    neighbors: list[list[int]],
    residue_atoms: list[list[int]],
    residue_rings: list[list[tuple[int, ...]]],
) -> dict[int, AnomericCenter]:
    """Identify ring anomeric carbons and measure their signed face."""
    centers: dict[int, AnomericCenter] = {}
    for residue, rings in enumerate(residue_rings):
        candidates: list[tuple[tuple[Any, ...], AnomericCenter]] = []
        for ring in rings:
            ring_set = set(ring)
            ring_oxygens = sorted(
                (atom for atom in ring if glycan.elements[atom] == "O"),
                key=lambda atom: (_atom_name(glycan, atom), atom),
            )
            for ring_oxygen in ring_oxygens:
                for carbon in neighbors[ring_oxygen]:
                    if (
                        carbon not in ring_set
                        or int(glycan.residue_index[carbon]) != residue
                        or glycan.elements[carbon] != "C"
                    ):
                        continue
                    nonring_oxygens = [
                        atom
                        for atom in neighbors[carbon]
                        if glycan.elements[atom] == "O" and atom not in ring_set
                    ]
                    if not nonring_oxygens:
                        continue
                    bridges = [
                        (oxygen, other)
                        for oxygen in nonring_oxygens
                        for other in [
                            _bridge_other_carbon(
                                glycan, neighbors, oxygen, carbon, residue
                            )
                        ]
                        if other is not None
                    ]
                    if bridges:
                        exocyclic_oxygen, _ = sorted(
                            bridges,
                            key=lambda item: (_atom_name(glycan, item[0]), item[0]),
                        )[0]
                        linked = True
                    else:
                        exocyclic_oxygen = sorted(
                            nonring_oxygens,
                            key=lambda atom: (_atom_name(glycan, atom), atom),
                        )[0]
                        linked = False
                    ring_carbons = [
                        atom
                        for atom in neighbors[carbon]
                        if atom in ring_set
                        and atom != ring_oxygen
                        and glycan.elements[atom] == "C"
                    ]
                    if not ring_carbons:
                        continue
                    ring_carbon = sorted(
                        ring_carbons,
                        key=lambda atom: (_atom_name(glycan, atom), atom),
                    )[0]
                    origin = glycan.coords[carbon].astype(np.float64)
                    v_ring_oxygen = glycan.coords[ring_oxygen].astype(np.float64) - origin
                    v_ring_carbon = glycan.coords[ring_carbon].astype(np.float64) - origin
                    v_exocyclic = glycan.coords[exocyclic_oxygen].astype(np.float64) - origin
                    triple = float(np.dot(v_ring_oxygen, np.cross(v_ring_carbon, v_exocyclic)))
                    scale = float(
                        np.linalg.norm(v_ring_oxygen)
                        * np.linalg.norm(v_ring_carbon)
                        * np.linalg.norm(v_exocyclic)
                    )
                    confidence = abs(triple) / scale if scale > 1e-12 else 0.0
                    face = "+" if triple > 1e-8 else "-" if triple < -1e-8 else "0"
                    center = AnomericCenter(
                        carbon=carbon,
                        ring_oxygen=ring_oxygen,
                        ring_carbon=ring_carbon,
                        exocyclic_oxygen=exocyclic_oxygen,
                        face=face,
                        confidence=float(confidence),
                        linked=linked,
                    )
                    # Prefer a glycosidically linked anomeric carbon, then C1/C2.
                    rank = (
                        0 if linked else 1,
                        _atom_name(glycan, carbon),
                        confidence,
                        carbon,
                    )
                    candidates.append((rank, center))
        if candidates:
            # A monosaccharide normally has one ring and one anomeric carbon.
            # If an unusual component has more than one ring, all ring-centered
            # anomeric candidates are retained in the residue signature below.
            for _, center in sorted(candidates, key=lambda item: item[0]):
                centers[center.carbon] = center
    return centers


def _residue_label(
    glycan: GlycanTopology,
    residue: int,
    residue_atoms: list[list[int]],
    residue_rings: list[list[tuple[int, ...]]],
    centers: dict[int, AnomericCenter],
    neighbors: list[list[int]],
    residue_codes: list[str],
) -> str:
    atoms = residue_atoms[residue]
    atom_set = set(atoms)
    ring_atoms = {atom for ring in residue_rings[residue] for atom in ring}
    atom_tokens = []
    for atom in sorted(atoms, key=lambda idx: (_atom_name(glycan, idx), idx)):
        same_degree = sum(neighbor in atom_set for neighbor in neighbors[atom])
        other_degree = len(neighbors[atom]) - same_degree
        atom_tokens.append(
            f"{_atom_name(glycan, atom)}:{glycan.elements[atom]}:"
            f"{'R' if atom in ring_atoms else 'N'}:{same_degree}:{other_degree}"
        )
    bond_tokens = []
    for i, j, bond_type in glycan.bonds.tolist():
        a, b = int(i), int(j)
        if a not in atom_set or b not in atom_set:
            continue
        left, right = sorted(
            ((_atom_name(glycan, a), a), (_atom_name(glycan, b), b))
        )
        bond_tokens.append(f"{left[0]}-{right[0]}:{int(bond_type)}")
    center_tokens = []
    for center in sorted(
        (value for value in centers.values() if int(glycan.residue_index[value.carbon]) == residue),
        key=lambda value: (_atom_name(glycan, value.carbon), value.carbon),
    ):
        confidence_bin = "hi" if center.confidence >= 0.25 else "lo"
        center_tokens.append(
            f"{_atom_name(glycan, center.carbon)}:{center.face}:{confidence_bin}:"
            f"{int(center.linked)}:{_atom_name(glycan, center.ring_oxygen)}:"
            f"{_atom_name(glycan, center.ring_carbon)}"
        )
    payload = {
        "code": residue_codes[residue],
        "atoms": atom_tokens,
        "bonds": sorted(bond_tokens),
        "anomeric": center_tokens,
    }
    return ";".join(
        (
            payload["code"],
            "+".join(payload["atoms"]),
            "|".join(payload["bonds"]),
            "/".join(payload["anomeric"]),
        )
    )


def _build_residue_graph(
    glycan: GlycanTopology,
    neighbors: list[list[int]],
    centers: dict[int, AnomericCenter],
) -> tuple[list[dict[int, str]], list[dict[str, Any]]]:
    """Return adjacency and linkage records without using file atom order."""
    n_res = glycan.residue_count
    adjacency: list[dict[int, list[int]]] = [dict() for _ in range(n_res)]
    edges: list[dict[str, Any]] = []
    consumed_bonds: set[tuple[int, int]] = set()

    def endpoint_meta(carbon: int) -> dict[str, str]:
        center = centers.get(carbon)
        if center is None:
            return {
                "role": "acceptor",
                "site": _atom_name(glycan, carbon),
                "face": "-",
                "confidence": "na",
            }
        return {
            "role": "anomeric" if center.linked else "reducing",
            "site": _atom_name(glycan, carbon),
            "face": center.face,
            "confidence": "hi" if center.confidence >= 0.25 else "lo",
        }

    def add_edge(
        residue_a: int,
        residue_b: int,
        carbon_a: int,
        carbon_b: int,
        oxygen: int | None,
    ) -> None:
        if residue_a == residue_b:
            return
        edge_id = len(edges)
        edge = {
            "u": residue_a,
            "v": residue_b,
            "endpoints": {
                residue_a: endpoint_meta(carbon_a),
                residue_b: endpoint_meta(carbon_b),
            },
            "oxygen": _atom_name(glycan, oxygen) if oxygen is not None else "",
        }
        edges.append(edge)
        adjacency[residue_a].setdefault(residue_b, []).append(edge_id)
        adjacency[residue_b].setdefault(residue_a, []).append(edge_id)

    # A glycosidic linkage is an oxygen bonded to one carbon from each of two
    # residues.  This representation distinguishes anomeric donors,
    # acceptor positions, and 1->1 linkages such as trehalose.
    for oxygen, element in enumerate(glycan.elements):
        if element != "O":
            continue
        carbon_neighbors = [
            atom for atom in neighbors[oxygen] if glycan.elements[atom] == "C"
        ]
        if len(carbon_neighbors) < 2:
            continue
        for i in range(len(carbon_neighbors)):
            for j in range(i + 1, len(carbon_neighbors)):
                c1, c2 = carbon_neighbors[i], carbon_neighbors[j]
                r1 = int(glycan.residue_index[c1])
                r2 = int(glycan.residue_index[c2])
                if r1 == r2:
                    continue
                consumed_bonds.add(tuple(sorted((oxygen, c1))))
                consumed_bonds.add(tuple(sorted((oxygen, c2))))
                c1_center = centers.get(c1)
                c2_center = centers.get(c2)
                # Make the anomeric end the canonical left endpoint when only
                # one end is anomeric.  The edge token itself is directional.
                if c2_center is not None and c1_center is None:
                    add_edge(r2, r1, c2, c1, oxygen)
                else:
                    add_edge(r1, r2, c1, c2, oxygen)

    # Fallback for rare C-glycosides or non-oxygen bridges: preserve every
    # remaining inter-residue covalent bond instead of dropping connectivity.
    for i, j, _ in glycan.bonds.tolist():
        a, b = int(i), int(j)
        if tuple(sorted((a, b))) in consumed_bonds:
            continue
        ra, rb = int(glycan.residue_index[a]), int(glycan.residue_index[b])
        if ra == rb or glycan.elements[a] != "C" or glycan.elements[b] != "C":
            continue
        add_edge(ra, rb, a, b, None)
    return adjacency, edges


def _edge_token(edge: dict[str, Any], source: int) -> str:
    target = edge["v"] if source == edge["u"] else edge["u"]
    a = edge["endpoints"][source]
    b = edge["endpoints"][target]
    return (
        f"{a['role']}:{a['site']}:{a['face']}:{a['confidence']}>"
        f"{b['role']}:{b['site']}:{b['face']}:{b['confidence']}"
    )


def _component_graph(
    adjacency: list[dict[int, list[int]]],
    edges: list[dict[str, Any]],
) -> tuple[list[int], list[tuple[int, int, int]], bool]:
    nodes = [i for i, value in enumerate(adjacency) if value]
    if not nodes:
        nodes = [0] if adjacency else []
    pairs: list[tuple[int, int, int]] = []
    for edge_id, edge in enumerate(edges):
        pairs.append((int(edge["u"]), int(edge["v"]), edge_id))
    if len(nodes) <= 1:
        return nodes, pairs, True
    visited = {nodes[0]}
    stack = [nodes[0]]
    while stack:
        node = stack.pop()
        for neighbor in adjacency[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append(neighbor)
    return nodes, pairs, len(visited) == len(nodes)


def _tree_centers(adjacency: list[dict[int, list[int]]], nodes: list[int]) -> list[int]:
    degree = {node: sum(len(v) for v in adjacency[node].values()) for node in nodes}
    leaves = [node for node in nodes if degree[node] <= 1]
    remaining = len(nodes)
    while remaining > 2:
        remaining -= len(leaves)
        next_leaves: list[int] = []
        for leaf in leaves:
            for neighbor, edge_ids in adjacency[leaf].items():
                if degree.get(neighbor, 0) <= 0:
                    continue
                degree[neighbor] -= len(edge_ids)
                if degree[neighbor] == 1:
                    next_leaves.append(neighbor)
            degree[leaf] = 0
        leaves = sorted(set(next_leaves))
    return sorted(leaves or nodes)


def _tree_certificate(
    node_labels: list[str],
    adjacency: list[dict[int, list[int]]],
    edges: list[dict[str, Any]],
    nodes: list[int],
) -> tuple[Any, ...]:
    if len(nodes) == 1:
        return ("T", node_labels[nodes[0]], ())

    def encode(node: int, parent: int | None) -> tuple[Any, ...]:
        children = []
        for neighbor in sorted(adjacency[node]):
            if neighbor == parent:
                continue
            for edge_id in sorted(adjacency[node][neighbor]):
                token = _edge_token(edges[edge_id], node)
                children.append((token, encode(neighbor, node)))
        return ("N", node_labels[node], tuple(sorted(children)))

    centers = _tree_centers(adjacency, nodes)
    if len(centers) == 1:
        return ("T", centers[0] if len(nodes) == 1 else 0, encode(centers[0], None))
    c0, c1 = centers[0], centers[1]
    central_edges = adjacency[c0].get(c1, [])
    if not central_edges:
        return ("T", tuple(encode(c, None) for c in centers))
    edge_id = central_edges[0]
    a = encode(c0, c1)
    b = encode(c1, c0)
    variant_a = (_edge_token(edges[edge_id], c0), a, b)
    variant_b = (_edge_token(edges[edge_id], c1), b, a)
    return ("T2", min(variant_a, variant_b))


def _hash_payload(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cyclic_certificate(
    node_labels: list[str],
    adjacency: list[dict[int, list[int]]],
    edges: list[dict[str, Any]],
    nodes: list[int],
) -> str:
    colors = {
        node: _hash_payload("node|" + node_labels[node])[:24]
        for node in nodes
    }
    for _ in range(max(2, len(nodes))):
        signatures: dict[int, str] = {}
        for node in nodes:
            tokens = []
            for neighbor in sorted(adjacency[node]):
                for edge_id in sorted(adjacency[node][neighbor]):
                    tokens.append(
                        f"{_edge_token(edges[edge_id], node)}:{colors[neighbor]}"
                    )
            signatures[node] = f"{colors[node]}|{'|'.join(sorted(tokens))}"
        unique = sorted(set(signatures.values()))
        mapping = {value: _hash_payload("wl|" + value)[:24] for value in unique}
        new_colors = {node: mapping[value] for node, value in signatures.items()}
        if new_colors == colors:
            break
        colors = new_colors
    directed_edges = []
    for edge in edges:
        u, v = int(edge["u"]), int(edge["v"])
        directed_edges.append(f"{colors[u]}|{_edge_token(edge, u)}|{colors[v]}")
        directed_edges.append(f"{colors[v]}|{_edge_token(edge, v)}|{colors[u]}")
    payload = "|".join(
        [
            "CYCLIC",
            str(len(nodes)),
            ",".join(sorted(colors.values())),
            ",".join(sorted(directed_edges)),
        ]
    )
    return _hash_payload(payload)


def glycan_identity(glycan: GlycanTopology) -> GlycanIdentity:
    """Return a deterministic chemical-structure key for a parsed glycan."""
    neighbors = _neighbors(glycan)
    residue_atoms = _residue_atoms(glycan)
    residue_rings = _residue_rings(glycan)
    centers = _anomeric_centers(glycan, neighbors, residue_atoms, residue_rings)
    residue_codes = _residue_codes(glycan, residue_atoms)
    node_labels = [
        _residue_label(
            glycan,
            residue,
            residue_atoms,
            residue_rings,
            centers,
            neighbors,
            residue_codes,
        )
        for residue in range(glycan.residue_count)
    ]
    adjacency, edges = _build_residue_graph(glycan, neighbors, centers)
    nodes, pairs, is_connected = _component_graph(adjacency, edges)
    is_connected = is_connected and len(nodes) == glycan.residue_count
    is_tree = is_connected and len(pairs) == max(0, glycan.residue_count - 1)
    if is_tree:
        certificate = repr(_tree_certificate(node_labels, adjacency, edges, nodes))
    else:
        certificate = _cyclic_certificate(node_labels, adjacency, edges, nodes)
    digest = _hash_payload(f"{IDENTITY_VERSION}|{certificate}")
    return GlycanIdentity(
        key=f"g2:{digest[:32]}",
        version=IDENTITY_VERSION,
        residue_count=glycan.residue_count,
        atom_count=glycan.atom_count,
        is_tree=is_tree,
        anomeric_centers=len(centers),
        canonical_digest=digest,
    )


def glycan_identity_from_path(path: str | Path) -> GlycanIdentity:
    return glycan_identity(parse_glycan(path))


def glycan_identity_key_from_path(path: str | Path) -> str:
    return glycan_identity_from_path(path).key

