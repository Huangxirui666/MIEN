"""PDB parsing, glycan topology, interface-graph construction, and pose export."""

from __future__ import annotations

import math
import re
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
import torch
from rdkit import Chem, RDLogger
from scipy.spatial import cKDTree
from torch_geometric.data import Data

from .graph_schema import (
    EDGE_DIM,
    EDGE_DIST_CUTOFF,
    EDGE_DIST_DIM,
    EDGE_FEATURE_NAMES,
    N_LIGAND_FEATURES,
    N_PROTEIN_FEATURES,
)

RDLogger.DisableLog("rdApp.*")

AA3 = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
)
AA_INDEX = {name: i for i, name in enumerate(AA3)}
BACKBONE_NAMES = {"N", "CA", "C", "O"}
AA_GROUP_BY_RESIDUE = {
    "ALA": "hydrophobic", "VAL": "hydrophobic", "LEU": "hydrophobic",
    "ILE": "hydrophobic", "MET": "hydrophobic", "PHE": "aromatic",
    "TYR": "aromatic", "TRP": "aromatic", "SER": "polar",
    "THR": "polar", "ASN": "polar", "GLN": "polar", "ARG": "positive",
    "LYS": "positive", "HIS": "positive", "ASP": "negative",
    "GLU": "negative", "GLY": "gly_pro_cys", "PRO": "gly_pro_cys",
    "CYS": "gly_pro_cys",
}
PROTEIN_GROUP_INDEX = {
    name: i for i, name in enumerate(
        ("hydrophobic", "aromatic", "polar", "positive", "negative", "gly_pro_cys")
    )
}
METALS = {"ZN", "CA", "MG", "MN", "FE", "CO", "CD", "NI", "CU"}
WATER = {"HOH", "WAT", "DOD", "H2O"}


def _vdw(name: str) -> float:
    table = Chem.GetPeriodicTable()
    element = str(name).strip().title()
    try:
        return float(table.GetRvdw(element))
    except Exception:
        return 1.70


def _element_pdb(line: str) -> str:
    raw = line[76:78].strip().upper()
    if raw:
        return raw
    name = line[12:16].strip().upper()
    if name[:2].isalpha() and name[:2] not in {"CA", "CB", "CG", "CD", "CE", "CZ", "ND", "NE", "NH", "NZ", "OD", "OE", "OG", "OH", "SD", "SG"}:
        return name[:2]
    return name[:1]


def _coord(line: str) -> np.ndarray:
    return np.array(
        [float(line[30:38]), float(line[38:46]), float(line[46:54])],
        dtype=np.float32,
    )


def _reskey(line: str) -> tuple[str, int, str, str]:
    return (
        line[21:22].strip() or "_",
        int(line[22:26]),
        line[26:27].strip(),
        line[17:20].strip().upper(),
    )


def protein_role(resname: str, atom_name: str, element: str) -> int:
    res = resname.upper()
    atom = atom_name.upper()
    if res in AA3:
        if atom == "N":
            return 0
        if atom == "O":
            return 1
        if atom in {"OG", "OG1", "OH"}:
            return 2
        if res in {"ASP", "GLU"} and atom in {"OD1", "OD2", "OE1", "OE2"}:
            return 3
        if res in {"ASN", "GLN"} and atom in {"ND2", "NE2"}:
            return 4
        if (res == "ARG" and atom in {"NE", "NH1", "NH2"}) or (res == "LYS" and atom == "NZ") or (res == "HIS" and atom in {"ND1", "NE2"}):
            return 5
        aromatic = {
            "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
            "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
            "TRP": {"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
            "HIS": {"CG", "CD2", "CE1"},
        }
        if atom in aromatic.get(res, set()):
            return 6
        if element == "C":
            return 7
    return 8


def _ligand_role(name: str, element: str) -> int:
    atom = name.upper()
    digits = [int(v) for v in re.findall(r"\d+", atom)]
    digit = digits[0] if digits else None
    if element == "O":
        if digit == 5:
            return 1
        if digit == 7:
            return 6
        return 3
    if element == "N":
        return 1 if digit == 5 else 5
    if element in {"P", "S", "F", "CL", "BR", "I"}:
        return 7
    if element == "C":
        if digit == 1:
            return 2
        if digit in {2, 3, 4, 5}:
            return 0
        return 4
    return 9


@dataclass(frozen=True)
class ProteinAtom:
    element: str
    coord: np.ndarray
    name: str
    resname: str
    chain: str
    resseq: int
    icode: str
    aa_idx: int
    backbone: int
    role: int

    @property
    def residue_id(self) -> tuple[str, int, str]:
        return (self.chain, self.resseq, self.icode)


@dataclass
class GlycanTopology:
    coords: np.ndarray
    elements: tuple[str, ...]
    names: tuple[str, ...]
    resnames: tuple[str, ...]
    residue_keys: tuple[tuple[str, int, str, str], ...]
    residue_index: np.ndarray
    residue_ids: tuple[tuple[str, int, str], ...]
    bonds: np.ndarray  # (m, 3): i, j, class {0..4}
    rings: tuple[tuple[int, ...], ...]
    ring_mask: np.ndarray
    scaffold_mask: np.ndarray
    torsion_specs: tuple[tuple[tuple[int, int], tuple[int, int, int, int]], ...]
    cross_bonds: tuple[tuple[int, int], ...]
    backbone_tree: nx.Graph
    pdb_lines: tuple[str, ...]

    @property
    def atom_count(self) -> int:
        return len(self.coords)

    @property
    def residue_count(self) -> int:
        return len(self.residue_ids)


@dataclass
class EventTopology:
    event_id: str
    glycan: GlycanTopology
    protein_atoms: tuple[ProteinAtom, ...]
    receptor_coords: np.ndarray
    receptor_radii: np.ndarray
    complex_lines: tuple[str, ...]
    glycan_template_keys: frozenset[tuple[str, int, str, str]]
    full_receptor_coords: np.ndarray | None = None
    full_receptor_radii: np.ndarray | None = None

    @property
    def protein_coords(self) -> np.ndarray:
        return np.stack([a.coord for a in self.protein_atoms])

    @property
    def protein_roles(self) -> np.ndarray:
        return np.array([a.role for a in self.protein_atoms], dtype=np.int64)

    def export_complex(self, glycan_coords: np.ndarray) -> str:
        """Return the original complex with only glycan heavy-atom coordinates replaced."""
        coords = np.asarray(glycan_coords, dtype=np.float32)
        if coords.shape != self.glycan.coords.shape or not np.isfinite(coords).all():
            raise ValueError("Invalid glycan coordinates for PDB export")
        lines = list(self.complex_lines)
        order = []
        for idx, line in enumerate(lines):
            if (
                line.startswith(("HETATM", "ATOM"))
                and _reskey(line) in self.glycan_template_keys
                and _element_pdb(line) not in {"H", "D"}
            ):
                order.append(idx)
        if len(order) != len(coords):
            # The complex may omit a sugar atom representation; append glycan-only records.
            base = "\n".join(lines + ["TER", "END"])
            gly = "\n".join(_replace_pdb_coords(self.glycan.pdb_lines, coords))
            return base.rstrip() + "\n" + gly + "\n"
        for idx, xyz in zip(order, coords):
            s = lines[idx]
            lines[idx] = s[:30] + "".join(f"{v:8.3f}" for v in xyz) + s[54:]
        return "\n".join(lines).rstrip() + "\n"


def _replace_pdb_coords(lines: Iterable[str], coords: np.ndarray) -> list[str]:
    out = list(lines)
    atom_ids = [i for i, line in enumerate(out) if line.startswith(("ATOM  ", "HETATM"))]
    if len(atom_ids) != len(coords):
        raise ValueError(f"PDB has {len(atom_ids)} atoms, coordinates have {len(coords)}")
    for idx, xyz in zip(atom_ids, coords):
        s = out[idx]
        out[idx] = s[:30] + "".join(f"{v:8.3f}" for v in xyz) + s[54:]
    return out


def _ring_membership(mol: Chem.Mol) -> list[tuple[int, ...]]:
    try:
        rings = [tuple(map(int, r)) for r in Chem.GetSymmSSSR(mol)]
    except Exception:
        rings = []
    return rings


def _shortest_path_within_residue(
    graph: nx.Graph,
    start: int,
    goal: int,
    residue_index: np.ndarray,
    residue: int,
) -> list[int]:
    nodes = {i for i in graph.nodes if int(residue_index[i]) == residue}
    sub = graph.subgraph(nodes)
    if start not in sub or goal not in sub:
        return []
    try:
        return list(nx.shortest_path(sub, start, goal))
    except nx.NetworkXNoPath:
        return []


def parse_glycan(glycan_path: str | Path) -> GlycanTopology:
    lines = [
        line for line in Path(glycan_path).read_text().splitlines()
        if line.startswith(("ATOM  ", "HETATM")) and _element_pdb(line) not in {"H", "D"}
    ]
    if not lines:
        raise ValueError(f"No glycan atoms in {glycan_path}")
    coords = np.stack([_coord(line) for line in lines]).astype(np.float32)
    elements = tuple(_element_pdb(line) for line in lines)
    names = tuple(line[12:16].strip().upper() for line in lines)
    reskeys = tuple(_reskey(line) for line in lines)
    resnames = tuple(key[3] for key in reskeys)
    residue_ids = tuple(key[:3] for key in reskeys)
    unique_residues = tuple(dict.fromkeys(residue_ids))
    rid = {key: i for i, key in enumerate(unique_residues)}
    residue_index = np.array([rid[key[:3]] for key in reskeys], dtype=np.int64)

    mol = Chem.MolFromPDBBlock("\n".join(lines + ["END"]), sanitize=False, removeHs=False)
    if mol is None or mol.GetNumAtoms() != len(lines):
        raise ValueError(f"RDKit could not parse glycan topology: {glycan_path}")
    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    rings = _ring_membership(mol)
    ring_mask = np.zeros(len(lines), dtype=bool)
    for ring in rings:
        ring_mask[list(ring)] = True

    bonds_rows: list[tuple[int, int, int]] = []
    graph = nx.Graph()
    graph.add_nodes_from(range(len(lines)))
    for bond in mol.GetBonds():
        i, j = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        if i == j:
            continue
        bt = float(bond.GetBondTypeAsDouble())
        cls = 0 if bt == 1.0 else 1 if bt == 2.0 else 2 if bt == 3.0 else 3 if bond.GetIsAromatic() else 4
        bonds_rows.append((i, j, cls))
        graph.add_edge(i, j)
    bonds = np.asarray(bonds_rows, dtype=np.int64).reshape(-1, 3)

    # Deterministic CARVE scaffold: every ring atom plus the topology-derived
    # linkage paths from each ring anomeric carbon to the inter-residue bridge.
    scaffold = ring_mask.copy()
    neighbors = {i: {int(n) for n in graph.neighbors(i)} for i in graph.nodes}
    ring_oxygen: dict[int, int] = {}
    for ring in rings:
        rs = {int(residue_index[i]) for i in ring}
        oxy = [i for i in ring if elements[i] == "O"]
        if len(rs) != 1 or len(oxy) != 1:
            continue
        o = oxy[0]
        for c in neighbors[o].intersection(ring):
            c_has_c1 = any(
                int(residue_index[j]) == int(residue_index[c])
                and names[j] == "C1"
                and j not in ring
                for j in neighbors[c]
            )
            if names[c] == "C1" or (names[c] == "C2" and c_has_c1):
                ring_oxygen[c] = o

    cross_bonds: set[tuple[int, int]] = set()
    for o, atom in enumerate(mol.GetAtoms()):
        if elements[o] != "O" or len(neighbors[o]) != 2:
            continue
        carbons = sorted(neighbors[o])
        if any(elements[c] != "C" for c in carbons):
            continue
        if int(residue_index[carbons[0]]) == int(residue_index[carbons[1]]):
            continue
        cross_bonds.add(tuple(sorted((o, carbons[0]))))
        cross_bonds.add(tuple(sorted((o, carbons[1]))))
        scaffold[o] = True
        scaffold[carbons] = True
        for c in carbons:
            r = int(residue_index[c])
            c1_options = [
                i for i in range(len(lines))
                if int(residue_index[i]) == r and names[i] in {"C1", "C2"} and ring_mask[i]
            ]
            if c1_options:
                anom = next((i for i in c1_options if names[i] == "C1"), c1_options[0])
                path = _shortest_path_within_residue(graph, anom, c, residue_index, r)
                scaffold[path] = True

        donors = [c for c in carbons if c in ring_oxygen]
    # Keep phi and psi explicitly in a clean mapping.
    clean_specs: list[tuple[tuple[int, int], tuple[int, int, int, int]]] = []
    for o, atom in enumerate(mol.GetAtoms()):
        if elements[o] != "O" or len(neighbors[o]) != 2:
            continue
        carbons = sorted(neighbors[o])
        if any(elements[c] != "C" for c in carbons):
            continue
        if int(residue_index[carbons[0]]) == int(residue_index[carbons[1]]):
            continue
        donors = [c for c in carbons if c in ring_oxygen]
        if len(donors) != 1:
            continue
        donor = donors[0]
        acceptor = carbons[0] if carbons[1] == donor else carbons[1]
        m = re.fullmatch(r"C(\d+)", names[acceptor])
        if not m:
            continue
        num = int(m.group(1))
        target = f"C{num - 1 if num > 1 else 2}"
        adj = [i for i in neighbors[acceptor] if int(residue_index[i]) == int(residue_index[acceptor]) and names[i] == target]
        external = [c for c in carbons if int(residue_index[c]) != int(residue_index[o])]
        if len(adj) == 1 and len(external) == 1:
            clean_specs.append(((min(external[0], o), max(external[0], o)), (ring_oxygen[donor], donor, o, acceptor)))
            # Store psi as a second quartet keyed to the same edge pair with ordinal 4.
            clean_specs.append(((min(external[0], o), max(external[0], o)), (donor, o, acceptor, adj[0])))

    return GlycanTopology(
        coords=coords,
        elements=elements,
        names=names,
        resnames=resnames,
        residue_keys=reskeys,
        residue_index=residue_index,
        residue_ids=unique_residues,
        bonds=bonds,
        rings=tuple(rings),
        ring_mask=ring_mask,
        scaffold_mask=scaffold,
        torsion_specs=tuple(clean_specs),  # type: ignore[arg-type]
        cross_bonds=tuple(sorted(cross_bonds)),
        backbone_tree=graph,
        pdb_lines=tuple(lines),
    )


def _parse_protein_atoms(path: str | Path, *, atoms_only: bool) -> tuple[ProteinAtom, ...]:
    out: list[ProteinAtom] = []
    prefix = "ATOM  " if atoms_only else ("ATOM  ", "HETATM")
    for line in Path(path).read_text().splitlines():
        if not line.startswith(prefix):
            continue
        resname = line[17:20].strip().upper()
        element = _element_pdb(line)
        if element == "H" or resname in WATER:
            continue
        name = line[12:16].strip().upper()
        aa_idx = AA_INDEX.get(resname, 20)
        role = protein_role(resname, name, element) if line.startswith("ATOM  ") else 8
        chain, resseq, _icode, _ = _reskey(line)
        out.append(ProteinAtom(
            element=element,
            coord=_coord(line),
            name=name,
            resname=resname,
            chain=chain,
            resseq=resseq,
            icode=_icode,
            aa_idx=aa_idx,
            backbone=int(name in BACKBONE_NAMES),
            role=role,
        ))
    return tuple(out)


def load_event_topology(complex_path: str | Path, receptor_path: str | Path, glycan_path: str | Path, event_id: str, full_receptor_path: str | Path | None = None) -> EventTopology:
    complex_lines = tuple(Path(complex_path).read_text().splitlines())
    glycan = parse_glycan(glycan_path)
    protein_atoms = _parse_protein_atoms(complex_path, atoms_only=True)
    receptor_atoms = _parse_protein_atoms(receptor_path, atoms_only=False)
    receptor_coords = np.stack([a.coord for a in receptor_atoms]).astype(np.float32)
    receptor_radii = np.array([_vdw(a.element) for a in receptor_atoms], dtype=np.float32)
    keys = frozenset((k[0], k[1], k[2], k[3]) for k in glycan.residue_keys)
    if full_receptor_path is not None and Path(full_receptor_path).is_file():
        atoms = _parse_protein_atoms(full_receptor_path, atoms_only=False)
        full_coords = np.stack([a.coord for a in atoms]).astype(np.float32)
        full_radii = np.array([_vdw(a.element) for a in atoms], dtype=np.float32)
    else:
        full_coords = full_radii = None
    return EventTopology(event_id, glycan, protein_atoms, receptor_coords, receptor_radii,
                         complex_lines, keys, full_coords, full_radii)


def protein_feature_tensor(atoms: tuple[ProteinAtom, ...] | list[ProteinAtom]) -> torch.Tensor:
    feats = np.zeros((len(atoms), N_PROTEIN_FEATURES), dtype=np.float32)
    elem_index = {"C": 0, "N": 1, "O": 2}
    for row, atom in enumerate(atoms):
        col = 0
        if atom.element in elem_index:
            feats[row, col + elem_index[atom.element]] = 1.0
        col += 3
        group = AA_GROUP_BY_RESIDUE.get(AA3[atom.aa_idx], "other") if atom.aa_idx < len(AA3) else "other"
        if group in PROTEIN_GROUP_INDEX:
            feats[row, col + PROTEIN_GROUP_INDEX[group]] = 1.0
        col += 6
        feats[row, col] = float(atom.backbone)
        col += 1
        if 0 <= atom.role < 7:
            feats[row, col + atom.role] = 1.0
    return torch.from_numpy(feats)


def ligand_feature_tensor(glycan: GlycanTopology) -> torch.Tensor:
    n = glycan.atom_count
    feats = np.zeros((n, N_LIGAND_FEATURES), dtype=np.float32)
    adjacency = [[] for _ in range(n)]
    for i, j, _ in glycan.bonds.tolist():
        adjacency[i].append(j)
        adjacency[j].append(i)
    elem_cols = {"C": 0, "N": 1, "O": 2, "P": 3, "S": 4}
    hyb_cols = {"SP": 0, "SP2": 1, "SP3": 2}
    for i, element in enumerate(glycan.elements):
        col = 0
        feats[i, col + elem_cols.get(element, 5)] = 1.0
        col += 6
        role = _ligand_role(glycan.names[i], element)
        bonded_elements = {glycan.elements[j] for j in adjacency[i]}
        if element == "O" and bonded_elements.intersection({"S", "P"}):
            role = 8
        feats[i, col + min(role, 9)] = 1.0
        col += 10
        deg = len(adjacency[i])
        hyb = 2 if element == "C" else 0
        if glycan.ring_mask[i]:
            hyb = 1 if element == "C" and deg >= 4 else 2
        feats[i, col + hyb_cols.get(hyb, 3)] = 1.0
        col += 4
        feats[i, col + min(deg, 4)] = 1.0
        col += 5
        feats[i, col] = 1.0  # hcount 0: prepared structures omit hydrogen atoms
        col += 5
        hetero = sum(1 for j in adjacency[i] if glycan.elements[j] in {"N", "O", "S", "P"})
        feats[i, col + min(hetero, 3)] = 1.0
        col += 4
        feats[i, col] = float(glycan.ring_mask[i])
        feats[i, col + 1] = float(
            element == "C" and any(glycan.elements[j] == "O" and len(adjacency[j]) == 1 for j in adjacency[i])
        )
        feats[i, col + 2] = float(element == "C" and sum(glycan.elements[j] == "O" for j in adjacency[i]) >= 2)
        feats[i, col + 3] = 0.0
        feats[i, col + 4] = float(element in {"S", "P"} or (element == "O" and "S" in bonded_elements))
        feats[i, col + 5] = float(element in {"S", "P"} or (element == "O" and "P" in bonded_elements))
    return torch.from_numpy(feats)


def semantic_mask(protein_roles: np.ndarray, ligand_roles: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    polar = (
        np.isin(protein_roles, [0, 1, 2, 3, 4, 5])
        & np.isin(ligand_roles, [1, 3, 5, 6])
        & (dist >= 2.4)
        & (dist <= 3.5)
    )
    chpi = (protein_roles == 6) & np.isin(ligand_roles, [0, 2, 4]) & (dist >= 3.0) & (dist <= 4.2)
    return polar, chpi


def semantic_contacts(
    protein_coords: np.ndarray,
    protein_roles: np.ndarray,
    ligand_coords: np.ndarray,
    ligand_roles: np.ndarray,
    *,
    max_dist: float = 4.5,
    protein_tree: cKDTree | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(protein_coords) == 0 or len(ligand_coords) == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, z
    tree = protein_tree or cKDTree(protein_coords)
    sparse = tree.sparse_distance_matrix(cKDTree(ligand_coords), max_dist + 1e-3, output_type="coo_matrix")
    pi = np.asarray(sparse.row, dtype=np.int64)
    li = np.asarray(sparse.col, dtype=np.int64)
    dist = np.linalg.norm(protein_coords[pi] - ligand_coords[li], axis=1)
    polar, chpi = semantic_mask(protein_roles[pi], ligand_roles[li], dist)
    keep = (polar | chpi) & (dist >= 1.2) & (dist <= max_dist)
    return pi[keep], li[keep], polar[keep], chpi[keep]


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-6:
        return 0.0
    return float(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)))


def _dihedral(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    p0 = a.astype(np.float64)
    p1 = b.astype(np.float64)
    p2 = c.astype(np.float64)
    p3 = d.astype(np.float64)
    b0, b1, b2 = p1 - p0, p2 - p1, p3 - p2
    n = np.linalg.norm(b1)
    if n < 1e-7:
        return 0.0
    b1 = b1 / n
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def _orientation_features(pos: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    e = edge_index.shape[1]
    out = np.zeros((e, 6), dtype=np.float32)
    if len(pos) == 0:
        return out
    for k, (u, v) in enumerate(edge_index.T.tolist()):
        du = np.linalg.norm(pos - pos[u], axis=1)
        du[u] = np.inf
        if v < len(du):
            du[v] = np.inf
        a = int(np.argmin(du))
        dv = np.linalg.norm(pos - pos[v], axis=1)
        dv[u] = np.inf
        dv[v] = np.inf
        b = int(np.argmin(dv))
        ang1 = _angle(pos[a], pos[u], pos[v])
        ang2 = _angle(pos[u], pos[v], pos[b])
        tor = _dihedral(pos[a], pos[u], pos[v], pos[b])
        out[k] = [np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2), np.sin(tor), np.cos(tor)]
    return out


def minimal_interface_graph(graph: Data) -> Data:
    """Project an expanded CPU graph before batching, retaining all glycan atoms."""
    if graph.graph_neighborhood != 'expanded':
        raise ValueError('Minimal interface projection requires expanded inputs')
    src, dst = graph.edge_index
    polar = EDGE_FEATURE_NAMES.index('cross_polar')
    chpi = EDGE_FEATURE_NAMES.index('cross_chpi')
    semantic = graph.edge_attr[:, [polar, chpi]].bool().any(dim=1)
    edges = semantic | (graph.ligand_mask[src] & graph.ligand_mask[dst])
    nodes = graph.ligand_mask.clone()
    nodes[graph.edge_index[:, semantic].flatten()] = True
    result = copy(graph)
    for name in ('pos', 'ligand_mask', 'protein_mask', 'x_ligand', 'x_protein',
                 'fragment_index', 'residue_index'):
        result[name] = graph[name][nodes]
    result.num_nodes = len(result.pos)
    remap = nodes.long().cumsum(0) - 1
    result.edge_index = remap[graph.edge_index[:, edges]]
    result.edge_attr = graph.edge_attr[edges]
    if 'contact_geometry' in graph:
        result.contact_geometry = graph.contact_geometry[edges]
    # The two nearest neighbours used for angles can change after pruning.
    start = EDGE_FEATURE_NAMES.index('orient_0')
    orientation = _orientation_features(result.pos.numpy(), result.edge_index.numpy())
    result.edge_attr[:, start:start + orientation.shape[1]] = torch.from_numpy(orientation)
    result.graph_neighborhood = 'minimal'
    return result


def gaussian_expansion(dist: torch.Tensor, cutoff: float = EDGE_DIST_CUTOFF, num: int = EDGE_DIST_DIM) -> torch.Tensor:
    centers = torch.linspace(0.0, cutoff, num, dtype=dist.dtype, device=dist.device)
    sigma = cutoff / num
    return torch.exp(-((dist[:, None] - centers[None, :]) ** 2) / (2.0 * sigma ** 2))


def ligand_fragments(glycan: GlycanTopology) -> torch.Tensor:
    parent = list(range(glycan.atom_count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i in range(glycan.atom_count):
        if not glycan.ring_mask[i]:
            union(i, i)
    for ring in glycan.rings:
        if ring:
            r0 = find(ring[0])
            for i in ring[1:]:
                union(r0, i)
    roots = [find(i) for i in range(glycan.atom_count)]
    uniq = {root: idx for idx, root in enumerate(dict.fromkeys(roots))}
    return torch.tensor([uniq[r] for r in roots], dtype=torch.long)


def build_candidate_graph(
    topology: EventTopology,
    glycan_coords: np.ndarray,
    *,
    event_id: str | None = None,
    candidate_id: str = "",
    targets: dict[str, float | int | str] | None = None,
    neighborhood: str = "minimal",
) -> Data:
    if neighborhood not in {"minimal", "expanded", "full"}:
        raise ValueError(f"Unsupported graph neighborhood mode: {neighborhood}")
    coords = np.asarray(glycan_coords, dtype=np.float32)
    if coords.shape != topology.glycan.coords.shape:
        raise ValueError("Glycan coordinate shape does not match topology")
    glycan = topology.glycan
    n_lig = glycan.atom_count
    lig_roles = np.array([_ligand_role(glycan.names[i], glycan.elements[i]) for i in range(n_lig)], dtype=np.int64)
    pro_coords = topology.protein_coords
    pro_roles = topology.protein_roles
    tree = getattr(topology, "_protein_tree", None)
    if tree is None:
        tree = cKDTree(pro_coords)
        topology._protein_tree = tree  # type: ignore[attr-defined]
    pi, li, polar, chpi = semantic_contacts(pro_coords, pro_roles, coords, lig_roles, protein_tree=tree)
    semantic_flags = {
        (int(p_old), int(l_idx)): (bool(is_polar), bool(is_chpi))
        for p_old, l_idx, is_polar, is_chpi in zip(pi.tolist(), li.tolist(), polar.tolist(), chpi.tolist())
    }
    if neighborhood == "minimal":
        selected = np.unique(pi)
    elif neighborhood == "expanded":
        nearby = tree.query_ball_point(coords, r=EDGE_DIST_CUTOFF)
        selected = np.asarray(
            sorted({int(index) for indices in nearby for index in indices}),
            dtype=np.int64,
        )
        if not len(selected):
            selected = np.unique(pi)
    else:
        nearby = tree.query_ball_point(coords, r=8.0)
        nearby_atoms = {int(index) for indices in nearby for index in indices}
        residue_ids = {topology.protein_atoms[index].residue_id for index in nearby_atoms}
        selected = np.asarray(
            [index for index, atom in enumerate(topology.protein_atoms) if atom.residue_id in residue_ids],
            dtype=np.int64,
        )
        if not len(selected):
            selected = np.unique(pi)
    selected_atoms = [topology.protein_atoms[int(i)] for i in selected]
    remap = {int(old): new for new, old in enumerate(selected)}

    cross_pairs: list[tuple[int, int, bool, bool]] = []
    if neighborhood == "minimal":
        for (p_old, l_idx), (is_polar, is_chpi) in semantic_flags.items():
            p_new = n_lig + remap[p_old]
            cross_pairs.append((l_idx, p_new, is_polar, is_chpi))
            cross_pairs.append((p_new, l_idx, is_polar, is_chpi))
    else:
        selected_coords = np.stack([atom.coord for atom in selected_atoms]) if selected_atoms else np.zeros((0, 3), dtype=np.float32)
        selected_tree = cKDTree(selected_coords) if len(selected_coords) else None
        local_atoms_per_ligand = (
            selected_tree.query_ball_point(coords, r=EDGE_DIST_CUTOFF)
            if selected_tree is not None
            else [[] for _ in range(len(coords))]
        )
        for l_idx, local_atoms in enumerate(local_atoms_per_ligand):
            for local_p in local_atoms:
                p_old = int(selected[int(local_p)])
                is_polar, is_chpi = semantic_flags.get((p_old, l_idx), (False, False))
                p_new = n_lig + int(local_p)
                cross_pairs.append((l_idx, p_new, is_polar, is_chpi))
                cross_pairs.append((p_new, l_idx, is_polar, is_chpi))

    bond_edges: list[tuple[int, int, int]] = []
    for i, j, cls in glycan.bonds.tolist():
        bond_edges.append((int(i), int(j), int(cls)))
        bond_edges.append((int(j), int(i), int(cls)))

    protein_edges: list[tuple[int, int]] = []
    if neighborhood == "full" and len(selected_atoms) > 1:
        for local_i, local_j in cKDTree(selected_coords).query_pairs(r=EDGE_DIST_CUTOFF):
            a, b = n_lig + int(local_i), n_lig + int(local_j)
            protein_edges.extend(((a, b), (b, a)))

    edge_rows = (
        [(i, j) for i, j, _ in bond_edges]
        + [(i, j) for i, j, _, _ in cross_pairs]
        + protein_edges
    )
    edge_rows = sorted(set(edge_rows))
    edge_index = np.asarray(edge_rows, dtype=np.int64).T if edge_rows else np.zeros((2, 0), dtype=np.int64)
    edge_lookup = {pair: idx for idx, pair in enumerate(edge_rows)}

    pos = np.concatenate([coords, np.stack([a.coord for a in selected_atoms]) if len(selected_atoms) else np.zeros((0, 3), dtype=np.float32)], axis=0)
    n_nodes = len(pos)
    pos_t = torch.from_numpy(pos.astype(np.float32))
    ei_t = torch.from_numpy(edge_index)
    if edge_index.shape[1]:
        dist = torch.norm(pos_t[ei_t[0]] - pos_t[ei_t[1]], dim=-1)
    else:
        dist = torch.zeros(0)
    dist_feat = gaussian_expansion(dist)

    bond_feat = np.zeros((len(edge_rows), 5), dtype=np.float32)
    for i, j, cls in bond_edges:
        idx = edge_lookup[(i, j)]
        bond_feat[idx, min(max(cls, 0), 4)] = 1.0
    cross_feat = np.zeros((len(edge_rows), 2), dtype=np.float32)
    for i, j, is_polar, is_chpi in cross_pairs:
        idx = edge_lookup[(i, j)]
        cross_feat[idx, 0] = float(is_polar)
        cross_feat[idx, 1] = float(is_chpi)
    orient_feat = _orientation_features(pos, edge_index)
    torsion_feat = np.zeros((len(edge_rows), 4), dtype=np.float32)
    torsion_map: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
    for pair, quartet in glycan.torsion_specs:
        torsion_map.setdefault(pair, []).append(quartet)
    for pair, quartets in torsion_map.items():
        if len(quartets) < 2:
            continue
        q_phi, q_psi = quartets[0], quartets[1]
        phi = _dihedral(coords[q_phi[0]], coords[q_phi[1]], coords[q_phi[2]], coords[q_phi[3]])
        psi = _dihedral(coords[q_psi[0]], coords[q_psi[1]], coords[q_psi[2]], coords[q_psi[3]])
        vals = [math.sin(phi), math.cos(phi), math.sin(psi), math.cos(psi)]
        for src, dst in ((pair[0], pair[1]), (pair[1], pair[0])):
            if (src, dst) in edge_lookup:
                torsion_feat[edge_lookup[(src, dst)]] = vals

    if edge_index.shape[1]:
        edge_attr = torch.cat([
            torch.from_numpy(bond_feat),
            dist_feat,
            torch.from_numpy(cross_feat),
            torch.from_numpy(orient_feat),
            torch.from_numpy(torsion_feat),
        ], dim=-1)
    else:
        edge_attr = torch.zeros((0, EDGE_DIM), dtype=torch.float32)

    prot_x_selected = protein_feature_tensor(selected_atoms)
    lig_x = ligand_feature_tensor(glycan)
    x_protein = torch.cat([torch.zeros(n_lig, N_PROTEIN_FEATURES), prot_x_selected], dim=0) if len(selected_atoms) else torch.zeros(n_lig, N_PROTEIN_FEATURES)
    x_ligand = torch.cat([lig_x, torch.zeros(len(selected_atoms), N_LIGAND_FEATURES)], dim=0) if len(selected_atoms) else lig_x
    protein_mask = torch.cat([torch.zeros(n_lig, dtype=torch.bool), torch.ones(len(selected_atoms), dtype=torch.bool)])
    ligand_mask = torch.cat([torch.ones(n_lig, dtype=torch.bool), torch.zeros(len(selected_atoms), dtype=torch.bool)])
    frag_lig = ligand_fragments(glycan)
    fragment_index = torch.cat([frag_lig, torch.full((len(selected_atoms),), -1, dtype=torch.long)])
    residue_index = torch.cat([torch.from_numpy(glycan.residue_index.astype(np.int64)), torch.full((len(selected_atoms),), -1, dtype=torch.long)])
    return Data(
        x_protein=x_protein,
        x_ligand=x_ligand,
        protein_mask=protein_mask,
        ligand_mask=ligand_mask,
        edge_index=ei_t,
        edge_attr=edge_attr,
        fragment_index=fragment_index,
        residue_index=residue_index,
        pos=pos_t,
        event_id=event_id or topology.event_id,
        candidate_id=candidate_id,
        num_nodes=n_nodes,
        targets=targets or {},
        graph_neighborhood=neighborhood,
    )
