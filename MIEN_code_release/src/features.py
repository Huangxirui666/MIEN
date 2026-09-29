from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data
from scipy.spatial import cKDTree

from feature_schema import (
    EDGE_DIM,
    EDGE_DIST_CUTOFF,
    EDGE_DIST_DIM,
    LIGAND_DEGREE_NAMES,
    LIGAND_ELEMENT_NAMES,
    LIGAND_ELEMENTS,
    LIGAND_FLAG_NAMES,
    LIGAND_HCOUNT_NAMES,
    LIGAND_HETERO_NAMES,
    LIGAND_HYBRIDIZATION_NAMES,
    LIGAND_NODE_FEATURE_NAMES,
    LIGAND_ROLE_NAMES,
    N_LIGAND_FEATURES,
    N_PROTEIN_FEATURES,
    PROTEIN_ELEMENT_NAMES,
    PROTEIN_ELEMENTS,
    PROTEIN_GROUP_NAMES,
    PROTEIN_NODE_FEATURE_NAMES,
    PROTEIN_ROLE_NAMES,
)

AA3 = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]
BACKBONE = {"N", "CA", "C", "O"}
METALS = {"ZN", "CA", "MG", "MN", "FE", "CO", "CD", "NI", "CU"}

# Residues allowed into the glycan node set.  Modified amino acids, buffer
# molecules and cofactors are deposited as HETATM records too; before this
# filter they were folded into the "sugar" and made up most of the ligand atoms
# of the affected complexes.
CARBOHYDRATE_RESIDUES = frozenset({
    # codes present in the carbohydrate-binding datasets used here
    "GLC", "NAG", "BGC", "GAL", "MAN", "SIA", "FRU", "FUC", "BDP", "NGA",
    "A2G", "SGN", "ASG", "G6P", "XYS", "ARA", "BG6", "RIB", "RP5",
    "DI1", "DI2", "DI3", "DI4", "POLY",
    # codes that appear in the external / ranking sets
    "GLA", "BMA", "NDG", "SLB", "MFU", "4QY", "MMA",
    # Generic residue name used by some in-house perturbation decoys.
    "LIG",
    # common additional PDB carbohydrate codes
    "FUL", "GCS", "GYM", "IDR", "KDO", "KD2", "LGC", "LTB", "MUR", "NAN",
    "NGC", "NGY", "RHA", "RIB", "SGC", "SOR", "SUC", "TAG", "TAL", "TRE",
    "X6P", "XUL", "Z6H",
    # additional BCAPIN disaccharide components
    "XYP", "GCV", "GU4", "YYJ", "RAM",
    # larger BCAPIN oligosaccharide components
    "BEM", "BXY", "LGU", "MAV",
})

# Amino-acid derivatives and other non-carbohydrate HETATM groups observed in
# the same datasets.  Unknown codes are resolved structurally (see
# ``_is_glycan_residue``) rather than being dropped silently.
NON_CARBOHYDRATE_RESIDUES = frozenset({
    # modified amino acids
    "PCA", "GCU", "SEP", "TPO", "CSO", "CSD", "CSX", "OCS", "CME", "CAS",
    "SME", "ME0", "MHO", "YCM", "TYS", "TYI", "IYR", "HIC", "HYP", "MLY",
    "M3L", "LLP", "TPQ", "AYA", "ZGL", "OHI", "NEP", "DAL",
})

_WARNED_HETATM = set()


def _is_glycan_residue(resname: str, atom_names) -> bool:
    """Decide whether a HETATM residue belongs to the glycan.

    Known carbohydrate codes are kept and known amino-acid derivatives are
    dropped.  For anything else the residue is classified structurally: a
    peptide residue carries an N/CA/C/O backbone, a carbohydrate does not.
    Unknown codes are reported once so they can be added to the lists above.
    """
    if resname in CARBOHYDRATE_RESIDUES:
        return True
    if resname in NON_CARBOHYDRATE_RESIDUES:
        return False
    looks_like_peptide = {"N", "CA", "C", "O"} <= {
        str(name).upper() for name in atom_names
    }
    if resname not in _WARNED_HETATM:
        _WARNED_HETATM.add(resname)
        verdict = (
            "classified as a modified amino acid and excluded"
            if looks_like_peptide
            else "kept as a glycan residue"
        )
        warnings.warn(
            f"unrecognised HETATM residue {resname!r}: {verdict}. "
            "Add it to CARBOHYDRATE_RESIDUES or NON_CARBOHYDRATE_RESIDUES "
            "in src/features.py.",
            stacklevel=2,
        )
    return not looks_like_peptide


PROTEIN_ROLE_DIM = len(PROTEIN_ROLE_NAMES)
LIGAND_ROLE_DIM = len(LIGAND_ROLE_NAMES)

# Named lookups keep the literals below pinned to the schema if the role or
# flag lists are ever extended.
LIG_ROLE_HYDROXYL_O = LIGAND_ROLE_NAMES.index("hydroxyl_O")
LIG_ROLE_ANIONIC_O = LIGAND_ROLE_NAMES.index("anionic_O")
LIG_ROLE_OTHER = LIGAND_ROLE_NAMES.index("other")
LIG_FLAG_INDEX = {name: i for i, name in enumerate(LIGAND_FLAG_NAMES)}

# ``_protein_role`` still distinguishes non-polar side-chain carbons from
# everything else; neither value has a channel in the reduced protein role
# block, because neither can be part of the minimal interface.
PROT_ROLE_OTHER_C = 7
PROT_ROLE_OTHER = 8

AA_GROUP_BY_RESIDUE = {
    "ALA": "hydrophobic",
    "VAL": "hydrophobic",
    "LEU": "hydrophobic",
    "ILE": "hydrophobic",
    "MET": "hydrophobic",
    "PHE": "aromatic",
    "TYR": "aromatic",
    "TRP": "aromatic",
    "SER": "polar",
    "THR": "polar",
    "ASN": "polar",
    "GLN": "polar",
    "ARG": "positive",
    "LYS": "positive",
    "HIS": "positive",
    "ASP": "negative",
    "GLU": "negative",
    "GLY": "gly_pro_cys",
    "PRO": "gly_pro_cys",
    "CYS": "gly_pro_cys",
}


def _first_digit(name):
    for ch in name:
        if ch.isdigit():
            return int(ch)
    return None


def _protein_role(resname, atom_name, element):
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
        if res == "ARG" and atom in {"NE", "NH1", "NH2"}:
            return 5
        if res == "LYS" and atom == "NZ":
            return 5
        if res == "HIS" and atom in {"ND1", "NE2"}:
            return 5
        aromatic = {
            "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
            "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
            "TRP": {
                "CG", "CD1", "CD2", "CE2", "CE3",
                "CZ2", "CZ3", "CH2",
            },
            "HIS": {"CG", "CD2", "CE1"},
        }
        if atom in aromatic.get(res, set()):
            return 6
        if element == "C":
            return 7
    return 8


def _ligand_role(atom_name, element, resname):
    atom = atom_name.upper()
    digit = _first_digit(atom)
    if element == "O":
        if digit == 5:
            return 1
        if digit == 7:
            return 6
        return 3
    if element == "N":
        if digit == 5:
            return 1
        return 5
    if element in {"P", "S", "F", "CL", "BR", "I"}:
        return 7
    if element == "C":
        if digit == 1:
            return 2
        if digit in {2, 3, 4, 5}:
            return 0
        return 4
    return LIG_ROLE_OTHER


def _element(line: str) -> str:
    return (line[76:78].strip().upper() or line[12:16].strip()[:1].upper())


def _coord(line: str):
    try:
        return [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    except ValueError:
        return None


def _resname(line: str) -> str:
    return line[17:20].strip().upper()


def _atom_name(line: str) -> str:
    return line[12:16].strip().upper()


NUCLEOTIDE_COFACTOR_RESNAMES = frozenset({
    "ADP", "AMP", "ATP", "CDP", "CMP", "CTP", "GDP", "GMP", "GTP",
    "PAPS", "UDP", "UMP", "UTP",
})


def _cofactor_protein_role(resname: str, atom_name: str, element: str) -> int:
    """Map a rigid cofactor atom onto the protein role vocabulary.

    This is deliberately a context approximation, not a chemical
    re-annotation.  Only atoms with a role that can pass the semantic-contact
    filter survive into the minimal interface.  Phosphate oxygens become
    carboxyl-like acceptors, other oxygens hydroxyl-like acceptors, nitrogen
    amide-like donors/acceptors, and nucleobase ring carbons aromatic.  The
    phosphorus itself has no protein element channel and is therefore dropped
    from the interface.
    """
    element = str(element).upper()
    atom_name = str(atom_name).upper()
    if element == "O":
        if any(tag in atom_name for tag in ("1A", "2A", "3A", "1B", "2B", "3B")):
            return PROTEIN_ROLE_NAMES.index("carboxyl_O")
        return PROTEIN_ROLE_NAMES.index("hydroxyl_O")
    if element == "N":
        return PROTEIN_ROLE_NAMES.index("amide_N")
    if element == "C" and resname.upper() in NUCLEOTIDE_COFACTOR_RESNAMES:
        # UDP/GDP/CMP base carbons (C2, C4, ...) have no prime mark; ribose
        # carbons are named C1', C2', ... and remain untyped context atoms.
        if "'" not in atom_name:
            return PROTEIN_ROLE_NAMES.index("aromatic_C")
    return PROT_ROLE_OTHER


def parse_complex(path: Path, cofactor_resnames=None):
    protein = []   # (element, aa_idx, backbone, coord, role)
    ligand = []    # (element, coord, atom_name, resname)
    ligand_lines = []
    lines = Path(path).read_text(errors="ignore").splitlines()
    cofactor_resnames = {
        str(name).strip().upper()
        for name in (cofactor_resnames or ())
        if str(name).strip()
    }

    # First pass: classify each HETATM residue.  ``parse_complex`` used to take
    # every non-metal HETATM group as the glycan, which pulled modified amino
    # acids (phosphoserine, pyroglutamate, sulfenic cysteine, ...) into the
    # sugar node set.
    het_atom_names: dict[tuple, list[str]] = {}
    for line in lines:
        if not line.startswith("HETATM"):
            continue
        key = (line[21], line[22:27], _resname(line))
        het_atom_names.setdefault(key, []).append(_atom_name(line))
    glycan_residues = {
        key for key, names in het_atom_names.items()
        if key[2] not in cofactor_resnames and _is_glycan_residue(key[2], names)
    }

    for line in lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        element = _element(line)
        coord = _coord(line)
        if not element or coord is None:
            continue
        if line.startswith("ATOM"):
            resname = _resname(line)
            atom_name = _atom_name(line)
            aa_idx = AA3.index(resname) if resname in AA3 else 20
            backbone = int(atom_name in BACKBONE)
            role = _protein_role(resname, atom_name, element)
            protein.append((element, aa_idx, backbone, coord, role))
        else:
            if element in METALS:
                # Metals are carried as "other" protein atoms so they can never
                # pass the semantic-contact filter.
                protein.append((element, 20, 0, coord, PROT_ROLE_OTHER))
                continue
            if element == "H":
                continue
            resname = _resname(line)
            if resname in cofactor_resnames:
                role = _cofactor_protein_role(
                    resname, _atom_name(line), element
                )
                protein.append((element, 20, 0, coord, role))
                continue
            key = (line[21], line[22:27], _resname(line))
            if key not in glycan_residues:
                continue
            ligand.append((element, coord, _atom_name(line), _resname(line)))
            ligand_lines.append(line)
    return protein, ligand, ligand_lines


def _onehot(index, size):
    value = np.zeros(size, dtype=np.float32)
    if 0 <= int(index) < size:
        value[int(index)] = 1.0
    return value


def _capped_index(value, size):
    return int(min(max(int(value), 0), size - 1))


def _ligand_atom_properties(ligand, ligand_lines):
    """Best-effort local chemistry for each ligand heavy atom.

    The function never raises for malformed ligands: it falls back to the
    heavy-atom bond graph and distance-based carbonyl/carboxylate checks.
    """
    n = len(ligand)
    props = [
        {
            "hybridization": "OTHER",
            "degree": 0,
            "hcount": 0,
            "hetero": 0,
            "ring": 0,
            "carbonyl": 0,
            "carboxylate": 0,
            "aromatic": 0,
            "sulfate": 0,
            "phosphate": 0,
            "anionic_o": 0,
        }
        for _ in range(n)
    ]

    adj = [[] for _ in range(n)]
    mol, _, mapping = _ligand_mol(ligand, ligand_lines)
    if mol is not None:
        reverse_mapping = {lig_idx: rd_idx for rd_idx, lig_idx in mapping.items()}
        for bond in mol.GetBonds():
            i = reverse_mapping.get(bond.GetBeginAtomIdx())
            j = reverse_mapping.get(bond.GetEndAtomIdx())
            if i is not None and j is not None:
                adj[i].append(j)
                adj[j].append(i)
    else:
        for i, j, _ in ligand_bonds(ligand, ligand_lines):
            if 0 <= i < n and 0 <= j < n:
                adj[i].append(j)
                adj[j].append(i)
    for i, atom in enumerate(ligand):
        props[i]["degree"] = len(adj[i])
        props[i]["hetero"] = sum(
            1 for j in adj[i] if ligand[j][0].upper() in {"N", "O", "S", "P"}
        )

    # Ring membership, hydrogen count and aromatic flags.  PDB bond orders are
    # often incomplete, so this path is deliberately best-effort.
    if mol is not None:
        try:
            mol.UpdatePropertyCache(strict=False)
        except Exception:
            pass
        try:
            Chem.GetSymmSSSR(mol)
        except Exception:
            pass
        for ra_idx, lig_idx in mapping.items():
            try:
                atom = mol.GetAtomWithIdx(ra_idx)
                props[lig_idx]["degree"] = int(atom.GetDegree())
                props[lig_idx]["hcount"] = int(atom.GetTotalNumHs())
                props[lig_idx]["hetero"] = sum(
                    1
                    for nb in atom.GetNeighbors()
                    if nb.GetSymbol().upper() in {"N", "O", "S", "P"}
                )
                props[lig_idx]["ring"] = int(atom.IsInRing())
                props[lig_idx]["aromatic"] = int(atom.GetIsAromatic())
            except Exception:
                continue

    # Anionic groups.  A sulfate ester is a sulfur with three or more oxygen
    # neighbours and a phosphate ester is a phosphorus with three or more.
    # Their terminal oxygens (bound to S/P but not to carbon) are deprotonated
    # at physiological pH: they get the anionic role and an explicit hydrogen
    # count of zero, because RDKit otherwise infers an implicit H on them and
    # makes them look like neutral hydroxyls.
    for i, atom in enumerate(ligand):
        element = atom[0].upper()
        neighbours = adj[i]
        n_oxygen = sum(1 for j in neighbours if ligand[j][0].upper() == "O")
        if element == "S" and n_oxygen >= 3:
            props[i]["sulfate"] = 1
        elif element == "P" and n_oxygen >= 3:
            props[i]["phosphate"] = 1
        elif element == "O" and neighbours:
            neighbour_elements = {ligand[j][0].upper() for j in neighbours}
            if neighbour_elements & {"S", "P"} and "C" not in neighbour_elements:
                props[i]["anionic_o"] = 1
                props[i]["hcount"] = 0

    # Geometric fallback.  This is intentionally preferred over RDKit
    # DetermineBonds here: it is much faster on multi-residue glycan PDBs and
    # is sufficient for the local chemistry flags used by the model.
    coords = np.array([atom[1] for atom in ligand], dtype=np.float32)
    for i, atom in enumerate(ligand):
        element = atom[0].upper()
        bond_lengths = [
            float(np.linalg.norm(coords[i] - coords[j])) for j in adj[i]
        ]
        short_polar = any(
            distance <= 1.35
            and ligand[j][0].upper() in {"O", "N"}
            for j, distance in zip(adj[i], bond_lengths)
        )
        if element == "C":
            oxygen_dists = [
                float(np.linalg.norm(coords[i] - coords[j]))
                for j in adj[i]
                if ligand[j][0].upper() == "O"
            ]
            if any(distance <= 1.35 for distance in oxygen_dists):
                props[i]["carbonyl"] = 1
            oxygen_neighbors = [
                j for j in adj[i] if ligand[j][0].upper() == "O"
            ]
            if (
                len(oxygen_dists) >= 2
                and all(distance <= 1.45 for distance in oxygen_dists)
                and not props[i]["ring"]
                and not any(props[j]["ring"] for j in oxygen_neighbors)
            ):
                props[i]["carboxylate"] = 1
            # Hybridization from bond lengths.  Triple bonds are the only
            # legitimate SP case; a two-coordinate carbon is normally an sp3
            # CH2 (e.g. the exocyclic C6 of a hexopyranose), which an earlier
            # "degree <= 2 -> SP" rule mislabelled.
            # Only a C/N neighbour can signal a genuine triple bond; C=O sits
            # at ~1.22 A and must not be read as one.  A triple bond also
            # leaves the atom at most two-coordinate, which keeps malformed
            # or tightly packed ligands from being flagged as all-SP.
            triple = props[i]["degree"] <= 2 and any(
                distance <= 1.22 and ligand[j][0].upper() in {"C", "N"}
                for j, distance in zip(adj[i], bond_lengths)
            )
            double = any(
                1.25
                < distance
                <= _DOUBLE_BOND_MAX.get(ligand[j][0].upper(), 0.0)
                for j, distance in zip(adj[i], bond_lengths)
            )
            if triple:
                props[i]["hybridization"] = "SP"
            elif (
                double
                or short_polar
                or props[i]["carbonyl"]
                or props[i]["carboxylate"]
                or props[i]["aromatic"]
            ):
                props[i]["hybridization"] = "SP2"
            else:
                props[i]["hybridization"] = "SP3"
        elif element in {"N", "O"}:
            props[i]["hybridization"] = (
                "SP2" if (short_polar or props[i]["aromatic"]) else "SP3"
            )
        else:
            props[i]["hybridization"] = "OTHER"

    # Carbonyl oxygens.  RDKit reads the PDB single bonds as-is and then infers
    # one implicit hydrogen on every singly-bonded oxygen, which turns a C=O
    # (and both arms of a carboxylate) into a hydroxyl.  The C-O distance is
    # the reliable signal here, so the hydrogen count is cleared on any oxygen
    # held by a short bond to a carbon already flagged as a carbonyl or a
    # carboxylate.  Runs as a second pass because the flag lives on the
    # neighbouring carbon, which the loop above may not have reached yet.
    for i, atom in enumerate(ligand):
        if atom[0].upper() != "O":
            continue
        for j in adj[i]:
            if ligand[j][0].upper() != "C":
                continue
            if not (props[j]["carbonyl"] or props[j]["carboxylate"]):
                continue
            if float(np.linalg.norm(coords[i] - coords[j])) <= 1.35:
                props[i]["hcount"] = 0
                break
    return props


def protein_features(atoms):
    """Local protein-atom chemistry, without protein identity or size."""
    n = len(atoms)
    feats = np.zeros((n, N_PROTEIN_FEATURES), dtype=np.float32)
    group_index = {name: i for i, name in enumerate(PROTEIN_GROUP_NAMES)}
    element_index = {name: i for i, name in enumerate(PROTEIN_ELEMENT_NAMES)}
    for row, atom in enumerate(atoms):
        if len(atom) >= 5:
            element, aa_idx, backbone, _coord, role = atom[:5]
        else:
            element, aa_idx, backbone, _coord = atom[:4]
            # Role "other" cannot form a semantic contact, so such an atom never
            # reaches the minimal interface; leave the role block all-zero
            # rather than referring to a channel that no longer exists.
            role = -1
        element = str(element).upper()
        col = 0
        element_col = element_index.get(element)
        if element_col is not None:
            feats[row, col + element_col] = 1.0
        col += len(PROTEIN_ELEMENT_NAMES)
        if int(aa_idx) < len(AA3):
            group = AA_GROUP_BY_RESIDUE.get(AA3[int(aa_idx)], "other")
        else:
            group = "other"
        group_col = group_index.get(group)
        if group_col is not None:
            feats[row, col + group_col] = 1.0
        col += len(PROTEIN_GROUP_NAMES)
        feats[row, col] = float(bool(backbone))
        col += 1
        role_idx = int(role)
        if 0 <= role_idx < len(PROTEIN_ROLE_NAMES):
            feats[row, col + role_idx] = 1.0
    return torch.from_numpy(feats)


def ligand_features(atoms, ligand_lines):
    """Local sugar-atom chemistry, without sugar identity or size."""
    n = len(atoms)
    feats = np.zeros((n, N_LIGAND_FEATURES), dtype=np.float32)
    props = _ligand_atom_properties(atoms, ligand_lines)
    element_index = {name: i for i, name in enumerate(LIGAND_ELEMENT_NAMES)}
    hybrid_index = {
        name: i for i, name in enumerate(LIGAND_HYBRIDIZATION_NAMES)
    }
    for row, atom in enumerate(atoms):
        element = str(atom[0]).upper()
        atom_name = str(atom[2]) if len(atom) > 2 else ""
        resname = str(atom[3]) if len(atom) > 3 else ""
        role = int(_ligand_role(atom_name, element, resname))
        prop = props[row]
        if prop["anionic_o"]:
            # Encoding only: the contact taxonomy still treats these oxygens as
            # polar, so graph topology is unchanged.
            role = LIG_ROLE_ANIONIC_O
        col = 0
        feats[row, col + element_index.get(element, element_index["OTHER"])] = 1.0
        col += len(LIGAND_ELEMENT_NAMES)
        feats[row, col + min(max(role, 0), len(LIGAND_ROLE_NAMES) - 1)] = 1.0
        col += len(LIGAND_ROLE_NAMES)
        feats[row, col + hybrid_index.get(prop["hybridization"], hybrid_index["OTHER"])] = 1.0
        col += len(LIGAND_HYBRIDIZATION_NAMES)
        feats[row, col + _capped_index(prop["degree"], len(LIGAND_DEGREE_NAMES))] = 1.0
        col += len(LIGAND_DEGREE_NAMES)
        feats[row, col + _capped_index(prop["hcount"], len(LIGAND_HCOUNT_NAMES))] = 1.0
        col += len(LIGAND_HCOUNT_NAMES)
        feats[row, col + _capped_index(prop["hetero"], len(LIGAND_HETERO_NAMES))] = 1.0
        col += len(LIGAND_HETERO_NAMES)
        feats[row, col] = float(prop["ring"])
        feats[row, col + 1] = float(prop["carbonyl"])
        feats[row, col + 2] = float(prop["carboxylate"])
        feats[row, col + 3] = float(prop["aromatic"])
        feats[row, col + LIG_FLAG_INDEX["lig_sulfate"]] = float(prop["sulfate"])
        feats[row, col + LIG_FLAG_INDEX["lig_phosphate"]] = float(prop["phosphate"])
    return torch.from_numpy(feats)


def gaussian_expansion(dist, cutoff=EDGE_DIST_CUTOFF, num_gaussians=EDGE_DIST_DIM):
    centers = torch.linspace(0.0, cutoff, num_gaussians)
    sigma = cutoff / num_gaussians
    return torch.exp(-((dist[:, None] - centers[None, :]) ** 2) / (2 * sigma ** 2))


def _bond_onehot(cls, num_classes=5):
    """One-hot a ligand bond class; cross edges deliberately return zeros."""
    v = torch.zeros(num_classes)
    cls = int(cls)
    if 0 <= cls < num_classes:
        v[cls] = 1.0
    return v


def ligand_bonds(ligand, ligand_lines):
    """Return real ligand chemical bonds as (i, j, class) in our atom order."""
    heavy_idx = [
        i for i, atom in enumerate(ligand) if atom[0] != "H"
    ]
    if not heavy_idx:
        return []
    heavy_coords = np.array([ligand[i][1] for i in heavy_idx], dtype=np.float32)
    block = "\n".join(ligand_lines)
    mol = None
    if block:
        try:
            mol = Chem.MolFromPDBBlock(block, sanitize=False, removeHs=False)
        except Exception:
            mol = None
    if mol is None:
        return []
    conf = mol.GetConformer()
    rd_heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    if len(rd_heavy) != len(heavy_idx):
        return []
    mapping = {}
    for ri in rd_heavy:
        pos = conf.GetAtomPosition(ri)
        d = np.linalg.norm(
            heavy_coords - np.array([pos.x, pos.y, pos.z], dtype=np.float32), axis=1
        )
        j = int(np.argmin(d))
        if d[j] > 0.01:
            return []
        mapping[ri] = heavy_idx[j]

    bonds = []
    for bond in mol.GetBonds():
        i = mapping.get(bond.GetBeginAtomIdx())
        j = mapping.get(bond.GetEndAtomIdx())
        if i is None or j is None:
            continue
        t = int(bond.GetBondType())
        if t == 1:
            cls = 0
        elif t == 2:
            cls = 1
        elif t == 3:
            cls = 2
        elif t == 4:
            cls = 3
        else:
            cls = 4
        bonds.append((i, j, cls))
    return bonds


def _angle(a, b, c):
    v1 = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    v2 = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos))


def _dihedral(a, b, c, d):
    p0 = np.asarray(a, dtype=np.float64)
    p1 = np.asarray(b, dtype=np.float64)
    p2 = np.asarray(c, dtype=np.float64)
    p3 = np.asarray(d, dtype=np.float64)
    b0 = p1 - p0
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.linalg.norm(b1)
    if n1 < 1e-6:
        return 0.0
    b1 /= n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.arctan2(y, x))


def edge_orientation_features(pos, edge_index):
    """Per-edge local angles and torsion (sin/cos encoded, 6 dims)."""
    pos = np.asarray(pos, dtype=np.float64)
    e = edge_index.shape[1]
    out = np.zeros((e, 6), dtype=np.float32)
    for k in range(e):
        u = int(edge_index[0, k])
        v = int(edge_index[1, k])
        du = np.linalg.norm(pos - pos[u], axis=1)
        du[u] = np.inf
        du[v] = np.inf
        a = int(np.argmin(du))
        dv = np.linalg.norm(pos - pos[v], axis=1)
        dv[u] = np.inf
        dv[v] = np.inf
        b = int(np.argmin(dv))
        ang1 = _angle(pos[a], pos[u], pos[v])
        ang2 = _angle(pos[u], pos[v], pos[b])
        tor = _dihedral(pos[a], pos[u], pos[v], pos[b])
        out[k] = [
            np.sin(ang1), np.cos(ang1),
            np.sin(ang2), np.cos(ang2),
            np.sin(tor), np.cos(tor),
        ]
    return torch.tensor(out)


def _ligand_mol(ligand, ligand_lines):
    heavy_idx = [
        i for i, atom in enumerate(ligand) if atom[0] != "H"
    ]
    if not heavy_idx:
        return None, [], {}
    heavy_coords = np.array([ligand[i][1] for i in heavy_idx], dtype=np.float32)
    mol = None
    if ligand_lines:
        try:
            mol = Chem.MolFromPDBBlock("\n".join(ligand_lines), sanitize=False, removeHs=False)
        except Exception:
            mol = None
    if mol is None:
        return None, heavy_idx, {}
    conf = mol.GetConformer()
    rd_heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    if len(rd_heavy) != len(heavy_idx):
        return None, heavy_idx, {}
    mapping = {}
    for ri in rd_heavy:
        p = conf.GetAtomPosition(ri)
        d = np.linalg.norm(
            heavy_coords - np.array([p.x, p.y, p.z], dtype=np.float32), axis=1
        )
        j = int(np.argmin(d))
        if d[j] > 0.01:
            return None, heavy_idx, {}
        mapping[ri] = heavy_idx[j]
    return mol, heavy_idx, mapping


def glycosidic_torsions(ligand, ligand_lines):
    """Best-effort phi/psi for glycosidic bonds; returns {(i,j): (sinp,cosp,sinpsi,cospsi)}."""
    mol, heavy_idx, mapping = _ligand_mol(ligand, ligand_lines)
    if mol is None:
        return {}
    try:
        rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    except Exception:
        return {}
    if not rings:
        return {}
    conf = mol.GetConformer()

    def xyz(ri):
        p = conf.GetAtomPosition(ri)
        return np.array([p.x, p.y, p.z], dtype=np.float64)

    out = {}
    for bond in mol.GetBonds():
        ri = bond.GetBeginAtomIdx()
        rj = bond.GetEndAtomIdx()
        if ri not in mapping or rj not in mapping:
            continue
        ring_i = [r for r in rings if ri in r]
        ring_j = [r for r in rings if rj in r]
        if not ring_i or not ring_j or ring_i[0] == ring_j[0]:
            continue
        ring_i = ring_i[0]
        ring_j = ring_j[0]
        # identify anomeric C1: ring carbon with a ring oxygen neighbor
        def is_c1(idx, ring):
            atom = mol.GetAtomWithIdx(idx)
            if atom.GetAtomicNum() != 6:
                return False
            return any(n.GetIdx() in ring and n.GetAtomicNum() == 8 for n in atom.GetNeighbors())

        if is_c1(ri, ring_i):
            c1, ogly, ring_other = ri, rj, ring_j
        elif is_c1(rj, ring_j):
            c1, ogly, ring_other = rj, ri, ring_i
        else:
            continue
        c1_atom = mol.GetAtomWithIdx(c1)
        o5 = next(
            (n.GetIdx() for n in c1_atom.GetNeighbors()
             if n.GetIdx() in (ring_i if c1 in ring_i else ring_j) and n.GetAtomicNum() == 8),
            None,
        )
        if o5 is None:
            continue
        # acceptor carbon in the other ring, neighbor of the glycosidic atom
        ogly_atom = mol.GetAtomWithIdx(ogly)
        cx = next(
            (n.GetIdx() for n in ogly_atom.GetNeighbors()
             if n.GetIdx() in ring_other),
            None,
        )
        if cx is None:
            continue
        cprev = next(
            (n.GetIdx() for n in mol.GetAtomWithIdx(cx).GetNeighbors()
             if n.GetIdx() in ring_other and n.GetIdx() != ogly),
            None,
        )
        if cprev is None:
            continue
        phi = _dihedral(xyz(o5), xyz(c1), xyz(ogly), xyz(cx))
        psi = _dihedral(xyz(c1), xyz(ogly), xyz(cx), xyz(cprev))
        vals = (np.sin(phi), np.cos(phi), np.sin(psi), np.cos(psi))
        i, j = mapping[ri], mapping[rj]
        out[(i, j)] = vals
        out[(j, i)] = vals
    return out


def ligand_fragments(ligand, ligand_lines):
    """Assign ligand atoms to fragment ids (rings + per-atom fallback)."""
    n = len(ligand)
    frag = np.full(n, -1, dtype=np.int64)
    mol, heavy_idx, mapping = _ligand_mol(ligand, ligand_lines)
    if mol is None:
        frag[:] = 0
        return torch.from_numpy(frag)
    try:
        rings = mol.GetRingInfo().AtomRings()
    except Exception:
        rings = []
    next_id = 0
    for ring in rings:
        for ri in ring:
            if ri in mapping:
                frag[mapping[ri]] = next_id
        next_id += 1
    for i in range(n):
        if frag[i] < 0:
            frag[i] = next_id
            next_id += 1
    return torch.from_numpy(frag)


# Semantic-contact definition, kept in one place so the graph builder, the
# interface selector and the shortcut analysis cannot drift apart.
# Covalent bond lengths used to infer bond order when the PDB carries no
# reliable CONECT/bond-order information.  Single C-O (~1.43 A) and single
# C-C (~1.53 A) must stay outside their double-bond windows, otherwise every
# ring carbon of a pyranose is mislabelled as sp2.
_DOUBLE_BOND_MAX = {"C": 1.40, "N": 1.35, "O": 1.32}

# The contact taxonomy is resolved from role *names*.  Appending "anionic_O" to
# LIGAND_ROLE_NAMES shifted the trailing indices, so the literal sets this
# replaces would have silently retired a contact type the next time the schema
# grew.  ``_ligand_role``/``_protein_role`` never emit the appended names, so
# these sets describe exactly the same contacts as before.
_POLAR_PROTEIN_ROLE_NAMES = (
    "main_NH", "main_CO", "hydroxyl_O", "carboxyl_O", "amide_N", "cationic_N",
)
POLAR_PROTEIN_ROLES = frozenset(
    PROTEIN_ROLE_NAMES.index(name) for name in _POLAR_PROTEIN_ROLE_NAMES
)
# Sulfate and phosphate oxygens reach the filter as ``hydroxyl_O`` (the
# name-based classifier does not deprotonate them), so ``anionic_O`` is listed
# for completeness rather than because the filter currently emits it.
_POLAR_LIGAND_ROLE_NAMES = (
    "ring_O_or_N", "hydroxyl_O", "amide_N", "carbonyl_O", "anionic_O",
)
POLAR_LIGAND_ROLES = frozenset(
    LIGAND_ROLE_NAMES.index(name) for name in _POLAR_LIGAND_ROLE_NAMES
)
POLAR_DIST_MIN = 2.4
POLAR_DIST_MAX = 3.5
CHPI_PROTEIN_ROLE = PROTEIN_ROLE_NAMES.index("aromatic_C")
_CHPI_LIGAND_ROLE_NAMES = ("ring_C", "anomeric_C", "exocyclic_C")
CHPI_LIGAND_ROLES = frozenset(
    LIGAND_ROLE_NAMES.index(name) for name in _CHPI_LIGAND_ROLE_NAMES
)
CHPI_DIST_MIN = 3.0
CHPI_DIST_MAX = 4.2
SEMANTIC_MAX_DIST = max(POLAR_DIST_MAX, CHPI_DIST_MAX)

# np.isin needs concrete sequences; a set would be coerced to a 0-d object
# array and silently match nothing.
_POLAR_PROTEIN_LIST = sorted(POLAR_PROTEIN_ROLES)
_POLAR_LIGAND_LIST = sorted(POLAR_LIGAND_ROLES)
_CHPI_LIGAND_LIST = sorted(CHPI_LIGAND_ROLES)

# The KD-tree query is widened a hair past the true cutoff: the cached
# geometry is float32 while the tree works in float64, and pairs that sit
# exactly on a cutoff must not be decided by that rounding difference.
_KD_QUERY_SLACK = 1e-3


def _is_semantic(protein_role, ligand_role, dist):
    polar_ok = (
        protein_role in POLAR_PROTEIN_ROLES
        and ligand_role in POLAR_LIGAND_ROLES
        and POLAR_DIST_MIN <= dist <= POLAR_DIST_MAX
    )
    chpi_ok = (
        protein_role == CHPI_PROTEIN_ROLE
        and ligand_role in CHPI_LIGAND_ROLES
        and CHPI_DIST_MIN <= dist <= CHPI_DIST_MAX
    )
    return polar_ok or chpi_ok


def _semantic_pair_mask(protein_n, ligand_n, prot_roles, lig_roles, dist):
    """Vectorised ``_is_semantic`` over a whole array of candidate pairs."""
    if protein_n == 0 or ligand_n == 0 or dist.size == 0:
        return np.zeros(dist.shape, dtype=bool)
    polar = (
        np.isin(prot_roles, _POLAR_PROTEIN_LIST)
        & np.isin(lig_roles, _POLAR_LIGAND_LIST)
        & (dist >= POLAR_DIST_MIN)
        & (dist <= POLAR_DIST_MAX)
    )
    chpi = (
        (prot_roles == CHPI_PROTEIN_ROLE)
        & np.isin(lig_roles, _CHPI_LIGAND_LIST)
        & (dist >= CHPI_DIST_MIN)
        & (dist <= CHPI_DIST_MAX)
    )
    return polar | chpi


def _semantic_neighbour_pairs(pro_coords, lig_coords):
    """All (protein, ligand) atom pairs that could possibly be semantic.

    A KD-tree keeps this near-linear in the number of protein atoms; the
    earlier double loop was O(n_protein * n_ligand) and dominated cache
    rebuild time on large complexes.
    """
    if len(pro_coords) == 0 or len(lig_coords) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0, dtype=np.float32)
    prot_tree = cKDTree(pro_coords)
    lig_tree = cKDTree(lig_coords)
    sparse = prot_tree.sparse_distance_matrix(
        lig_tree, SEMANTIC_MAX_DIST + _KD_QUERY_SLACK, output_type="coo_matrix"
    )
    if sparse.nnz == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0, dtype=np.float32)
    pi = np.asarray(sparse.row, dtype=np.int64)
    li = np.asarray(sparse.col, dtype=np.int64)
    # Recompute in the cache's float32 arithmetic so boundary decisions match
    # the per-pair code path exactly.
    dist = np.linalg.norm(
        pro_coords[pi].astype(np.float32) - lig_coords[li].astype(np.float32),
        axis=1,
    ).astype(np.float64)
    return pi, li, dist


def semantic_protein_mask(pro_coords, prot_roles, lig_coords, lig_roles):
    """Boolean mask of protein atoms making >=1 semantic contact."""
    pi, li, dist = _semantic_neighbour_pairs(pro_coords, lig_coords)
    keep = np.zeros(len(pro_coords), dtype=bool)
    if pi.size == 0:
        return keep
    ok = _semantic_pair_mask(
        len(pro_coords),
        len(lig_coords),
        prot_roles[pi],
        lig_roles[li],
        dist,
    )
    if np.any(ok):
        keep[np.unique(pi[ok])] = True
    return keep


def select_interface_atoms(protein, ligand):
    """Select the minimal protein interface.

    Returns ``(pocket, keep, ligand_roles, protein_roles, prot_coords,
    lig_coords)`` or ``None`` when no semantic contact exists.
    """
    protein_heavy = [
        atom for atom in protein if atom[0] != "H"
    ]
    if not protein_heavy or not ligand:
        return None
    pro_coords = np.array([atom[3] for atom in protein_heavy], dtype=np.float32)
    lig_coords = np.array([atom[1] for atom in ligand], dtype=np.float32)
    lig_roles = np.array([
        _ligand_role(atom[2], atom[0], atom[3]) for atom in ligand
    ], dtype=np.int64)
    prot_roles_all = np.array(
        [atom[4] for atom in protein_heavy], dtype=np.int64
    )

    mask = semantic_protein_mask(
        pro_coords, prot_roles_all, lig_coords, lig_roles
    )
    keep = np.flatnonzero(mask).tolist()
    if not keep:
        return None
    pocket = [protein_heavy[i] for i in keep]
    return pocket, keep, lig_roles, prot_roles_all, pro_coords, lig_coords


def build_node_features(path: Path, cofactor_resnames=None):
    """Build only protein/ligand node features for an existing graph cache."""
    protein, ligand, ligand_lines = parse_complex(
        path, cofactor_resnames=cofactor_resnames
    )
    if not protein or not ligand:
        return None
    selected = select_interface_atoms(protein, ligand)
    if selected is None:
        return None
    pocket, _keep, _lig_roles, _prot_roles, _pcoords, _lcoords = selected
    return (
        protein_features(pocket),
        ligand_features(ligand, ligand_lines),
        len(pocket),
        len(ligand),
    )


def build_graph(
    path: Path,
    cutoff: float = EDGE_DIST_CUTOFF,
    num_gaussians: int = EDGE_DIST_DIM,
    interface_only: bool = True,
    cross_cutoff: float = 4.5,
    sugar_cutoff: float = 4.5,
    min_dist: float = 1.2,
    cofactor_resnames=None,
):
    protein, ligand, ligand_lines = parse_complex(
        path, cofactor_resnames=cofactor_resnames
    )
    if not protein or not ligand:
        return None

    selected = select_interface_atoms(protein, ligand)
    if selected is None:
        return None
    pocket, keep, lig_roles, prot_roles_all, pro_coords, lig_coords = selected

    lig_x = ligand_features(ligand, ligand_lines)
    prot_x = protein_features(pocket)
    n_lig = len(ligand)
    n_pro = len(pocket)
    prot_roles = prot_roles_all[keep]
    pocket_coords = np.array([atom[3] for atom in pocket], dtype=np.float32)

    bonds = ligand_bonds(ligand, ligand_lines)

    # Cross edges are exactly the semantic contacts, so reuse the KD-tree
    # candidate pairs instead of scanning every ligand/pocket atom pair.
    pi_all, li_all, pair_dist = _semantic_neighbour_pairs(
        pocket_coords, lig_coords
    )
    semantic = _semantic_pair_mask(
        n_pro, n_lig, prot_roles[pi_all], lig_roles[li_all], pair_dist
    )
    semantic &= (pair_dist >= min_dist) & (pair_dist <= cross_cutoff)
    pi_keep = pi_all[semantic]
    li_keep = li_all[semantic]
    edges = set()
    for li, pi in zip(li_keep.tolist(), pi_keep.tolist()):
        edges.add((li, n_lig + pi))
        edges.add((n_lig + pi, li))

    if edges:
        knn_index = torch.tensor(sorted(edges), dtype=torch.long).t().contiguous()
    else:
        knn_index = torch.zeros((2, 0), dtype=torch.long)

    if bonds:
        bond_edges = []
        bond_classes = []
        for i, j, cls in bonds:
            bond_edges.append((i, j))
            bond_edges.append((j, i))
            bond_classes.extend([cls, cls])
        bond_index = torch.tensor(bond_edges, dtype=torch.long).t().contiguous()
        edge_index = torch.cat([knn_index, bond_index], dim=1)
        bond_cls = torch.tensor(bond_classes, dtype=torch.long)
        knn_cls = torch.full((knn_index.size(1),), 5, dtype=torch.long)
        edge_cls = torch.cat([knn_cls, bond_cls], dim=0)
    else:
        edge_index = knn_index
        edge_cls = torch.full((knn_index.size(1),), 5, dtype=torch.long)

    pos = torch.tensor(np.concatenate([lig_coords, pocket_coords], axis=0))
    dist = torch.norm(pos[edge_index[0]] - pos[edge_index[1]], dim=-1)
    dist_feat = gaussian_expansion(dist, cutoff=cutoff, num_gaussians=num_gaussians)
    bond_feat = torch.stack([_bond_onehot(int(c)) for c in edge_cls], dim=0)
    cross_onehot = np.zeros((edge_index.size(1), 2), dtype=np.float32)
    src_np = edge_index[0].numpy()
    dst_np = edge_index[1].numpy()
    for k in range(edge_index.size(1)):
        i, j = int(src_np[k]), int(dst_np[k])
        if i < n_lig and j >= n_lig:
            lig_role = int(lig_roles[i])
            prot_role = int(prot_roles[j - n_lig])
        elif j < n_lig and i >= n_lig:
            lig_role = int(lig_roles[j])
            prot_role = int(prot_roles[i - n_lig])
        else:
            continue
        if prot_role in {0, 1, 2, 3, 4, 5} and lig_role in {1, 3, 5, 6}:
            cross_onehot[k, 0] = 1.0
        elif prot_role == 6 and lig_role in {0, 2, 4}:
            cross_onehot[k, 1] = 1.0
    pos_np = np.concatenate([lig_coords, pocket_coords], axis=0)
    orient_feat = edge_orientation_features(pos_np, edge_index.numpy())
    torsions = glycosidic_torsions(ligand, ligand_lines)
    e = edge_index.size(1)
    phi_psi = np.zeros((e, 4), dtype=np.float32)
    for k in range(e):
        key = (int(edge_index[0, k]), int(edge_index[1, k]))
        if key in torsions:
            phi_psi[k] = torsions[key]
    edge_attr = torch.cat(
        [
            bond_feat,
            dist_feat,
            torch.tensor(cross_onehot),
            orient_feat,
            torch.tensor(phi_psi),
        ],
        dim=-1,
    )

    prot_x_full = torch.cat(
        [torch.zeros(n_lig, prot_x.size(1)), prot_x], dim=0
    )
    lig_x_full = torch.cat(
        [lig_x, torch.zeros(n_pro, lig_x.size(1))], dim=0
    )
    protein_mask = torch.cat(
        [torch.zeros(n_lig), torch.ones(n_pro)], dim=0
    )
    ligand_mask = torch.cat(
        [torch.ones(n_lig), torch.zeros(n_pro)], dim=0
    )
    lig_frag = ligand_fragments(ligand, ligand_lines)
    fragment_index = torch.cat(
        [lig_frag, torch.full((n_pro,), -1, dtype=torch.long)], dim=0
    )

    data = Data(
        x_protein=prot_x_full,
        x_ligand=lig_x_full,
        protein_mask=protein_mask,
        ligand_mask=ligand_mask,
        edge_index=edge_index,
        edge_attr=edge_attr,
        fragment_index=fragment_index,
        pos=pos,
    )
    data.num_nodes = n_lig + n_pro
    return data
