"""Feature schema for the MIEN pose-ranking interface graph.

The layout matches the compact MIEN interface graph: 17 protein features,
40 ligand features, and 33 edge features.  It deliberately has no coordinate
or reference-pose shortcut channels.
"""

from __future__ import annotations

PROTEIN_ELEMENTS = ["C", "N", "O"]
PROTEIN_ELEMENT_NAMES = list(PROTEIN_ELEMENTS)
PROTEIN_GROUP_NAMES = [
    "hydrophobic",
    "aromatic",
    "polar",
    "positive",
    "negative",
    "gly_pro_cys",
]
PROTEIN_ROLE_NAMES = [
    "main_NH",
    "main_CO",
    "hydroxyl_O",
    "carboxyl_O",
    "amide_N",
    "cationic_N",
    "aromatic_C",
]

LIGAND_ELEMENT_NAMES = ["C", "N", "O", "P", "S", "OTHER"]
LIGAND_ROLE_NAMES = [
    "ring_C",
    "ring_O_or_N",
    "anomeric_C",
    "hydroxyl_O",
    "exocyclic_C",
    "amide_N",
    "carbonyl_O",
    "other_hetero",
    "anionic_O",
    "other",
]
LIGAND_HYBRIDIZATION_NAMES = ["SP", "SP2", "SP3", "OTHER"]
LIGAND_DEGREE_NAMES = ["0", "1", "2", "3", "4+"]
LIGAND_HCOUNT_NAMES = ["0", "1", "2", "3", "4+"]
LIGAND_HETERO_NAMES = ["0", "1", "2", "3+"]
LIGAND_FLAG_NAMES = [
    "lig_ring",
    "lig_carbonyl",
    "lig_carboxylate",
    "lig_aromatic",
    "lig_sulfate",
    "lig_phosphate",
]

PROTEIN_NODE_FEATURE_NAMES = [
    *[f"prot_elem_{x}" for x in PROTEIN_ELEMENT_NAMES],
    *[f"prot_group_{x}" for x in PROTEIN_GROUP_NAMES],
    "prot_backbone",
    *[f"prot_role_{x}" for x in PROTEIN_ROLE_NAMES],
]
LIGAND_NODE_FEATURE_NAMES = [
    *[f"lig_elem_{x}" for x in LIGAND_ELEMENT_NAMES],
    *[f"lig_role_{x}" for x in LIGAND_ROLE_NAMES],
    *[f"lig_hyb_{x}" for x in LIGAND_HYBRIDIZATION_NAMES],
    *[f"lig_deg_{x}" for x in LIGAND_DEGREE_NAMES],
    *[f"lig_hcount_{x}" for x in LIGAND_HCOUNT_NAMES],
    *[f"lig_hetero_{x}" for x in LIGAND_HETERO_NAMES],
    *LIGAND_FLAG_NAMES,
]

N_PROTEIN_FEATURES = len(PROTEIN_NODE_FEATURE_NAMES)
N_LIGAND_FEATURES = len(LIGAND_NODE_FEATURE_NAMES)

EDGE_BOND_NAMES = [
    "bond_single",
    "bond_double",
    "bond_triple",
    "bond_aromatic",
    "bond_other",
]
EDGE_DIST_CUTOFF = 5.0
EDGE_DIST_DIM = 16
EDGE_DIST_NAMES = [f"dist_{i}" for i in range(EDGE_DIST_DIM)]
EDGE_CROSS_NAMES = ["cross_polar", "cross_chpi"]
EDGE_ORIENT_NAMES = [f"orient_{i}" for i in range(6)]
EDGE_TORSION_NAMES = ["phi_sin", "phi_cos", "psi_sin", "psi_cos"]
EDGE_FEATURE_NAMES = (
    EDGE_BOND_NAMES
    + EDGE_DIST_NAMES
    + EDGE_CROSS_NAMES
    + EDGE_ORIENT_NAMES
    + EDGE_TORSION_NAMES
)
EDGE_DIM = len(EDGE_FEATURE_NAMES)
GRAPH_CACHE_VERSION = 2

assert N_PROTEIN_FEATURES == 17
assert N_LIGAND_FEATURES == 40
assert EDGE_DIM == 33
