from __future__ import annotations

"""Shared node/edge feature schema.

Keeping the schema in one module avoids the model, graph builder, cache
migration and analysis scripts silently drifting apart when feature dimensions
change.

The v2 layout removes only channels that were unreachable under the current
minimal-interface builder, channels duplicated elsewhere in the same vector,
or the constant channels whose role is already performed by the linear-layer
bias.  No new chemistry is introduced in this revision.
"""

# Protein atoms that can actually survive the current semantic-contact filter.
# H is removed before interface selection.  S/SE and metals receive role
# "other", which cannot form a semantic contact, so they never enter the
# minimal interface.  Every role that can appear (backbone N/O, hydroxyl O,
# carboxylate O, amide N, cationic N, aromatic C) is C, N or O -- therefore the
# protein element block needs no catch-all channel.
PROTEIN_ELEMENTS = ["C", "N", "O"]

# Ligand elements with dedicated channels.  H is skipped during parsing and
# metals are routed to the protein branch.  Halogens and unusual elements are
# represented by OTHER rather than by dedicated near-empty channels.
LIGAND_ELEMENTS = ["C", "N", "O", "P", "S"]

# Ligands keep a catch-all because halogenated and otherwise unusual sugars do
# reach the interface.  The protein branch does not need one (see above).
PROTEIN_ELEMENT_NAMES = list(PROTEIN_ELEMENTS)
LIGAND_ELEMENT_NAMES = LIGAND_ELEMENTS + ["OTHER"]

# The "other" residue class is unreachable for the standard ATOM records that
# survive the interface filter, so it is not represented explicitly.
PROTEIN_GROUP_NAMES = [
    "hydrophobic",
    "aromatic",
    "polar",
    "positive",
    "negative",
    "gly_pro_cys",
]

# Only roles 0-6 can form a semantic contact, so only they can appear in a
# minimal-interface graph.  "other_C" (index 7) and "other" (index 8) are
# unreachable there and are not represented.
PROTEIN_ROLE_NAMES = [
    "main_NH",
    "main_CO",
    "hydroxyl_O",
    "carboxyl_O",
    "amide_N",
    "cationic_N",
    "aromatic_C",
]

# ``anionic_O`` marks the deprotonated oxygens of sulfate and phosphate esters
# (terminal O bound to S/P).  It is appended after the contact roles so that no
# contact-role index shifts: the semantic filter reads the name-based role,
# which still reports these oxygens as polar, so graph topology is unchanged
# and only the node encoding becomes charge-aware.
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

# Group flags sit on the central atom of the group (the carboxylate carbon, the
# sulfate sulfur, the phosphate phosphorus), matching ``lig_carboxylate``.
LIGAND_FLAG_NAMES = [
    "lig_ring",
    "lig_carbonyl",
    "lig_carboxylate",
    "lig_aromatic",
    "lig_sulfate",
    "lig_phosphate",
]

LIGAND_HYBRIDIZATION_NAMES = ["SP", "SP2", "SP3", "OTHER"]
LIGAND_DEGREE_NAMES = ["0", "1", "2", "3", "4+"]
LIGAND_HCOUNT_NAMES = ["0", "1", "2", "3", "4+"]
LIGAND_HETERO_NAMES = ["0", "1", "2", "3+"]

# ---------------------------------------------------------------------------
# Node feature layout
# ---------------------------------------------------------------------------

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

PROTEIN_ELEMENT_DIM = len(PROTEIN_ELEMENT_NAMES)
PROTEIN_GROUP_DIM = len(PROTEIN_GROUP_NAMES)
PROTEIN_BACKBONE_DIM = 1
PROTEIN_ROLE_DIM = len(PROTEIN_ROLE_NAMES)

PROTEIN_ELEMENT_OFFSET = 0
PROTEIN_GROUP_OFFSET = PROTEIN_ELEMENT_OFFSET + PROTEIN_ELEMENT_DIM
PROTEIN_BACKBONE_OFFSET = PROTEIN_GROUP_OFFSET + PROTEIN_GROUP_DIM
PROTEIN_ROLE_OFFSET = PROTEIN_BACKBONE_OFFSET + PROTEIN_BACKBONE_DIM

LIGAND_ELEMENT_DIM = len(LIGAND_ELEMENT_NAMES)
LIGAND_ROLE_DIM = len(LIGAND_ROLE_NAMES)
LIGAND_HYBRIDIZATION_DIM = len(LIGAND_HYBRIDIZATION_NAMES)
LIGAND_DEGREE_DIM = len(LIGAND_DEGREE_NAMES)
LIGAND_HCOUNT_DIM = len(LIGAND_HCOUNT_NAMES)
LIGAND_HETERO_DIM = len(LIGAND_HETERO_NAMES)
LIGAND_FLAG_DIM = len(LIGAND_FLAG_NAMES)

LIGAND_ELEMENT_OFFSET = 0
LIGAND_ROLE_OFFSET = LIGAND_ELEMENT_OFFSET + LIGAND_ELEMENT_DIM
LIGAND_HYBRIDIZATION_OFFSET = LIGAND_ROLE_OFFSET + LIGAND_ROLE_DIM
LIGAND_DEGREE_OFFSET = LIGAND_HYBRIDIZATION_OFFSET + LIGAND_HYBRIDIZATION_DIM
LIGAND_HCOUNT_OFFSET = LIGAND_DEGREE_OFFSET + LIGAND_DEGREE_DIM
LIGAND_HETERO_OFFSET = LIGAND_HCOUNT_OFFSET + LIGAND_HCOUNT_DIM
LIGAND_FLAG_OFFSET = LIGAND_HETERO_OFFSET + LIGAND_HETERO_DIM

# ---------------------------------------------------------------------------
# Edge feature layout
# ---------------------------------------------------------------------------

# Five covalent sugar-bond classes.  Cross edges are represented by the
# cross_polar/cross_chpi channels and deliberately have an all-zero bond block;
# the old sixth "cross" one-hot column was redundant with those channels.
EDGE_BOND_NAMES = [
    "bond_single",
    "bond_double",
    "bond_triple",
    "bond_aromatic",
    "bond_other",
]

# The minimal-interface graph has no edge longer than the 4.5 A cross-edge
# cutoff.  Sixteen channels over 0-5 A cover the full support and remove the
# approximately fourteen dead high-distance Gaussian channels.
EDGE_DIST_CUTOFF = 5.0
EDGE_DIST_DIM = 16
EDGE_DIST_NAMES = [f"dist_{i}" for i in range(EDGE_DIST_DIM)]

EDGE_CROSS_NAMES = ["cross_polar", "cross_chpi"]
EDGE_ORIENT_NAMES = [f"orient_{i}" for i in range(6)]
EDGE_TORSION_NAMES = ["phi_sin", "phi_cos", "psi_sin", "psi_cos"]

EDGE_BOND_DIM = len(EDGE_BOND_NAMES)
EDGE_CROSS_DIM = len(EDGE_CROSS_NAMES)
EDGE_ORIENT_DIM = len(EDGE_ORIENT_NAMES)
EDGE_TORSION_DIM = len(EDGE_TORSION_NAMES)

EDGE_BOND_OFFSET = 0
EDGE_DIST_OFFSET = EDGE_BOND_OFFSET + EDGE_BOND_DIM
EDGE_CROSS_OFFSET = EDGE_DIST_OFFSET + EDGE_DIST_DIM
EDGE_ORIENT_OFFSET = EDGE_CROSS_OFFSET + EDGE_CROSS_DIM
EDGE_TORSION_OFFSET = EDGE_ORIENT_OFFSET + EDGE_ORIENT_DIM

EDGE_FEATURE_NAMES = (
    EDGE_BOND_NAMES
    + EDGE_DIST_NAMES
    + EDGE_CROSS_NAMES
    + EDGE_ORIENT_NAMES
    + EDGE_TORSION_NAMES
)
EDGE_DIM = len(EDGE_FEATURE_NAMES)

# ---------------------------------------------------------------------------
# Consistency checks
# ---------------------------------------------------------------------------
# The model, the graph builder, the cache validators and the analysis scripts
# all index these blocks by offset, so a drifting length would silently mix
# blocks.  These assertions run once at import time.

assert len(PROTEIN_NODE_FEATURE_NAMES) == (
    PROTEIN_ELEMENT_DIM
    + PROTEIN_GROUP_DIM
    + PROTEIN_BACKBONE_DIM
    + PROTEIN_ROLE_DIM
)
assert len(LIGAND_NODE_FEATURE_NAMES) == (
    LIGAND_ELEMENT_DIM
    + LIGAND_ROLE_DIM
    + LIGAND_HYBRIDIZATION_DIM
    + LIGAND_DEGREE_DIM
    + LIGAND_HCOUNT_DIM
    + LIGAND_HETERO_DIM
    + LIGAND_FLAG_DIM
)
assert LIGAND_FLAG_OFFSET + LIGAND_FLAG_DIM == len(LIGAND_NODE_FEATURE_NAMES)
assert EDGE_TORSION_OFFSET + EDGE_TORSION_DIM == EDGE_DIM
assert EDGE_DIST_OFFSET + EDGE_DIST_DIM == EDGE_CROSS_OFFSET
assert PROTEIN_ROLE_OFFSET + PROTEIN_ROLE_DIM == len(PROTEIN_NODE_FEATURE_NAMES)
