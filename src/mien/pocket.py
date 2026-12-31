"""A shared, candidate-defined receptor graph for one docking pool."""

from collections import defaultdict

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Batch, Data

from .topology import AA3, BACKBONE_NAMES

POCKET_RADIUS = 8.0
RESIDUE_RADIUS = 9.0
POCKET_DIM = len(AA3) + 3  # 20 amino acids, unknown, CA present, side chain present
POCKET_SCHEMA = 'candidate_union_8A_ca9_v1'


def build_pocket(atoms, poses):
    """Select complete residues within 8 A of any candidate, without pool labels."""
    xyz = np.asarray(poses, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or not xyz.size or not np.isfinite(xyz).all():
        raise ValueError('A pocket requires finite non-reference candidate coordinates')
    receptor = np.asarray([a.coord for a in atoms], dtype=np.float64)
    # Query each protein atom once; the union ignores both order and duplicates.
    distances, _ = cKDTree(xyz.reshape(-1, 3)).query(receptor, distance_upper_bound=POCKET_RADIUS)
    selected = {atoms[i].residue_id for i in np.flatnonzero(np.isfinite(distances))}
    residues = defaultdict(list)
    for a in atoms:
        if a.residue_id in selected:
            residues[a.residue_id].append(a)
    if not residues:
        raise ValueError('No protein residues within the candidate pocket')
    x = np.zeros((len(residues), POCKET_DIM), dtype=np.float32)
    ca = np.empty((len(residues), 3), dtype=np.float32)
    side = np.empty_like(ca)
    for i, group in enumerate(residues.values()):
        anchor = next((a.coord for a in group if a.name == 'CA'), None)
        branch = [a.coord for a in group if a.name not in BACKBONE_NAMES and a.name != 'OXT']
        ca[i] = anchor if anchor is not None else np.mean([a.coord for a in group], axis=0)
        side[i] = np.mean(branch, axis=0) if branch else ca[i]
        x[i, group[0].aa_idx] = 1
        x[i, -2:] = (anchor is not None, bool(branch))
    pairs = cKDTree(ca).query_pairs(RESIDUE_RADIUS, output_type='ndarray')
    edges = np.concatenate((pairs, pairs[:, ::-1]), axis=0).T.copy()
    return Data(x=torch.from_numpy(x), pos=torch.from_numpy(ca), side=torch.from_numpy(side),
                edge_index=torch.from_numpy(edges).long(), num_nodes=len(ca))


def synthetic_pocket(atoms, pack):
    graphs, rows = pack['graphs'], pack['rows']
    if len(graphs) != len(rows) or not rows or rows[0]['origin'] != 'reference':
        raise ValueError('Expected a reference-first synthetic event')
    poses = []
    for i, (g, row) in enumerate(zip(graphs, rows)):
        if (g.candidate_id != row['candidate_id'] or int(row['candidate_index']) != i
                or (row['origin'] == 'reference') != (i == 0)):
            raise ValueError('Invalid candidate ordering or reference identity')
        if i:
            poses.append(g.pos[g.ligand_mask].numpy())
    return build_pocket(atoms, poses)


def bind_pockets(batch, pockets, sizes):
    """Encode each pocket once, even when an event contains many pose graphs."""
    if len(pockets) != len(sizes) or sum(sizes) != batch.num_graphs:
        raise ValueError('Inconsistent pocket-to-pose counts')
    batch.pockets = Batch.from_data_list(pockets)
    batch.pose_event = torch.arange(len(sizes)).repeat_interleave(torch.tensor(sizes))
    return batch
