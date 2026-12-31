"""Pose-local heavy-atom proxies on protein-glycan edges, in both directions."""

from collections import defaultdict

import numpy as np
import torch
from scipy.spatial import cKDTree

from .topology import _vdw


FEATURES = (
    'ring_height_over_5', 'ring_offset_over_5', 'ring_face_cos',
    'inferred_ch_valid', 'ch_to_center_cos',
    'protein_donates', 'glycan_donates',
    'vdw_ratio', 'vdw_overlap_angstrom', 'vdw_surface_match',
)
RINGS = {
    'PHE': ('CG CD1 CE1 CZ CE2 CD2',),
    'TYR': ('CG CD1 CE1 CZ CE2 CD2',),
    'HIS': ('CG ND1 CE1 NE2 CD2',),
    'TRP': ('CG CD1 NE1 CE2 CD2', 'CD2 CE2 CZ2 CH2 CZ3 CE3'),
}


def protein_roles(atom):
    """Possible donor/acceptor roles, not a protonation-state assignment."""
    res, name = atom.resname, atom.name
    if atom.element == 'O':
        return name in {'OG', 'OG1', 'OH'}, True
    if atom.element != 'N':
        return False, False
    if name == 'N':
        return res != 'PRO', False
    if res == 'HIS' and name in {'ND1', 'NE2'}:
        return True, True  # either tautomer is possible
    return (res, name) in {
        ('ASN', 'ND2'), ('GLN', 'NE2'), ('ARG', 'NE'), ('ARG', 'NH1'),
        ('ARG', 'NH2'), ('LYS', 'NZ'), ('TRP', 'NE1'),
    }, False


def ring_frames(atoms):
    residues = defaultdict(dict)
    for i, atom in enumerate(atoms):
        if atom.resname in RINGS:
            residues[atom.residue_id, atom.resname][atom.name] = i
    frames = defaultdict(list)
    for (_, res), indices in residues.items():
        for template in RINGS[res]:
            names = template.split()
            if not all(name in indices for name in names):
                continue
            ids = [indices[name] for name in names]
            points = np.asarray([atoms[i].coord for i in ids], dtype=np.float64)
            center = points.mean(axis=0)
            _, singular, axes = np.linalg.svd(points - center, full_matrices=False)
            if singular[1] > 1e-5:
                for i in ids:
                    frames[i].append((center, axes[-1]))
    return frames


def ligand_roles(glycan, xyz):
    """Infer functionality from connectivity and current pose bond lengths only."""
    n = len(xyz)
    elements = glycan.elements
    adj = glycan.backbone_tree
    roles = np.zeros((n, 2), dtype=bool)
    carbon = np.zeros(n, dtype=bool)
    directions = np.zeros((n, 3))
    carbonyl = set()
    for i, element in enumerate(elements):
        if element == 'C':
            terminal = [j for j in adj[i] if elements[j] == 'O' and len(adj[j]) == 1]
            if len(terminal) >= 2 or any(np.linalg.norm(xyz[j] - xyz[i]) < 1.32 for j in terminal):
                carbonyl.add(i)
    for i, element in enumerate(elements):
        neighbors = list(adj[i])
        degree = len(neighbors)
        if element == 'O' and degree in (1, 2):
            j = neighbors[0]
            roles[i] = (degree == 1 and elements[j] == 'C' and j not in carbonyl, True)
        elif element == 'N' and 1 <= degree <= 3:
            # Amide and potentially protonated amine nitrogens are not acceptors.
            roles[i] = (degree < 3, False)
        elif element == 'C' and 1 <= degree <= 3 and i not in carbonyl:
            carbon[i] = True
            if degree == 3:
                # Only a tetrahedral CH has one identifiable missing bond.
                bonds = xyz[neighbors] - xyz[i]
                lengths = np.linalg.norm(bonds, axis=1)
                outward = -(bonds / np.maximum(lengths[:, None], 1e-8)).sum(axis=0)
                norm = np.linalg.norm(outward)
                if lengths.min() > 1.32 and norm > 0.4:
                    directions[i] = outward / norm
    return roles, carbon, directions


class ContactGeometry:
    """One receptor per event; no native pose, class or score is read here."""

    def __init__(self, topology):
        self.glycan = topology.glycan
        self.tree = cKDTree(topology.protein_coords)
        atoms = topology.protein_atoms
        self.rings = ring_frames(atoms)
        self.protein_roles = np.asarray([protein_roles(a) for a in atoms], dtype=bool)
        self.protein_radii = np.array([_vdw(a.element) for a in atoms])
        self.ligand_radii = np.array([_vdw(e) for e in self.glycan.elements])

    def attach(self, graph):
        n = self.glycan.atom_count
        pos = graph.pos.numpy().astype(np.float64)
        if not np.array_equal(graph.ligand_mask.numpy(), np.arange(len(pos)) < n):
            raise ValueError('Unexpected glycan atom ordering')
        src, dst = graph.edge_index.numpy()
        cross = np.flatnonzero((src < n) != (dst < n))
        extra = np.zeros((len(src), len(FEATURES)), dtype=np.float32)
        graph.contact_geometry = torch.from_numpy(extra)
        if not len(cross):
            return graph
        distance, indices = self.tree.query(pos[n:])
        if distance.max() > 1e-4:
            raise ValueError('Cached protein coordinates differ from the event receptor')
        lig = np.minimum(src[cross], dst[cross])
        prot_node = np.maximum(src[cross], dst[cross])
        prot = indices[prot_node - n]
        d = np.linalg.norm(pos[lig] - pos[prot_node], axis=1)
        radii = self.protein_radii[prot] + self.ligand_radii[lig]
        extra[cross, 7] = d / radii
        extra[cross, 8] = np.maximum(0, radii - d)
        extra[cross, 9] = np.exp(-0.5 * ((d - radii) / 0.5)**2)
        roles, carbon, directions = ligand_roles(self.glycan, pos[:n])
        polar = (d >= 2.4) & (d <= 3.5)
        extra[cross, 5] = polar & self.protein_roles[prot, 0] & roles[lig, 1]
        extra[cross, 6] = polar & roles[lig, 0] & self.protein_roles[prot, 1]
        for k in np.flatnonzero(carbon[lig]):
            frames = self.rings.get(prot[k])
            if not frames:
                continue
            i = lig[k]
            # At a fused Trp atom use the nearer complete ring. Normal sign is arbitrary.
            center, normal = min(frames, key=lambda f: np.linalg.norm(f[0] - pos[i]))
            delta = center - pos[i]
            radius = np.linalg.norm(delta)
            if radius < 1e-8:
                continue
            height = abs(delta @ normal)
            offset = np.linalg.norm(delta - (delta @ normal) * normal)
            extra[cross[k], :5] = (height / 5, offset / 5, height / radius,
                                   bool(directions[i].any()), directions[i] @ delta / radius)
        if not np.isfinite(extra).all():
            raise ValueError('Nonfinite contact geometry')
        return graph
