"""Train-only synthetic sampling. CARVE strata are quotas, not class labels."""

from bisect import bisect_left
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from .geometry import (_candidate_record, _semantic_keys, joint_pose, pack_candidates,
                       rigid_pose, stable_seed, torsion_pose)
from .metrics import carve_interface_mask, contact_matrix, protein_residue_keys
from .topology import _ligand_role, _vdw, semantic_contacts


BOUNDS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
LIMITS = (3, 3, 4, 3, 3, 3)


def _push_out(poses, tree, rec, radii, ligand_radii, rng):
    """Repair overlaps by translating the whole glycan, never individual atoms."""
    target = rng.uniform(0.79, 0.94, len(poses))
    active = np.arange(len(poses))
    for _ in range(6):
        dist, index = tree.query(poses[active])
        overlap = target[active, None] * (ligand_radii + radii[index]) - dist
        i, j = np.where(overlap > 0.001)
        if not len(i):
            break
        vector = poses[active[i], j] - rec[index[i, j]]
        correction = vector * (overlap[i, j] / np.maximum(dist[i, j], 1e-6))[:, None]
        shift = np.zeros((len(active), 3))
        np.add.at(shift, i, correction)
        shift /= np.maximum(1, np.bincount(i, minlength=len(active)))[:, None]
        poses[active] += 1.2 * shift[:, None, :]
        active = active[np.unique(i)]


def generate_stratified(topology, trials=1536, seed=42):
    rng = np.random.default_rng(stable_seed(topology.event_id, seed))
    gly = topology.glycan
    ref = gly.coords
    pro, roles = topology.protein_coords, topology.protein_roles
    rec = topology.receptor_coords
    topology._protein_tree = cKDTree(pro)
    topology._receptor_tree = cKDTree(rec)
    lig_roles = np.array([_ligand_role(n, e) for n, e in zip(gly.names, gly.elements)])
    radii = np.array([_vdw(e) for e in gly.elements])
    keys, res_idx = protein_residue_keys(topology)
    contacts = contact_matrix(pro, res_idx, ref, gly.residue_index, len(keys), gly.residue_count)
    native = _semantic_keys(topology, ref, lig_roles)
    pocket = contacts.any(axis=1)
    args = dict(native_semantic=native, native_contacts=contacts, lig_roles=lig_roles,
                interface_mask=carve_interface_mask(topology, ref),
                protein_residue_index=res_idx, protein_residue_count=len(keys))
    reference = _candidate_record(topology, ref, 'reference', **args)
    if reference is None:
        raise ValueError('Invalid reference')
    groups = [[] for _ in LIMITS]
    rejected = Counter()
    attempted = 0
    center = ref.mean(axis=0)
    flexible = gly.residue_count > 1 and bool(gly.cross_bonds)
    for start in range(0, trials, 64):
        if all(len(g) >= k for g, k in zip(groups, LIMITS)):
            break
        need_far = any(len(g) < k for g, k in zip(groups[:3], LIMITS[:3]))
        need_near = any(len(g) < k for g, k in zip(groups[3:], LIMITS[3:]))
        coords, origins = [], []
        for _ in range(min(64, trials - start)):
            attempted += 1
            far = need_far and (not need_near or rng.random() < 0.55)
            origin, xyz = 'rigid', None
            if flexible and rng.random() < 0.30:
                origin = 'joint' if far else 'torsion'
                xyz = joint_pose(topology, rng) if far else torsion_pose(topology, rng)
            if xyz is None:
                origin = 'rigid'
                if far:
                    xyz = rigid_pose(topology, rng, angle_deg=rng.uniform(50, 180),
                                     translation=rng.uniform(1.0, 6.0))
                else:
                    xyz = rigid_pose(topology, rng, angle_deg=rng.uniform(0, 55),
                                     translation=rng.uniform(0.1, 1.8))
            coords.append(xyz)
            origins.append(origin)
        poses = np.stack(coords)
        _push_out(poses, topology._receptor_tree, rec, topology.receptor_radii, radii, rng)
        dist, _ = topology._receptor_tree.query(poses)
        for xyz, origin, closest in zip(poses, origins, dist.min(axis=1)):
            if closest <= 2 or np.linalg.norm(xyz.mean(axis=0) - center) > 6.0:
                rejected['clash_or_displacement'] += 1
                continue
            pi, _, _, _ = semantic_contacts(pro, roles, xyz, lig_roles, protein_tree=topology._protein_tree)
            # Require the original pocket, not the same contacting atom identities.
            if len(pi) < 3 or not pocket[res_idx[pi]].any():
                rejected['contacts_or_pocket'] += 1
                continue
            card = _candidate_record(topology, xyz, origin, min_contact_retention=0.0, **args)
            if card is None:
                rejected['validity'] += 1
                continue
            score = card['quality']['carve_score']
            if not 0 <= score <= 1:
                raise ValueError('Invalid CARVE')
            idx = bisect_left(BOUNDS, score)
            group = groups[idx]
            # Prefer contact-rich alternatives without using the reference atom pairs as a gate.
            penalty = abs(np.log(card['contact_ratio']))
            if len(group) >= LIMITS[idx] and penalty >= group[-1][0]:
                rejected['quota'] += 1
                continue
            existing = [ref] + [c['coords'] for g in groups for _, c in g]
            if np.min(np.mean(np.sum((np.stack(existing) - xyz)**2, axis=2), axis=1)) < 0.50**2:
                rejected['duplicate'] += 1
                continue
            group.append((penalty, card))
            group.sort(key=lambda item: item[0])
            if len(group) > LIMITS[idx]:
                group.pop()
                rejected['quota'] += 1
    selected = [reference] + [c for group in groups for _, c in group]
    result = pack_candidates(topology, selected, seed, dict(rejected))
    result['meta'].update(attempted=attempted, bin_counts=[len(g) for g in groups],
                          bin_upper=list(BOUNDS), bin_limits=list(LIMITS), trials=trials)
    return result
