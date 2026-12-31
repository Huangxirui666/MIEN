"""Generate collision-aware local pose decoys with post hoc quality labels."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import (_candidate_record, _semantic_keys, candidate_order_token,
                       pack_candidates, stable_seed, torsion_pose)
from .metrics import carve_interface_mask, contact_matrix, protein_residue_keys
from .topology import _ligand_role, _vdw, semantic_contacts


LOCAL_DECOY_PROTOCOL = "local_decoys_v2"


def relax_local_poses(poses, tree, receptor, radii, ligand_radii, rng):
    """Rigid translation and torque, using soft exclusion and a weak packing term.

    This is geometric relaxation, not a molecular force field. Neither CARVE
    nor the reference contact map contributes to the forces.
    """
    n, atoms, _ = poses.shape
    target = rng.uniform(0.875, 0.945, (n, 1))
    lever = poses - poses.mean(axis=1, keepdims=True)
    inertia = np.maximum(np.sum(lever**2, axis=2).mean(axis=1), 1.)
    for step in range(12):
        dist, idx = tree.query(poses)
        unit = (poses - receptor[idx]) / np.maximum(dist[..., None], 1e-6)
        separation = dist - target * (radii[idx] + ligand_radii)
        force = np.maximum(-separation, 0.)
        if step < 9:
            force -= 0.07 * np.exp(-((separation - 0.65) / 0.5)**2)
        weight = np.maximum(1., (separation < 0).sum(axis=1))[:, None]
        vectors = unit * force[..., None]
        shift = vectors.sum(axis=1) / weight
        torque = np.cross(lever, vectors).sum(axis=1) / (weight * inertia[:, None])
        rotation = Rotation.from_rotvec(np.clip(torque, -0.09, 0.09)).as_matrix()
        lever = lever @ rotation.transpose(0, 2, 1)
        poses = lever + poses.mean(axis=1, keepdims=True) + np.clip(shift, -0.5, 0.5)[:, None, :]
    return poses.astype(np.float32)


def _propose(topology, base, rng, size):
    gly = topology.glycan
    ref = gly.coords
    points = np.repeat(ref[None], size, axis=0).astype(float)
    origins = ['rigid'] * size
    if gly.cross_bonds:
        for i in range(0, size, 3):
            xyz = torsion_pose(topology, rng, min_angle_deg=10., max_angle_deg=75.)
            if xyz is not None:
                points[i] = xyz
                origins[i] = 'joint'
    # Explore nearby alternatives around existing synthetic mistakes as well
    # as independent orientations around the experimental pocket.
    low = [i for i, r in enumerate(base['rows']) if r['carve_score'] <= 0.3]
    local = np.arange(1, size, 3) if low else np.array([], dtype=int)
    for i in local:
        j = rng.choice(low)
        points[i] = base['coords'][j]
        if base['rows'][j]['origin'] != 'rigid':
            origins[i] = 'joint'
    centers = np.broadcast_to(ref.mean(axis=0), (size, 1, 3)).astype(float).copy()
    centers[local] = points[local].mean(axis=1, keepdims=True)
    axes = rng.normal(size=(size, 3))
    if gly.residue_count > 1:
        axis = np.linalg.eigh(np.cov(ref.T))[1][:, -1]
        axes[::4] = axis + 0.18 * axes[::4]
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-8)
    angles = rng.uniform(50, 180, size)
    angles[local] = rng.uniform(8, 45, len(local))
    rot = Rotation.from_rotvec(axes * np.deg2rad(angles[:, None])).as_matrix()
    direction = rng.normal(size=(size, 3))
    distance = rng.uniform(1.8, 5.8, size)
    distance[local] = rng.uniform(0.3, 1.6, len(local))
    shift = direction * (distance / np.maximum(np.linalg.norm(direction, axis=1), 1e-8))[:, None]
    return (points - points.mean(axis=1, keepdims=True)) @ rot.transpose(0, 2, 1) + centers + shift[:, None], origins


def _min_pose_rmsd(xyz, pool):
    return float(np.min(np.sqrt(np.mean(np.sum((np.asarray(pool) - xyz)**2, axis=-1), axis=1))))


def augment_local_decoys(topology, base, seed=42, trials=384):
    eid, gly = topology.event_id, topology.glycan
    ref = gly.coords
    if (base['meta']['event_id'] != eid or base['rows'][0]['origin'] != 'reference'
            or not np.array_equal(ref, base['coords'][0])
            or len(base['rows']) != len(base['coords']) or len(base['extras']) != len(base['rows'])
            or any(r['origin'] not in {'rigid', 'joint', 'torsion'} for r in base['rows'][1:])):
        raise ValueError(f'Invalid parent data: {eid}')
    rng = np.random.default_rng(stable_seed('local-v1:' + eid, seed))
    pro, roles = topology.protein_coords, topology.protein_roles
    tree = topology._protein_tree = cKDTree(pro)
    rec = topology.receptor_coords
    rt = topology._receptor_tree = cKDTree(rec)
    full_path = topology.full_receptor_coords
    if full_path is not None:
        full_tree = topology._full_receptor_tree = cKDTree(full_path)
        full_radii = topology.full_receptor_radii
    radii = np.array([_vdw(e) for e in gly.elements])
    lig = np.array([_ligand_role(n, e) for n, e in zip(gly.names, gly.elements)])
    keys, res_idx = protein_residue_keys(topology)
    contacts = contact_matrix(pro, res_idx, ref, gly.residue_index, len(keys), gly.residue_count)
    pocket = contacts.any(axis=1)
    native = _semantic_keys(topology, ref, lig)
    args = dict(native_semantic=native, native_contacts=contacts, lig_roles=lig,
                interface_mask=carve_interface_mask(topology, ref), min_contact_retention=0.,
                protein_residue_index=res_idx, protein_residue_count=len(keys))
    accepted, counts, rejected = [], [0, 0], Counter()
    existing = list(base['coords'])
    minimum = max(6, int(np.ceil(0.6 * len(native))))
    attempted = 0
    for start in range(0, trials, 48):
        if counts == [2, 2]:
            break
        initial, origins = _propose(topology, base, rng, min(48, trials - start))
        attempted += len(initial)
        poses = relax_local_poses(initial, rt, rec, topology.receptor_radii, radii, rng)
        dist, idx = rt.query(poses)
        closest = (dist / (topology.receptor_radii[idx] + radii)).min(axis=1)
        if full_path is not None:
            fd, fi = full_tree.query(poses)
            closest = np.minimum(closest, (fd / (full_radii[fi] + radii)).min(axis=1))
        # Screen all poses against the original pocket before the exact checks.
        displacement = np.linalg.norm(poses.mean(axis=1) - ref.mean(axis=0), axis=1)
        keep = (closest >= .85) & (displacement <= 6.)
        rejected['distance_or_center'] += int((~keep).sum())
        pool = []
        for i in np.flatnonzero(keep):
            pi, li, _, _ = semantic_contacts(pro, roles, poses[i], lig, protein_tree=tree)
            if len(pi) < minimum or not pocket[res_idx[pi]].any() or len(np.unique(li)) < 3:
                rejected['contacts_or_pocket'] += 1
                continue
            # Prefer matched contact counts and interactions spanning several atoms.
            pool.append((abs(np.log(len(pi) / max(1, len(native)))), -len(np.unique(li)), i))
        for rank, (_, _, i) in enumerate(sorted(pool)):
            if counts == [2, 2]:
                rejected['unneeded'] += len(pool) - rank
                break
            xyz = poses[i]
            if _min_pose_rmsd(xyz, existing) < .5:
                rejected['duplicate'] += 1
                continue
            card = _candidate_record(topology, xyz, origins[i], **args)
            if card is None or card['validity']['min_receptor_vdw_ratio'] < .85:
                rejected['geometry'] += 1
                continue
            score = card['quality']['carve_score']
            bucket = int(score > .1)
            if not 0 <= score <= .2:
                rejected['score'] += 1
                continue
            if counts[bucket] == 2:
                rejected['quota'] += 1
                continue
            counts[bucket] += 1
            existing.append(xyz)
            accepted.append(card)
    # Re-sort with the same label-independent token as the parent pool.
    cards = [dict(coords=xyz, origin=r['origin'], quality=extra['quality'],
                  validity=extra['validity'], contact_ratio=r['contact_ratio'])
             for xyz, r, extra in zip(base['coords'], base['rows'], base['extras'])]
    result = pack_candidates(topology, cards + accepted, seed, dict(rejected))
    parent = {candidate_order_token(eid, seed, r['origin'], xyz): r['candidate_id']
              for xyz, r in zip(base['coords'], base['rows'])}
    for row, xyz in zip(result['rows'], result['coords']):
        token = candidate_order_token(eid, seed, row['origin'], xyz)
        row['parent_candidate_id'] = parent.get(token)
        row['local_added'] = token not in parent
    bounds = base['meta']['bin_upper']
    bins = np.searchsorted(bounds, [r['carve_score'] for r in result['rows'][1:]])
    result['meta'].update(local_attempted=attempted, local_added=counts, parent_count=len(cards),
                          min_contacts=minimum, bin_upper=bounds,
                          bin_counts=np.bincount(bins, minlength=len(bounds)).tolist(),
                          parent_signature=base['meta'].get('signature'), full_receptor_checked=full_path is not None,
                          origin=LOCAL_DECOY_PROTOCOL)
    return result


def validate_local_decoys(topology, base, result, *, parent_signature, seed=42):
    """Validate reference preservation, low CARVE quotas and physical gates."""
    eid, gly = topology.event_id, topology.glycan
    meta, rows, coords = result['meta'], result['rows'], result['coords']
    if (meta.get('event_id') != eid or meta.get('parent_signature') != parent_signature
            or meta.get('seed') != seed or not np.isfinite(coords).all()
            or not (len(rows) == len(result['extras']) == len(coords) == meta['n_candidates'])
            or not np.array_equal(coords[0], base['coords'][0])
            or rows[0]['origin'] != 'reference' or rows[0]['local_added']):
        raise ValueError(f'Invalid augmented payload: {eid}')
    added_tokens = {candidate_order_token(eid, seed, r['origin'], xyz)
                    for xyz, r in zip(base['coords'][1:], base['rows'][1:])}
    added = [row for row, xyz in zip(rows[1:], coords[1:])
             if candidate_order_token(eid, seed, row['origin'], xyz) not in added_tokens]
    if len(added) != sum(meta['local_added']) or max(meta['local_added'], default=0) > 2:
        raise ValueError(f'Wrong added count: {eid}')
    if meta['local_added'] != [sum(r['carve_score'] <= .1 for r in added),
                               sum(r['carve_score'] > .1 for r in added)]:
        raise ValueError(f'Wrong low CARVE quotas: {eid}')
    if any(not 0. <= row['carve_score'] <= .2 for row in added):
        raise ValueError(f'Added pose not low CARVE: {eid}')
    original = {candidate_order_token(eid, seed, r['origin'], xyz): xyz
                for xyz, r in zip(base['coords'][1:], base['rows'][1:])}
    found = set()
    verified = list(original.values())
    for xyz, row, ext in zip(coords[1:], rows[1:], result['extras'][1:]):
        token = candidate_order_token(eid, seed, row['origin'], xyz)
        if token in original:
            if not np.array_equal(xyz, original[token]):
                raise ValueError(f'Original pose changed: {eid}')
            found.add(token)
        else:
            if (row['semantic_contacts'] < meta['min_contacts'] or row['min_receptor_vdw_ratio'] < .85
                    or row['min_receptor_distance'] <= 2. or row['bond_error'] > .02
                    or row['origin'] not in {'rigid', 'joint'} or not ext['validity']['valid']):
                raise ValueError(f'Added pose fails geometry gate: {eid}')
            if _min_pose_rmsd(xyz, verified) < .5:
                raise ValueError(f'Added pose too close to parent: {eid}')
            verified.append(xyz)
    if found != set(original):
        raise ValueError(f'Original pose missing: {eid}')
    return result
