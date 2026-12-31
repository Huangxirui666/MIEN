"""Rebuild Tables 1–3 from released event and pose records, without docking."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mien.inference import rank_candidate_indices
from mien.pool_evaluation import _cluster_bootstrap

DATA = Path(__file__).resolve().parents[1] / 'data/benchmark'


def paired_results(poses, splits):
    outcomes = []
    for (engine, event), group in poses.groupby(['engine', 'event_id']):
        ids = group.candidate_id.tolist()
        rmsd = group.target_heavy_atom_rmsd.to_numpy()
        native, mien = [rmsd[rank_candidate_indices(s, event, ids)[0]] for s in
                        (-group.docking_score.to_numpy(), group.mien_ensemble_quality.to_numpy())]
        outcomes.append((engine, event, splits.at[event, 'homology_cluster'], native, mien, min(rmsd)))
    events = pd.DataFrame(outcomes, columns=['engine', 'event', 'cluster', 'native', 'mien', 'best'])
    rows = []
    for key, group in events.groupby('engine'):
        for cutoff in (1, 2, 4):
            a, b = group.native < cutoff, group.mien < cutoff
            n, available = len(a), (group.best < cutoff).sum()
            diff = b.astype(int) - a.astype(int)
            ci = _cluster_bootstrap(group.assign(diff=diff), cluster_col='cluster',
                                    value_col='diff', reps=2000, seed=42)
            rows.append(dict(engine={'vina': 'Vina', 'vinacarb': 'Vina-Carb'}[key], cutoff_A=cutoff,
                             events=n, pools_below_cutoff=available, engine_success=a.sum(), mien_success=b.sum(),
                             gain=(b & ~a).sum(), loss=(a & ~b).sum(), both=(a & b).sum(), neither=(~a & ~b).sum(),
                             overall_engine_pct=100*a.mean(), overall_mien_pct=100*b.mean(),
                             conditional_engine_pct=100*a.sum()/available, conditional_mien_pct=100*b.sum()/available,
                             delta_pp=100*diff.mean(), ci_low_pp=100*ci['ci_low'], ci_high_pp=100*ci['ci_high'],
                             relative_gain_pct=100*diff.sum()/a.sum()))
    return pd.DataFrame(rows)


def matched_results(poses):
    selected = pd.read_csv(DATA / 'matched_per_event.csv')
    keys = ['engine', 'event_id']
    sizes = poses.groupby(keys).size()
    complete = sizes[sizes == 20].index
    if selected.duplicated(keys + ['method']).any() or selected.method.nunique() != 6:
        raise ValueError('Invalid matched methods')
    for _, group in selected.groupby('method'):
        if not group.set_index(keys).index.sort_values().equals(complete):
            raise ValueError('Unmatched candidate pools')
    chosen = selected.merge(poses.rename(columns={'candidate_id': 'top1_id'}),
                            how='left', on=keys + ['top1_id'], validate='many_to_one')
    np.testing.assert_allclose(chosen.top1_rmsd, chosen.target_heavy_atom_rmsd, atol=1e-7)
    grouped = chosen.groupby(['engine', 'method'])
    out = grouped.agg(events=('event_id', 'size'), informative=('rho_neg', 'count'),
                      spearman_neg_rmsd=('rho_neg', 'mean'), spearman_carve=('rho_target_quality', 'mean'),
                      mean_top1_carve=('target_quality', 'mean'))
    for k in [1, 5]:
        for t in [1, 2, 4]:
            out[f'top{k}_lt{t}_percent'] = 100*grouped[f'top{k}_le_{t}'].mean()
    return out.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path('work/tables'))
    parser.add_argument('--predictions', type=Path, help='Compare a fresh three-seed evaluation to the archive')
    args = parser.parse_args()
    if args.out_dir.resolve() == DATA.resolve():
        parser.error('Use a separate output directory')
    splits = pd.read_csv(DATA / 'splits.csv').set_index('event_id', verify_integrity=True)
    poses = pd.read_csv(DATA / 'poses.csv')
    if args.predictions:
        keys = ['engine', 'event_id', 'candidate_id']
        reference = poses.set_index(keys).sort_index()
        fresh = pd.read_csv(args.predictions).set_index(keys, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(fresh.index, reference.index)
        for column in ['docking_score', 'target_quality', 'target_heavy_atom_rmsd',
                       'mien_seed42_quality', 'mien_seed43_quality', 'mien_seed44_quality', 'mien_ensemble_quality']:
            error = (reference[column] - fresh[column]).abs().max()
            print(f'{column}: maximum absolute difference {error:.6g}')
            np.testing.assert_allclose(fresh[column], reference[column], rtol=0, atol=1e-4 if column.startswith('mien_') else 1e-8)
        poses = fresh.reset_index()
    if len(poses) != 30901 or poses.duplicated(['event_id', 'engine', 'candidate_id']).any():
        raise ValueError('Incomplete or duplicate predictions')
    counts = pd.crosstab(splits.split, splits.glycan_residue_count.clip(upper=3))
    counts = counts.rename(columns={1: 'One', 2: 'Two', 3: 'Three or more'}).loc[['train', 'val', 'test']]
    counts.insert(0, 'PDB entries', splits.groupby('split').entry_id.nunique())
    counts.insert(0, 'Events', splits.groupby('split').size())
    counts.index.name = 'Partition'
    results = paired_results(poses, splits)
    matched = matched_results(poses)
    for table, name, keys in [(results, 'table2', ['engine', 'cutoff_A']),
                              (matched, 'matched_comparison', ['engine', 'method'])]:
        ref = pd.read_csv(DATA / f'{name}.csv').set_index(keys).sort_index().drop(columns='scope', errors='ignore')
        pd.testing.assert_frame_equal(table.set_index(keys).sort_index()[ref.columns], ref,
                                      check_dtype=False, check_exact=False, atol=1e-8, rtol=1e-8)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    counts.to_csv(args.out_dir / 'table1.csv')
    results.to_csv(args.out_dir / 'table2.csv', index=False)
    matched.to_csv(args.out_dir / 'table3.csv', index=False)
    print(results[['engine', 'cutoff_A', 'events', 'engine_success', 'mien_success', 'delta_pp']].to_string(index=False))
    print('Verified paired and matched comparisons:', args.out_dir)


if __name__ == '__main__':
    main()
