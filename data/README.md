# Data and Benchmark Tables

Full partition assignments are included for all 7,801 events. Only the 780
test events have processed structures in `MIEN-test.zip`. Manifest paths for
training, validation and discarded duplicates describe the expected local
layout, not additional release downloads.

`data/benchmark/` contains the final paper-level tables. `data/model_manifests/`
contains the compact split and training manifests. Large graph, pocket, and raw
structure caches are intentionally excluded.

## Conventions

- `event_id`: one protein-glycan binding event.
- `entry_id`: source PDB entry.
- `homology_cluster`: protein homology cluster used for cluster-held-out splits.
- `candidate_id`: candidate pose identifier within an event.
- `engine`: docking engine or evaluation scope.
- `seed`: model seed, not docking seed.
- MIEN scores are unbounded ranking scores; higher is better.
- RMSD values are heavy-atom glycan RMSDs in Angstrom unless named otherwise.
- `tie_expected` quantities average uniformly over numerical score ties.
- `top1`, `top3`, and `top5` refer to the first, first three, or first five
  ranked candidates within one event.

The split manifest contains 7,801 unique events: 6,241 train, 780 validation,
and 780 test events. No `event_id`, `entry_id`, or `homology_cluster` appears in
more than one split.

## Core Evaluation Tables

| File | Rows | Contents |
| --- | ---: | --- |
| `splits.csv` | 7801 | Event metadata, source, glycan identity, homology cluster, and split. |
| `poses.csv` | 30901 | Matched Vina and Vina-Carb test candidates with docking scores, validity, contacts, RMSD, CARVE quality, and per-seed/ensemble MIEN scores. |
| `counts.csv` | 1560 | Event-by-engine candidate, graph, validity, and failure counts. |
| `vina.csv` | 9360 | Per-event Vina and MIEN evaluation records, including Top-1/Top-3, RMSD thresholds, CARVE thresholds, ties, and oracle gaps. |
| `vinacarb.csv` | 9264 | Per-event Vina-Carb and MIEN evaluation records using the same fields. |
| `paired.csv` | 440 | Paired per-seed comparisons of MIEN against docking-engine selection. |
| `gnina_headline.csv` | 6 | Headline MIEN, engine, and GNINA comparisons on complete pools. |
| `gnina_paired.csv` | 200 | Cluster-bootstrap paired comparisons against GNINA. |
| `ablation.csv` | 18 | Architecture ablations evaluated on the real docking pools. |
| `climbs_method_metrics.csv` | 36 | Same-pool CLIMBS comparison with tie-aware and deterministic metrics. |
| `overlap_sensitivity_method_metrics.csv` | 108 | Performance sensitivity across overlap-controlled event subsets. |
| `fixed_score_headline.csv` | 8 | Fixed-score and engine-native comparisons on complete pools. |
| `lr_headline.csv` | 16 | Contact-summary logistic-regression reranker comparisons and fusion results. |
| `lr_coefficients.csv` | 161 | Standardized logistic-regression coefficients and odds ratios. |
| `near_native_summary.csv` | 50 | Pairwise near-native discrimination with tie-randomized uncertainty. |
| `within_pocket_method_metrics.csv` | 10 | Candidate-ranking metrics restricted to the generated near-pocket pool. |

## Mechanism and Robustness Tables

| File | Rows | Contents |
| --- | ---: | --- |
| `equivariance_summary.csv` | 48 | Rotation, translation, and reflection checks for scores, graph geometry, pooling, and Top-1 stability. |
| `pocket_sensitivity_method_metrics.csv` | 32 | Pocket-radius sensitivity and Top-1/Top-3 behavior. |
| `receptor_geometry_method_metrics.csv` | 32 | Receptor-perturbation sensitivity for graph construction and ranking. |
| `confidence_correlations.csv` | 14 | Correlation and discrimination of score-margin confidence metrics. |
| `contact_count_histogram.csv` | 1803 | Semantic-contact distributions by split, label, and candidate origin. |
| `cpl_source_overlap.csv` | 780 | Test-event overlap annotation against an independent carbohydrate-binding list. |

## Error, Shortcut, and Candidate-Pool Diagnostics

| File | Rows | Contents |
| --- | ---: | --- |
| `selected_pose_summary.csv` | 8 | Clash and spatial-conflict statistics for selected Top-1 poses. |
| `water_failure_decomposition.csv` | 12 | Sampling failure versus ranking failure for interface-water groups. |
| `generated_pool_clash_distribution.csv` | 13 | Steric-conflict distributions by CARVE class and candidate origin. |
| `glycan_size_stratified_metrics.csv` | 12 | Performance stratified by monosaccharide/glycan size class. |
| `identity_stratified_metrics.csv` | 24 | Highest protein sequence identity to a training chain at ≥80% shorter-chain coverage. No qualifying alignment does not mean zero identity. |
| `table2.csv` | 6 | All returned pools, paired gains and losses, conditional success and cluster confidence intervals. |
| `ablation_changes.csv` | 120 | Retrained controls versus seed 42, paired changes and cluster intervals. |
| `vinardo.csv` | 30901 | Fixed-coordinate Vinardo scores by engine, event and candidate. |
| `matched_per_event.csv` | 9006 | Six scoring methods on the same complete 20-pose lists. |
| `matched_comparison.csv` | 12 | Aggregate top-1, top-5 and correlation results by engine and scorer. |
| `synthetic.csv` | 6913 | Generated-pool candidate table with quality labels, geometry checks, and MIEN scores. |
| `tier_classification_metrics.csv` | 25 | Event-level classification diagnostics across labels and methods. |
| `tiers.csv` | 3 | Contact-count tier summary with AUROC, AP, and maximum MCC. |

## Model Manifests

| File | Contents |
| --- | --- |
| `model_manifests/splits.csv` | Portable copy of the final split manifest. |
| `model_manifests/screening.csv` | Source identifiers and recorded QC decisions for 13,106 events. |
| `model_manifests/screened.csv` | Relative paths and features for 10,720 screened events. |
| `model_manifests/pocket_duplicates.csv` | 2,919 removed events and retained representatives. |
| `model_manifests/prepared_events.csv` | 7,801 retained events with relative asset paths, group and partition. |
| `model_manifests/ranking_events.csv` | Initial train/validation cache manifest after generated-pose screening, including skipped events and candidate counts. |
| `model_manifests/ranking_config.json` | Initial cache summary and collision-screening settings. |
| `model_manifests/validation_events.csv` | Validation-cache events rebuilt from the stratified generator. |
| `model_manifests/validation_config.json` | Validation-cache summary and settings. |

The archived benchmark tables use the released three-seed ensemble. Seeds in
`poses.csv`, `vina.csv`, `vinacarb.csv`, and `paired.csv` refer to model seeds
42, 43, and 44, not separate docking runs.

Raw RCSB and PLINDER structures remain subject to their original database
licenses and are not included here. The self-contained 6F8N example under
`examples/6F8N/` provides one event for direct inference testing.

