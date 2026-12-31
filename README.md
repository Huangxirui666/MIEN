# MIEN 1.0.0

**MIEN: Ranking Glycan Poses in a Fixed Protein Binding Pocket**  
Xirui Huang and Zhixin Tian

This release contains the three ranking models used in the revised study.
It supersedes the earlier interaction classifier. Do not mix the two sets of
weights, splits, input graphs or validation criteria.

MIEN (Multiscale Interface Equivariant Network) is a fixed-pocket candidate
reranker for protein-glycan complexes. It scores and orders a supplied set of
glycan poses for one receptor and one experimental glycan reference.

MIEN is not a docking search engine, a binding-affinity predictor, or a
classifier probability model. It does not move the protein, discover the
binding site, or replace docking. Its output is a raw ranking score: higher
values mean that MIEN prefers the candidate within the same event.

## Model

The final model is the three-seed ensemble released in `checkpoints/`.

- Interface graph: expanded local protein-glycan contact graph with 17 protein
  node features, 40 glycan node features, and 33 base edge features plus
  10 contact-geometry channels (43 fixed channels in total). Each layer
  separately computes squared distances from its current coordinates.
- Interface encoder: 3 E(n)-equivariant message-passing layers with coordinate
  updates, hidden width 128, dropout 0.2, and no self-attention.
- Fixed-pocket encoder: 2 E(n)-equivariant layers over the candidate-defined
  pocket, including a directional sugar-orientation branch.
- Auxiliary geometry: pose-local contact geometry and glycosidic torsion
  features where the linkage permits.
- Pooling: global, ligand, monosaccharide-residue and fragment summaries.
  Ring atoms are grouped by ring and each non-ring atom is a separate fragment.
- Objective: event-balanced LambdaRank-style pose ranking with Top-1, Top-5,
  and target-gap terms. Online hard-pair mining starts at epoch 4.
- Ensemble: unweighted arithmetic mean of the three candidate-level raw scores.
- Ties: scores within `1e-12` are ordered by a deterministic SHA-256 function
  of `event_id` and `candidate_id`.

The released checkpoints are seeds 42, 43, and 44. Their best validation epochs
are 19, 14, and 23. Model weights and architecture are unchanged from the
final study; checkpoint metadata uses portable names and contains no local
filesystem paths.

## Data

The benchmark contains 7,801 noncovalent protein-glycan events assembled from
RCSB and PLINDER: 6,241 training, 780 validation, and 780 test events. The
events span 1,503 homology clusters. Homology edges are defined by an MMseqs2
search followed by at least 50% sequence identity and at least 80% coverage of
the shorter aligned sequence. Connected components define clusters, and a
greedy 80/10/10 split is stratified by glycan size and multi-chain status.
Event, PDB entry, and homology-cluster identifiers are disjoint across splits.

Training pools contain collision-screened synthetic poses plus locally
augmented near-pocket decoys. The archived cache contains 124,482 candidates
over 7,003 usable events; after informativeness checks, the released models
used 6,196 training events and 775 validation events. Test pools contain
matched AutoDock Vina and Vina-Carb candidates. The benchmark also includes
GNINA comparison tables and statistical summaries.

The Git tree does not include the full structure library. `data/benchmark/` contains the
paper-level tables, while `data/model_manifests/` contains the exact split and
train/validation cache manifests. See `data/README.md` for the file descriptions and
column definitions.

## Repository Layout

```text
src/mien/                  Python package and command-line entry points
checkpoints/               Final seed checkpoints, histories, and manifest
data/benchmark/            Paper-level benchmark tables
data/model_manifests/      Split and train/validation cache manifests
examples/6F8N/             Self-contained inference example
verification/              Release integrity and behavior audit
workflows/                 Reproducible workflow notes and scripts
pyproject.toml             Package and console-script definitions
environment.yml            Conda environment
```

## Environment

Run the commands from the repository root. Use a fresh Python 3.10 environment
on Linux x86-64. The following CPU setup does not require a GPU or docking software:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.1.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps --only-binary=:all: 'torch-scatter==2.1.2+pt21cpu' -f https://data.pyg.org/whl/torch-2.1.0+cpu.html
python -m pip install -r requirements.txt .
python -m pip check
```

Alternatively, for a compatible NVIDIA driver, use a separate CUDA 12.1
environment. Do not combine CPU and CUDA extension wheels.

```bash
conda env create -f environment.yml
conda activate mien
python -m pip install 'torch==2.1.0+cu121' --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-deps --only-binary=:all: 'torch-scatter==2.1.2+pt21cu121' -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
python -m pip install -r requirements.txt .
python -m pip check
```

The pins describe the reproduction environment. Load checkpoints only from
trusted sources. Run `sha256sum -c CHECKSUMS.sha256` before loading weights.

Device selection is automatic. `--device auto` uses CUDA when available and
CPU otherwise. Explicitly requesting CUDA on a CPU-only system emits a warning
and falls back to CPU.

External executables are needed only for their corresponding workflows:

- `mien-prepare`: MMseqs2.
- `mien-generate-docking-pools`: AutoDock Vina, Vina-Carb, and Open Babel.
- GNINA tables in `data/benchmark/` were produced with the upstream GNINA
  executable; this package does not reimplement GNINA's neural scoring model.

Executable locations can be supplied by CLI flags or by
`MIEN_VINA_EXECUTABLE`, `MIEN_VINACARB_EXECUTABLE`, and
`MIEN_OBABEL_EXECUTABLE`.

## Quick Start

Rank the 20 released Vina-Carb candidates for PDB 6F8N:

```bash
mien-rank \
  --checkpoint checkpoints/seed42.ckpt \
  --checkpoint checkpoints/seed43.ckpt \
  --checkpoint checkpoints/seed44.ckpt \
  --reference-complex examples/6F8N/reference_complex.pdb \
  --receptor examples/6F8N/receptor.pdb \
  --reference-glycan examples/6F8N/reference_glycan.pdb \
  --candidates examples/6F8N/candidates \
  --event-id E1d150771256364178a9f \
  --out-csv work/6F8N_ranking.csv \
  --device auto \
  --batch-size 20
```

The expected order and archived scores are in
`examples/6F8N/expected_ranking.csv`. Scores computed from the released PDB
files agree with the archived scores to `1e-5`; small differences arise from
the three-decimal coordinate precision of PDB files.

The reference files define receptor context, glycan topology and heavy-atom
mapping. Candidate coordinates determine the interface and the union pocket.
Experimental RMSD and CARVE labels are not model inputs. Submit a complete
pool together, because changing its membership can change the pocket.

## Reproduce the main tables without structural data

```bash
python workflows/reproduce_tables.py --out-dir work/tables
```

Table 1 uses assigned events, not the smaller subset passing training filters.
Table 2 reranks all 30,901 archived predictions by event, applies strict
heavy-atom RMSD cutoffs, and repeats the paired cluster bootstrap (2,000 draws,
seed 42). Lower docking energy is better. Exactly tied energies can give a
different result from taking the first row of the engine file. Table 3 uses
archived per-event results for six scorers on common 20-pose lists (731 Vina,
770 Vina-Carb); it does not rerun external scorers. The script checks the
results against `table2.csv` and `matched_comparison.csv` before writing.

## Main Workflows

All commands accept `--help`. The examples below use `work/` for generated
intermediate files.

### Dataset preparation and archived coordinates

`MIEN-1.0.0.zip` contains the code, checkpoints and manifests. The only
additional download for rescoring is `MIEN-test.zip`. From the extracted
`MIEN/` directory, place that ZIP in `work/assets/` and run:

```bash
mkdir -p work/inputs
sha256sum -c workflows/test.sha256
unzip -q work/assets/MIEN-test.zip -d work/inputs
python workflows/prepare_inputs.py
mien-evaluate-pools --prepared-csv work/prepared/test_events.csv \
  --docking-root work/inputs/docking --out-dir work/rescored \
  --ckpt seed42=checkpoints/seed42.ckpt --ckpt seed43=checkpoints/seed43.ckpt \
  --ckpt seed44=checkpoints/seed44.ckpt --device cpu --workers 4
python workflows/reproduce_tables.py --predictions work/rescored/candidate_predictions.csv
```

## Optional training with separately prepared inputs

Processed training and validation structures are not distributed. The training
commands below require a locally prepared structure library; the test archive
alone cannot reproduce training. See [input requirements](workflows/README.md).
For a complete local library, bind the paths to the frozen assignments:

```bash
python workflows/prepare_inputs.py --all-events --inputs work/inputs
```

Optional: reconstruct the split from the screened inputs using MMseqs2.
Keep the reconstruction separate from the frozen assignments and compare
membership before use. The screened route reads sequences from receptor PDBs.

```bash
mien-prepare \
  --input-csv work/prepared/screened.csv \
  --out-dir work/reconstructed \
  --mmseqs mmseqs \
  --workers 12 \
  --seed 42
```

### Synthetic poses and graph caches

Training-pool generation uses stratified sampling. Test-pool generation uses
diverse sampling.

```bash
mien-cache generate \
  --prepared-csv work/prepared/prepared_events.csv \
  --pose-dir work/poses/train_stratified \
  --split train \
  --sampling-mode stratified \
  --trials 1536 \
  --seed 42 \
  --workers 12
```

```bash
mien-cache generate \
  --prepared-csv work/prepared/prepared_events.csv \
  --pose-dir work/poses/test_diverse \
  --split test \
  --sampling-mode diverse \
  --target 16 \
  --trials 384 \
  --seed 42 \
  --workers 12
```

### Local near-pocket decoys

```bash
mien-augment-local-decoys \
  --prepared-csv work/prepared/prepared_events.csv \
  --base-pose-dir work/poses/train_stratified \
  --out-dir work/poses/train_augmented \
  --splits train \
  --trials 384 \
  --seed 42 \
  --workers 16
```

### Collision-screened ranking cache

```bash
mien-build-ranking-cache \
  --prepared-csv work/prepared/prepared_events.csv \
  --train-pose-dir work/poses/train_augmented \
  --val-pose-dir work/poses/val \
  --out-dir work/ranking_train \
  --splits train \
  --relax-all \
  --workers 16 \
  --seed 42
```

```bash
mien-build-ranking-cache \
  --prepared-csv work/prepared/prepared_events.csv \
  --train-pose-dir work/poses/train_augmented \
  --val-pose-dir work/poses/val \
  --out-dir work/ranking_val \
  --splits val \
  --validation-from-generator \
  --relax-all \
  --workers 16 \
  --seed 42
```

### Final three-seed ensemble

```bash
mien-train-ensemble \
  --train-data-dir work/ranking_train \
  --val-data-dir work/ranking_val \
  --out-root work/ensemble \
  --seeds 42 43 44 \
  --ablation full \
  --num-layers 3 \
  --pocket-layers 2 \
  --lr 2e-4 \
  --weight-decay 1e-4 \
  --batch-events 128 \
  --microbatch-events 16 \
  --patience 5 \
  --mine-from 4 \
  --device auto
```

The frozen protocol uses early stopping on
`0.625 * NDCG@1 + 0.375 * NDCG@5` with patience 5. Finished seeds are skipped
and incomplete runs resume from `train_state.pt`.

### Optional new docking searches and evaluation

To reproduce the paper use the archived coordinates above. To sample new
poses use AutoDock Vina 1.2.7, Vina-Carb 1.0 and Open Babel. The resulting
coordinates and number of successful searches may depend on the builds.

```bash
mien-generate-docking-pools \
  --prepared-csv work/prepared/test_events.csv \
  --split test \
  --out-root work/docking \
  --engines vina vinacarb \
  --exhaustiveness 8 \
  --num-modes 20 \
  --energy-range 10 \
  --workers 8 \
  --resume
```

Vina-Carb uses its recommended `chi_coeff=1`, `chi_cutoff=2` settings. Both
engines receive the same receptor, glycan, grid box, seed, and search limits.

```bash
mien-evaluate-pools \
  --prepared-csv work/prepared/test_events.csv \
  --docking-root work/docking \
  --out-dir work/docking_evaluation \
  --ckpt seed42=checkpoints/seed42.ckpt \
  --ckpt seed43=checkpoints/seed43.ckpt \
  --ckpt seed44=checkpoints/seed44.ckpt \
  --engines vina vinacarb \
  --split test \
  --device auto \
  --workers 4
```

### Evaluation of prepared predictions or graph caches

These commands are for new predictions or an independently built graph
cache. The cache example requires precomputed graphs and pockets not included
in the release. For the paper's top-five metrics use `reproduce_tables.py`.

```bash
mien-evaluate-predictions \
  --predictions-csv work/docking_evaluation/candidate_predictions.csv \
  --metadata-csv data/model_manifests/splits.csv \
  --split test \
  --out-dir work/prediction_metrics
```

```bash
mien-evaluate-cache \
  --checkpoint checkpoints/seed42.ckpt \
  --checkpoint checkpoints/seed43.ckpt \
  --checkpoint checkpoints/seed44.ckpt \
  --graph-events-csv work/ranking_test/events.csv \
  --graph-dir work/ranking_test/graphs \
  --pocket-dir work/ranking_test/pockets \
  --split test \
  --split-manifest data/model_manifests/splits.csv \
  --out-dir work/cache_metrics \
  --device auto
```

## Verification

Run the release audit from the repository root:

```bash
python verification/audit_release.py
```

The audit checks checkpoint loading and hashes, the 6F8N CPU inference example,
ensemble averaging, deterministic tie ordering, split isolation, source and
documentation hygiene, and `CHECKSUMS.sha256`.

## Scope and Limitations

- MIEN assumes that the receptor is fixed and that every candidate already
  occupies a plausible protein pocket region.
- MIEN is trained to rank candidates within an event. Raw scores are not
  calibrated across events and should not be interpreted as binding energies.
- Performance depends on candidate-pool quality. A pool without a near-native
  pose cannot yield a near-native Top-1 prediction by reranking alone.
- All metrics are event-level unless a table explicitly states otherwise.
- The benchmark includes both RMSD and CARVE-related quantities. RMSD is the
  primary structural measure; CARVE and Spearman summaries are secondary
  diagnostics.

## Rights and attribution

No open-source license is granted by this distribution. Contact the authors
regarding permissions. Structural data and third-party programs retain their
respective terms. See [data provenance](workflows/README.md).

