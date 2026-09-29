# MIEN model code

This package contains the MIEN model, graph construction, training,
validation, held-out evaluation, batch prediction, and single-complex
prediction code.

The complete training set and docking-generation files are not included
because of their size. The `examples/mini_test` directory contains a small
held-out subset from the previous test split: 10 positive samples and 20
negative samples, preserving the original 1:2 positive-to-negative ratio.
This subset is sufficient to run the evaluation and prediction code.

## Package layout

```text
src/
  __init__.py
  feature_schema.py
  features.py
  dataset.py
  model.py
  train.py
  make_dataset.py
  test_examples.py
  predict_external.py
  predict_pdb.py
  result_log.py
examples/
  mini_test/
    dataset.csv
    split_protein_test.txt
    prediction_manifest.csv
    complexes/
checkpoints/
  best.ckpt
  metrics.json
  run_info.json
environment.yml
README.md
```

## Environment

Create the Python environment from the single environment file:

```bash
conda env create -f environment.yml
conda activate mien
```

The file contains the complete tested dependency set, including PyTorch,
PyG, torch-scatter, RDKit, NumPy, pandas, SciPy, and scikit-learn. If a
platform-specific PyG wheel is required, install the matching PyTorch and
torch-scatter wheels for the local CUDA or CPU build.

### CUDA and CPU fallback

The tested GPU environment uses CUDA 12.1 with:

```text
torch          2.1.0+cu121
torch-scatter  2.1.2+pt21cu121
```

Users who want GPU training should prepare a compatible NVIDIA driver and
install the matching CUDA build of PyTorch and torch-scatter before running
the code. The environment file intentionally does not force
`pytorch-cuda=12.1`, so the same file can also be created on machines without
an NVIDIA GPU.

All training and prediction entry points select the device at runtime:

```text
CUDA available  -> use CUDA
CUDA unavailable -> use CPU
```

No code change is required when moving from a GPU machine to a CPU-only
machine. The model runs on CPU, but training and large-scale prediction will
be slower.

## Data format

The training and evaluation dataset directory contains:

```text
dataset.csv
split_protein_train.txt
split_protein_val.txt
split_protein_test.txt
complexes/
cache/                 # optional graph cache
```

`dataset.csv` needs at least:

```text
file_name
label
protein
cache_idx
```

Use protein IDs in the split files when `--split protein` is selected. PDB
complexes should contain protein atoms as `ATOM` records and glycan or
glycan-like ligand atoms as `HETATM` records. The graph builder removes
hydrogens and filters solvent and unrelated HETATM groups.

## Mini test

The mini test contains:

```text
10 positive complexes
20 negative complexes
1:2 positive-to-negative ratio
```

The negative examples are selected from the four negative families in the
held-out test split. They are included only for smoke testing and are not a
replacement for the full benchmark.

Run the held-out evaluation from the package root:

```bash
python src/test_examples.py \
  --data-dir examples/mini_test \
  --pdb-dir examples/mini_test \
  --ckpt checkpoints/best.ckpt \
  --out examples/mini_test/test_predictions.csv \
  --summary-out examples/mini_test/test_summary.csv
```

The command builds the graphs directly from the mini-test PDB files, so no
graph cache is required. It prints one page-level table with `PDB`, `Label`,
`Score`, and `Prediction`, followed by a summary table. It does not run the
baseline or input ablations.

Run batch prediction on the same examples:

```bash
python src/predict_external.py \
  --csv examples/mini_test/prediction_manifest.csv \
  --pdb-dir examples/mini_test \
  --ckpt checkpoints/best.ckpt \
  --out examples/mini_test/predictions.csv \
  --hidden 128 \
  --layers 3 \
  --dropout 0.2 \
  --batch-size 4
```

Run single-complex prediction:

```bash
python src/predict_pdb.py \
  --pdb examples/mini_test/complexes/00050.pdb \
  --ckpt checkpoints/best.ckpt
```

## Full training

The full dataset is not included. After preparing the complete dataset, run:

```bash
python src/train.py \
  --data-dir /path/to/dataset \
  --pdb-dir /path/to/dataset \
  --split protein \
  --out-dir /path/to/output/model \
  --epochs 100 \
  --batch-size 32 \
  --lr 5e-5 \
  --weight-decay 1e-4 \
  --patience 15 \
  --hidden 128 \
  --layers 3 \
  --dropout 0.2 \
  --seed 42 \
  --use-cache \
  --cache-dir /path/to/dataset/cache \
  --num-workers 16
```

Training writes `best.ckpt`, `history.csv`, `metrics.json`, and
`run_info.json` to `--out-dir`.

## Model configuration

The released checkpoint was trained with:

```text
protein node features       17
ligand node features        40
edge features               33
hidden dimension            128
EGNN layers                 3
dropout                     0.2
batch size                  32
learning rate               5e-5
weight decay                1e-4
patience                    15
split                       protein
seed                        42
```

The model projects protein and ligand node features to 128 dimensions,
applies three EGNN layers, and combines global mean, ligand mean, and
glycan-fragment mean representations in its classification head. It is a
geometry-only binary classifier for binding-like protein-glycan interfaces.
