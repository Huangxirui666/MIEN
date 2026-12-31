# Reproduction inputs

The source tree includes checkpoints, the 6F8N example, exact event assignments,
manuscript tables and scripts. Only the test coordinates are distributed separately.

| File | Contents | Required for |
| --- | --- | --- |
| `MIEN-test.zip` | 780 test structures, 780 Vina and 772 Vina-Carb pools | scoring the original coordinates |

Run from the repository root. Place `MIEN-test.zip` under `work/assets/`.

```bash
mkdir -p work/inputs
sha256sum -c workflows/test.sha256
unzip -q work/assets/MIEN-test.zip -d work/inputs
python workflows/prepare_inputs.py
```

`prepare_inputs.py` validates selection,
duplicate records and split membership and checks the paths it exports. It writes
machine-specific CSVs under `work/prepared/`; regenerate these after moving the
inputs. Follow the commands in the main README. For parallel CPU evaluation set
`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` in the shell.

## Provenance and scope

The test archive supports rescoring the frozen benchmark, not retraining from
raw database snapshots. Sources: [RCSB PDB](https://www.rcsb.org/)
and [PLINDER](https://www.plinder.sh/). Cite the original structures and databases;
their terms are independent of the MIEN code. The screening ledger contains
source identifiers and the recorded first rejection reason for each of 13,106
events. Of these, 10,720 passed screening. Only the 780 test events have
coordinates in the test archive.
Selection checks included resolution (at most 3.5 Å), core quality status,
mapping and connectivity, contact counts, linkage encoding and geometry.
Pocket deduplication removed 2,919 events. The frozen split lists the remaining
7,801 events. Eligibility for the ranking loss is applied after pose generation.
Always use the split manifest, not the ZIP filename, to select events.

Processed training and validation structures are not included. To use
`--all-events`, independently prepare the screened structures, including
duplicates, using the entry and assembly IDs, chain assignments and source
identifiers in `data/model_manifests/`. Match the relative paths in `screened.csv`
under `--inputs` and use the test files as format examples. This utility does
not download or reconstruct assemblies from the original databases.
Each processed event has complex, receptor and glycan PDB files and chain metadata.
For PLINDER events the local structure and the additional full receptor refer to
the same event. The latter is used for full-chain or clearance checks where
specified by the generation workflow. Metadata contains only chain mapping fields
required for preparation. Raw database dumps, excluded structures failing the
initial screen and third-party executables are not distributed.

`docking/{vina,vinacarb}/poses/<event_id>.npz` stores heavy-atom coordinates
(`coords`) and a JSON array (`rows`). Use `numpy.load(..., allow_pickle=False)`.
Eight Vina-Carb events failed coordinate checks; these pools are absent, not
zero-scored. Reference-derived fields in `rows` are evaluation targets and
diagnostics, not ranking inputs. No docking program is called when scoring these
assets. `--predictions` checks identifiers, targets and model scores against
the archive (absolute tolerance 0.0001 for scores), then recomputes Table 2.
Table 3 uses the original matched selections and per-event correlations for
all methods, even when fresh MIEN scores are supplied.
