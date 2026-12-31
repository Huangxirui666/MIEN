# 6F8N Inference Example

This example contains one test event from PDB 6F8N with glycan
`GlcNAc(b1-4)GlcNAc` and event identifier
`E1d150771256364178a9f`.

Files:

- `reference_complex.pdb`: experimental protein-glycan complex.
- `receptor.pdb`: receptor-only structure.
- `reference_glycan.pdb`: experimental glycan reference.
- `candidates/candidate_01.pdb` to `candidate_20.pdb`: 20 Vina-Carb poses in
  engine rank order.
- `vinacarb_candidate_metadata.json`: docking scores, quality labels, validity,
  and contact summaries for the 20 candidates.
- `expected_ranking.csv`: expected MIEN ensemble order and scores.

`expected_ranking.csv` keeps `candidate_id` equal to the candidate PDB stem and
also records the archived identifier in `source_candidate_id`.

Run inference from the repository root:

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
  --device cpu \
  --batch-size 20
```

The expected Top-1 candidate is `candidate_02` with ensemble score
`5.57684310277303`. Scores reproduced from PDB coordinates agree with the
archived benchmark scores to `1e-5`.

