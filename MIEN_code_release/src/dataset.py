from __future__ import annotations

import torch
import warnings
from pathlib import Path
from torch.utils.data import Dataset

from feature_schema import EDGE_DIM, N_LIGAND_FEATURES, N_PROTEIN_FEATURES
from features import build_graph


class MIENDataset(Dataset):
    def __init__(self, records, pdb_dir: Path, cache_dir: Path = None):
        self.records = records
        self.pdb_dir = Path(pdb_dir)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"{int(rec['cache_idx'])}.pt"
            if not cache_file.exists():
                raise RuntimeError(f"Missing cache entry: {cache_file}")
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Unable to accurately infer 'num_nodes'"
                )
                data = torch.load(cache_file, map_location="cpu")
            data.num_nodes = data.x_protein.size(0)
            if (
                data.x_protein.size(1) != N_PROTEIN_FEATURES
                or data.x_ligand.size(1) != N_LIGAND_FEATURES
                or data.edge_attr.size(1) != EDGE_DIM
            ):
                raise RuntimeError(
                    f"Cache feature dim mismatch for {cache_file}; "
                    "delete the cache and rerun `tools/build_balanced_pipeline.py` "
                    "or `src/make_dataset.py --cache`"
                )
            if (
                not hasattr(data, "pos")
                or data.pos is None
                or data.pos.dim() != 2
                or data.pos.size(0) != data.num_nodes
                or data.pos.size(1) != 3
            ):
                raise RuntimeError(
                    f"Cache missing pos for {cache_file}; rebuild cache with "
                    "`tools/build_balanced_pipeline.py`"
                )
        else:
            data = build_graph(self.pdb_dir / rec["file_name"])
            if data is None:
                raise RuntimeError(f"Failed to build graph for {rec['file_name']}")
        data.y = torch.tensor([rec["label"]], dtype=torch.float)
        data.sample_id = rec["file_name"]
        data.protein_id = rec["protein"]
        return data
