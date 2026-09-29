from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_scatter import scatter_add, scatter_mean

from feature_schema import EDGE_DIM, N_LIGAND_FEATURES, N_PROTEIN_FEATURES


def migrate_state_dict(state_dict, n_protein_feats=None, n_ligand_feats=None):
    """Load the legacy one-constant-column embedding into the v2 schema.

    The v2 node vectors do not contain a constant channel because the linear
    layer already has a bias.  For an old checkpoint with a one-column node
    embedding, the old constant contribution is folded into the bias and all
    new chemistry columns start at zero.  This preserves the old function
    exactly and lets it be fine-tuned on the new layout.

    Checkpoints with the old 26/44-column node layout or the old 51-column edge
    layout cannot be mapped exactly because the edge distance expansion has
    changed.  They raise a clear error and must be retrained from scratch.
    """
    state = dict(state_dict)
    n_protein_feats = n_protein_feats or N_PROTEIN_FEATURES
    n_ligand_feats = n_ligand_feats or N_LIGAND_FEATURES
    for key, new_dim in (
        ("protein_emb.weight", n_protein_feats),
        ("ligand_emb.weight", n_ligand_feats),
    ):
        weight = state.get(key)
        if weight is None or weight.dim() != 2:
            continue
        if weight.size(1) == new_dim:
            continue
        if weight.size(1) != 1:
            raise ValueError(
                f"Checkpoint {key} has {weight.size(1)} input columns but the "
                f"current schema expects {new_dim}.  The v2 feature layout is "
                "not backward compatible; retrain from scratch."
            )
        bias_key = key.rsplit(".", 1)[0] + ".bias"
        if bias_key in state and state[bias_key].numel() == weight.size(0):
            state[bias_key] = state[bias_key] + weight[:, 0]
        expanded = torch.zeros(
            weight.size(0), new_dim, dtype=weight.dtype, device=weight.device
        )
        state[key] = expanded
    return state


def load_checkpoint(model, checkpoint, map_location="cpu"):
    """Load a checkpoint, including old 1-D node-feature checkpoints."""
    if isinstance(checkpoint, (str, Path)):
        state = torch.load(checkpoint, map_location=map_location)
    else:
        state = checkpoint
    if state is None:
        raise RuntimeError(f"Checkpoint does not contain a state_dict: {checkpoint}")
    state = migrate_state_dict(
        state,
        n_protein_feats=model.protein_emb.in_features,
        n_ligand_feats=model.ligand_emb.in_features,
    )
    expected = model.state_dict()
    for key, value in expected.items():
        if key in state and tuple(state[key].shape) != tuple(value.shape):
            raise RuntimeError(
                f"Checkpoint tensor {key} has shape {tuple(state[key].shape)}, "
                f"but the current model expects {tuple(value.shape)}. "
                "The v2 feature layout is not backward compatible; retrain "
                "from scratch or use a checkpoint saved with this schema."
            )
    model.load_state_dict(state)
    return model


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.2):
        super().__init__()
        layers = []
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class EGNNLayer(nn.Module):
    """EGNN layer with equivariant coordinate updates.

    The graph intentionally has no protein-protein edges. Coordinate updates
    therefore move only atoms that participate in protein-sugar or sugar-sugar
    edges; isolated protein atoms keep their input coordinates.
    """

    def __init__(self, hidden_dim, edge_dim, dropout=0.2,
                 use_edge_attention=False):
        super().__init__()
        self.edge_mlp = MLP(
            2 * hidden_dim + edge_dim + 1, hidden_dim, hidden_dim,
            num_layers=2, dropout=dropout,
        )
        self.node_mlp = MLP(
            2 * hidden_dim, hidden_dim, hidden_dim,
            num_layers=2, dropout=dropout,
        )
        self.coord_mlp = MLP(
            hidden_dim, hidden_dim, 1,
            num_layers=2, dropout=dropout,
        )
        self.coord_scale = nn.Parameter(torch.tensor(0.05))
        self.use_edge_attention = use_edge_attention
        if use_edge_attention:
            self.att_mlp = MLP(
                2 * hidden_dim + edge_dim + 1, hidden_dim, 1,
                num_layers=2, dropout=dropout,
            )

    def forward(self, x, pos, edge_index, edge_attr):
        src, dst = edge_index
        delta = pos[src] - pos[dst]
        d2 = (delta * delta).sum(-1, keepdim=True)
        edge_input = torch.cat([x[src], x[dst], d2, edge_attr], dim=-1)
        mij = self.edge_mlp(edge_input)
        att = None
        if self.use_edge_attention:
            att_logit = self.att_mlp(edge_input)
            exp_att = torch.exp(att_logit)
            denom_node = scatter_add(
                exp_att, dst, dim=0, dim_size=x.size(0)
            )
            att = exp_att / (denom_node[dst] + 1e-8)
            mij = mij * att
        mi = scatter_add(mij, dst, dim=0, dim_size=x.size(0))
        out_h = x + self.node_mlp(torch.cat([mi, x], dim=-1))

        coord_w = self.coord_mlp(mij)
        coord_w = self.coord_scale * torch.tanh(coord_w)
        coord_delta = delta * coord_w
        if att is not None:
            coord_delta = coord_delta * att
        new_pos = pos + scatter_add(
            coord_delta, dst, dim=0, dim_size=x.size(0)
        )
        return out_h, new_pos


class StructureOnlyEGNN(nn.Module):
    """Structure-only protein-glycan binding classifier.

    Protein atom embeddings and ligand atom embeddings are combined by masks,
    processed by several EGNN layers, then pooled with global mean + ligand
    mean before the classification head.
    """

    def __init__(
        self,
        n_protein_feats=N_PROTEIN_FEATURES,
        n_ligand_feats=N_LIGAND_FEATURES,
        edge_dim=EDGE_DIM,
        hidden_dim=128,
        num_layers=3,
        dropout=0.2,
        use_fragments=True,
        use_edge_attention=False,
    ):
        super().__init__()
        self.protein_emb = nn.Linear(n_protein_feats, hidden_dim)
        self.ligand_emb = nn.Linear(n_ligand_feats, hidden_dim)
        self.layers = nn.ModuleList(
            [
                EGNNLayer(
                    hidden_dim, edge_dim, dropout,
                    use_edge_attention=use_edge_attention,
                )
                for _ in range(num_layers)
            ]
        )
        head_in = 3 * hidden_dim if use_fragments else 2 * hidden_dim
        self.head = MLP(
            head_in, hidden_dim, 1, num_layers=2, dropout=dropout
        )
        self.use_fragments = use_fragments

    def forward(self, data):
        h_protein = self.protein_emb(data.x_protein)
        h_ligand = self.ligand_emb(data.x_ligand)
        h = h_protein * data.protein_mask.unsqueeze(1) + h_ligand * data.ligand_mask.unsqueeze(1)
        pos = data.pos
        for layer in self.layers:
            h, pos = layer(h, pos, data.edge_index, data.edge_attr)

        batch = data.batch
        global_pool = scatter_mean(h, batch, dim=0)

        ligand_sum = scatter_add(h * data.ligand_mask.unsqueeze(1), batch, dim=0)
        ligand_count = scatter_add(
            data.ligand_mask.unsqueeze(1), batch, dim=0
        ).clamp(min=1)
        ligand_pool = ligand_sum / ligand_count

        pooled = [global_pool, ligand_pool]
        if self.use_fragments and hasattr(data, "fragment_index"):
            lig_mask = data.ligand_mask.bool()
            frag = data.fragment_index[lig_mask]
            h_lig = h[lig_mask]
            if frag.numel() > 0 and int(frag.max()) >= 0:
                lig_batch = batch[lig_mask]
                n_frag = int(frag.max()) + 1
                frag_key = lig_batch * n_frag + frag
                keys, inverse = torch.unique(frag_key, return_inverse=True)
                frag_emb = scatter_mean(h_lig, inverse, dim=0)
                graph_of_key = keys // n_frag
                frag_pool = scatter_mean(frag_emb, graph_of_key, dim=0)
                pooled.append(frag_pool)
            else:
                pooled.append(ligand_pool)
        out = self.head(torch.cat(pooled, dim=-1))
        return out.squeeze(-1)
