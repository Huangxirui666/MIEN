"""Multiscale Interface Equivariant Network (MIEN) pose ranker."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_mean

from .graph_schema import EDGE_DIM, N_LIGAND_FEATURES, N_PROTEIN_FEATURES
from .contact_geometry import FEATURES
from .pocket import POCKET_DIM, RESIDUE_RADIUS
from .topology import gaussian_expansion


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (layers - 1) + [out_dim]
        blocks: list[nn.Module] = []
        for i in range(len(dims) - 1):
            blocks.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                blocks.extend([nn.LayerNorm(dims[i + 1]), nn.SiLU(), nn.Dropout(dropout)])
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EGNNLayer(nn.Module):
    """Equivariant message passing without self-attention.

    Coordinates are updated as a weighted sum of relative displacement vectors,
    so the transition is E(n)-equivariant by construction.  The compact graph
    contains no protein-protein edges; coordinate messages therefore propagate
    only through protein-glycan and glycan-glycan contacts.
    """

    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        dropout: float = 0.2,
        use_edge_attention: bool = False,
        use_coord_update: bool = True,
    ):
        super().__init__()
        self.edge_mlp = MLP(2 * hidden_dim + edge_dim + 1, hidden_dim, hidden_dim, 2, dropout)
        self.node_mlp = MLP(2 * hidden_dim, hidden_dim, hidden_dim, 2, dropout)
        self.coord_mlp = MLP(hidden_dim, hidden_dim, 1, 2, dropout)
        self.coord_scale = nn.Parameter(torch.tensor(0.05))
        self.use_coord_update = use_coord_update
        self.use_edge_attention = use_edge_attention
        self.att_mlp = MLP(2 * hidden_dim + edge_dim + 1, hidden_dim, 1, 2, dropout) if use_edge_attention else None

    def forward(self, h: torch.Tensor, pos: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index
        delta = pos[src] - pos[dst]
        d2 = (delta * delta).sum(dim=-1, keepdim=True)
        edge_input = torch.cat([h[src], h[dst], d2, edge_attr], dim=-1)
        mij = self.edge_mlp(edge_input)
        att = None
        if self.use_edge_attention and self.att_mlp is not None:
            # Local edge normalisation; no dense global attention matrix is formed.
            logits = self.att_mlp(edge_input)
            exp_logits = torch.exp(logits.clamp(-20.0, 20.0))
            denom = scatter_add(exp_logits, dst, dim=0, dim_size=h.size(0)).clamp_min(1e-8)
            att = exp_logits / denom[dst]
            mij = mij * att
        message = scatter_add(mij, dst, dim=0, dim_size=h.size(0))
        new_h = h + self.node_mlp(torch.cat([message, h], dim=-1))
        if self.use_coord_update:
            coord_weight = self.coord_scale * torch.tanh(self.coord_mlp(mij))
            coord_message = delta * coord_weight
            if att is not None:
                coord_message = coord_message * att
            new_pos = pos + scatter_add(coord_message, dst, dim=0, dim_size=h.size(0))
        else:
            new_pos = pos
        return new_h, new_pos


def _atom_pair_indices(atom_ids, inverse, counts):
    """Expand in sugar, original atom, then pocket residue order."""
    order = inverse.argsort(stable=True)
    groups = inverse[order]
    repeats = counts[groups]
    owners = torch.repeat_interleave(repeats)
    # Subtract each atom's expansion start, then add the sugar's pair start.
    offset = (counts.cumsum(0) - counts)[groups] - (repeats.cumsum(0) - repeats)
    pairs = torch.arange(len(owners), device=owners.device) + offset[owners]
    return atom_ids[order][owners], pairs


class PocketContext(nn.Module):
    """Fixed pocket messages with an optional sugar-orientation branch.

    The directional branch uses dot products between sugar-atom vectors and
    pocket-point vectors.  These are invariant to global rotation/translation,
    while changing when a sugar rotates around its own center.
    """

    def __init__(self, hidden, dropout, layers, directional=False):
        super().__init__()
        self.directional = bool(directional)
        self.embed = nn.Linear(POCKET_DIM, hidden)
        self.layers = nn.ModuleList(EGNNLayer(hidden, 16, dropout, use_coord_update=False)
                                    for _ in range(layers))
        self.norm = nn.LayerNorm(hidden)
        self.radial = MLP(34, 64, hidden, dropout=dropout)
        self.fuse = MLP(2 * hidden, hidden, hidden, dropout=dropout)
        if self.directional:
            # Per sugar-residue pair: pocket distance RBF, mean/max atom-
            # distance RBF, mean/max atom-to-pocket direction cosine, and type.
            # Atom statistics are reduced before the learned message, keeping
            # memory bounded when many poses share one training batch.
            self.directional_pair = MLP(hidden + 51, 64, hidden, dropout=dropout)
            self.directional_fuse = MLP(2 * hidden, hidden, hidden, dropout=dropout)

    def forward(self, h, batch):
        pocket = getattr(batch, 'pockets', None)
        if pocket is None:
            raise ValueError('Pocket model requires a shared graph per event')
        p = self.embed(pocket.x)
        src, dst = pocket.edge_index
        dist = (pocket.pos[src] - pocket.pos[dst]).norm(dim=1)
        edges = gaussian_expansion(dist, cutoff=RESIDUE_RADIUS)
        for layer in self.layers:
            p, _ = layer(p, pocket.pos / RESIDUE_RADIUS, pocket.edge_index, edges)
        p = self.norm(p)

        # Use the input coordinates, not learned displacements, for physical distances.
        lig = batch.ligand_mask.bool()
        atom_ids = torch.nonzero(lig, as_tuple=False).flatten()
        keys = torch.stack((batch.batch[atom_ids], batch.residue_index[atom_ids]), dim=1)
        sugars, inverse = torch.unique(keys, dim=0, return_inverse=True)
        centers = scatter_mean(batch.pos[atom_ids], inverse, dim=0, dim_size=len(sugars))
        features = scatter_mean(h[atom_ids], inverse, dim=0, dim_size=len(sugars))
        events = batch.pose_event[sugars[:, 0]]
        starts = pocket.ptr[events]
        counts = pocket.ptr[events + 1] - starts
        # Ragged Cartesian product restricted to the current event only.
        sugar = torch.arange(len(sugars), device=h.device).repeat_interleave(counts)
        residue = torch.arange(len(sugar), device=h.device) + (starts - counts.cumsum(0) + counts)[sugar]
        distances = [(centers[sugar] - xyz[residue]).norm(dim=1) for xyz in (pocket.pos, pocket.side)]
        radial = torch.cat([gaussian_expansion(d, cutoff=24.) for d in distances]
                           + [d[:, None] / 24. for d in distances], dim=1)
        context = scatter_mean(self.radial(radial) * p[residue], sugar, dim=0, dim_size=len(sugars))
        update = self.fuse(torch.cat((features, context), dim=1))
        result = h.clone()
        result[atom_ids] = h[atom_ids] + update[inverse]
        if self.directional:
            # Construct one pair per sugar residue and pocket point. Atom-level
            # distances/orientations are reduced before the MLP.
            point_type = torch.cat((
                torch.zeros(len(sugar), device=h.device),
                torch.ones(len(sugar), device=h.device),
            ))
            # The concatenation above is grouped by all C-alpha points then all
            # side-chain points, matching the two point arrays below.
            sugar_pair = torch.cat((sugar, sugar), dim=0)
            point = torch.cat((pocket.pos[residue], pocket.side[residue]), dim=0)
            residue = torch.cat((residue, residue), dim=0)
            sugar_centers = centers[sugar_pair]
            pocket_vec = point - sugar_centers
            pocket_dist = pocket_vec.norm(dim=1)

            atom_ids_expanded, pair_ids_expanded = _atom_pair_indices(atom_ids, inverse, counts)
            # Repeat for the C-alpha and side-chain point types.
            point_offset = len(sugar)
            atom_ids_expanded = torch.cat((atom_ids_expanded, atom_ids_expanded))
            pair_ids_expanded = torch.cat((pair_ids_expanded, pair_ids_expanded + point_offset))
            atom_vec = batch.pos[atom_ids_expanded] - sugar_centers[pair_ids_expanded]
            point_vec = point[pair_ids_expanded] - sugar_centers[pair_ids_expanded]
            atom_dist = (batch.pos[atom_ids_expanded] - point[pair_ids_expanded]).norm(dim=1)
            atom_norm = atom_vec.norm(dim=1).clamp_min(1e-6)
            point_norm = point_vec.norm(dim=1).clamp_min(1e-6)
            orientation = (atom_vec * point_vec).sum(dim=1) / (atom_norm * point_norm)
            atom_rbf = gaussian_expansion(atom_dist, cutoff=24.)
            mean_rbf = scatter_mean(atom_rbf, pair_ids_expanded, dim=0, dim_size=len(sugar_pair))
            max_rbf = torch.zeros_like(mean_rbf)
            max_rbf.scatter_reduce_(0, pair_ids_expanded[:, None].expand_as(atom_rbf), atom_rbf,
                                    reduce='amax', include_self=False)
            mean_cos = scatter_mean(orientation[:, None], pair_ids_expanded, dim=0, dim_size=len(sugar_pair))
            max_cos = torch.zeros_like(mean_cos)
            max_cos.scatter_reduce_(0, pair_ids_expanded[:, None], orientation[:, None],
                                    reduce='amax', include_self=False)
            pair_features = torch.cat((
                gaussian_expansion(pocket_dist, cutoff=24.), mean_rbf, max_rbf,
                mean_cos, max_cos, point_type[:, None],
            ), dim=1)
            pair_input = torch.cat((p[residue], pair_features), dim=1)
            messages = self.directional_pair(pair_input)
            directional_context = scatter_mean(messages, sugar_pair, dim=0, dim_size=len(sugars))
            directional_update = self.directional_fuse(torch.cat((features, directional_context), dim=1))
            result[atom_ids] = result[atom_ids] + directional_update[inverse]
        return result


class MIENRanker(nn.Module):
    """EGNN ranker with global, glycan, monosaccharide, and ring pools."""

    def __init__(
        self,
        *,
        n_protein_feats: int = N_PROTEIN_FEATURES,
        n_ligand_feats: int = N_LIGAND_FEATURES,
        edge_dim: int = EDGE_DIM,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.2,
        hierarchical: bool = True,
        use_edge_attention: bool = False,
        use_coord_update: bool = True,
        use_torsion_features: bool = True,
        use_contact_geometry: bool = False,
        pocket_layers: int | None = None,
        directional_pocket: bool = False,
        objective: str = "multitask",
    ):
        super().__init__()
        if pocket_layers is not None and pocket_layers < 0:
            raise ValueError('pocket_layers must be a non-negative integer or None')
        if directional_pocket and pocket_layers is None:
            raise ValueError('directional_pocket requires a fixed pocket branch')
        if objective not in {"multitask", "carve_mse", "rmsd2_bce", "rank", "rmsd_hits"}:
            raise ValueError(f"Unknown training objective: {objective}")
        self.config = {
            "objective": objective,
            "n_protein_feats": n_protein_feats,
            "n_ligand_feats": n_ligand_feats,
            "edge_dim": edge_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "hierarchical": hierarchical,
            "use_edge_attention": use_edge_attention,
            "use_coord_update": use_coord_update,
            "use_torsion_features": use_torsion_features,
            "use_contact_geometry": use_contact_geometry,
            "pocket_layers": pocket_layers,
            "directional_pocket": directional_pocket,
        }
        self.protein_emb = nn.Linear(n_protein_feats, hidden_dim)
        self.ligand_emb = nn.Linear(n_ligand_feats, hidden_dim)
        self.use_contact_geometry = use_contact_geometry
        message_edge_dim = edge_dim + (len(FEATURES) if use_contact_geometry else 0)
        self.layers = nn.ModuleList([
            EGNNLayer(
                hidden_dim,
                message_edge_dim,
                dropout,
                use_edge_attention=use_edge_attention,
                use_coord_update=use_coord_update,
            )
            for _ in range(num_layers)
        ])
        self.use_torsion_features = use_torsion_features
        self.hierarchical = hierarchical
        # base: global + ligand + ring-fragment; hierarchical adds monosaccharide pooling
        pool_dim = (4 if hierarchical else 3) * hidden_dim
        self.head = MLP(pool_dim, hidden_dim, 8 if objective == "multitask" else 1, layers=2, dropout=dropout)
        self.hit_bias = nn.Parameter(torch.zeros(3)) if objective == "rmsd_hits" else None
        self.pocket = None if pocket_layers is None else PocketContext(
            hidden_dim, dropout, pocket_layers, directional=directional_pocket,
        )

    @staticmethod
    def _group_pool(
        values: torch.Tensor,
        group_key: torch.Tensor,
        n_groups: int,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        keys, inverse = torch.unique(group_key, return_inverse=True)
        pooled = scatter_mean(values, inverse, dim=0, dim_size=len(keys))
        graph_ids = torch.div(keys, n_groups, rounding_mode="floor")
        return scatter_mean(pooled, graph_ids, dim=0, dim_size=num_graphs)

    def forward(self, batch) -> dict[str, torch.Tensor]:
        h_prot = self.protein_emb(batch.x_protein)
        h_lig = self.ligand_emb(batch.x_ligand)
        h = h_prot * batch.protein_mask.unsqueeze(-1) + h_lig * batch.ligand_mask.unsqueeze(-1)
        pos = batch.pos
        edge_attr = batch.edge_attr
        if not self.use_torsion_features:
            edge_attr = edge_attr.clone()
            edge_attr[:, -4:] = 0.0
        if self.use_contact_geometry:
            geometry = getattr(batch, 'contact_geometry', None)
            if geometry is None or geometry.shape != (len(edge_attr), len(FEATURES)):
                raise ValueError(
                    'Expected contact geometry in the graph cache; rebuild the cache '
                    'with contact geometry enabled.'
                )
            edge_attr = torch.cat([edge_attr, geometry], dim=-1)
        for layer in self.layers:
            h, pos = layer(h, pos, batch.edge_index, edge_attr)
        if self.pocket is not None:
            h = self.pocket(h, batch)

        num_graphs = int(batch.num_graphs)
        graph_batch = batch.batch
        global_pool = scatter_mean(h, graph_batch, dim=0, dim_size=num_graphs)
        lig_mask = batch.ligand_mask.bool()
        ligand_pool = scatter_mean(h[lig_mask], graph_batch[lig_mask], dim=0, dim_size=num_graphs)
        pooled = [global_pool, ligand_pool]

        if self.hierarchical:
            residue_index = batch.residue_index.long()
            res_valid = lig_mask & (residue_index >= 0)
            if res_valid.any():
                n_res = int(residue_index[res_valid].max().item()) + 1
                res_key = graph_batch[res_valid] * n_res + residue_index[res_valid]
                residue_pool = self._group_pool(h[res_valid], res_key, n_res, graph_batch[res_valid], num_graphs)
            else:
                residue_pool = ligand_pool
            pooled.append(residue_pool)

        fragment_index = batch.fragment_index.long()
        frag_valid = lig_mask & (fragment_index >= 0)
        if frag_valid.any():
            n_frag = int(fragment_index[frag_valid].max().item()) + 1
            frag_key = graph_batch[frag_valid] * n_frag + fragment_index[frag_valid]
            fragment_pool = self._group_pool(h[frag_valid], frag_key, n_frag, graph_batch[frag_valid], num_graphs)
        else:
            fragment_pool = ligand_pool
        pooled.append(fragment_pool)

        z = self.head(torch.cat(pooled, dim=-1))
        rank_objective = self.config["objective"] in {"rank", "rmsd_hits"}
        output = {
            "raw": z,
            "quality_logit": z[:, 0],
            "quality": z[:, 0] if rank_objective else torch.sigmoid(z[:, 0]),
            "updated_pos": pos,
        }
        if self.hit_bias is not None:
            output["hit_logits"] = z[:, 0].unsqueeze(1) + self.hit_bias.unsqueeze(0)
        if self.config["objective"] != "multitask":
            return output
        return {
            **output,
            "fnat": torch.sigmoid(z[:, 1]),
            "ormsd": F.softplus(z[:, 2]),
            "irmsd": F.softplus(z[:, 3]),
            "class_logits": z[:, 4:8],
        }

    def ranking_score(self, output: dict[str, torch.Tensor]) -> torch.Tensor:
        return output["quality"]


def model_from_config(config: dict[str, Any] | None = None) -> MIENRanker:
    cfg = {} if config is None else dict(config)
    return MIENRanker(**cfg)
