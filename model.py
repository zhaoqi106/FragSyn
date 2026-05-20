import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv
from torch_geometric.utils import softmax, scatter


class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class PharmOnlyEncoderLayer(nn.Module):
    def __init__(self, hidden_dim, dropout=0.2):
        super().__init__()
        self.pharm_nn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.conv = GINEConv(self.pharm_nn, edge_dim=hidden_dim, train_eps=True)

        self.pharm_norm1 = nn.LayerNorm(hidden_dim)
        self.pharm_norm2 = nn.LayerNorm(hidden_dim)

        self.pharm_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, pharm_x, pharm_edge_index, pharm_edge_attr):
        new_pharm = self.conv(pharm_x, pharm_edge_index, pharm_edge_attr)
        pharm_x = self.pharm_norm1(pharm_x + self.dropout(new_pharm))
        pharm_x = self.pharm_norm2(pharm_x + self.dropout(self.pharm_ffn(pharm_x)))
        return pharm_x


class AttentivePool(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.gate = nn.Linear(hidden_dim, 1)

    def forward(self, x, batch):
        score = self.gate(x).view(-1)
        alpha = softmax(score, batch)
        return scatter(alpha.unsqueeze(-1) * x, batch, dim=0, reduce='sum')


class DrugGraphEncoder(nn.Module):
    def __init__(self, pharm_in_dim, reac_in_dim, hidden_dim=256, num_layers=3, dropout=0.2):
        super().__init__()

        self.pharm_proj = nn.Sequential(
            nn.Linear(pharm_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.reac_proj = nn.Sequential(
            nn.Linear(reac_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.layers = nn.ModuleList([
            PharmOnlyEncoderLayer(hidden_dim=hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.pharm_pool = AttentivePool(hidden_dim)

        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, batch_data):
        pharm_x = self.pharm_proj(batch_data['pharm'].x)
        pharm_edge_index = batch_data['pharm', 'react', 'pharm'].edge_index
        pharm_edge_attr = self.reac_proj(batch_data['pharm', 'react', 'pharm'].edge_attr)

        for layer in self.layers:
            pharm_x = layer(pharm_x, pharm_edge_index, pharm_edge_attr)

        pharm_pool = self.pharm_pool(pharm_x, batch_data['pharm'].batch)
        return self.readout(pharm_pool)


class CellEncoder(nn.Module):
    def __init__(self, cell1_dim, cell2_dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.cell1_branch = MLPBlock(cell1_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.cell2_branch = MLPBlock(cell2_dim, hidden_dim, hidden_dim, dropout=dropout)

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

        self.refine = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, cell1, cell2):
        cell1 = F.normalize(cell1, p=2, dim=1)
        cell2 = F.normalize(cell2, p=2, dim=1)

        h1 = self.cell1_branch(cell1)
        h2 = self.cell2_branch(cell2)

        gate = self.gate(torch.cat([h1, h2], dim=-1))
        fused = gate * h1 + (1.0 - gate) * h2
        return fused + self.refine(fused)


class PairFusionHead(nn.Module):
    def __init__(self, hidden_dim=256, n_output=2, dropout=0.2):
        super().__init__()

        self.pair_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.cell_gate_d1 = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.cell_gate_d2 = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

        fusion_in_dim = hidden_dim * 7
        self.pred = nn.Sequential(
            nn.Linear(fusion_in_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_output),
        )

    def forward(self, d1, d2, cell):
        pair_base = torch.cat(
            [
                d1 * d2,
                torch.abs(d1 - d2),
                d1 + d2,
                torch.max(d1, d2),
            ],
            dim=-1,
        )
        pair_emb = self.pair_mlp(pair_base)

        gate1 = self.cell_gate_d1(torch.cat([d1, cell], dim=-1))
        gate2 = self.cell_gate_d2(torch.cat([d2, cell], dim=-1))

        d1_cond = gate1 * d1 + (1.0 - gate1) * cell
        d2_cond = gate2 * d2 + (1.0 - gate2) * cell
        pair_cond = (d1_cond + d2_cond + pair_emb) / 3.0

        fusion = torch.cat(
            [
                d1,
                d2,
                cell,
                pair_emb,
                d1_cond,
                d2_cond,
                pair_cond,
            ],
            dim=-1,
        )
        fusion = F.normalize(fusion, p=2, dim=1)
        return self.pred(fusion)


class FragSyn(nn.Module):
    def __init__(
        self,
        n_output=2,
        pharm_in_dim=194,
        reac_in_dim=34,
        cell1_dim=0,
        cell2_dim=0,
        hidden_dim=256,
        num_layers=3,
        dropout=0.2,
    ):
        super().__init__()

        self.drug_encoder = DrugGraphEncoder(
            pharm_in_dim=pharm_in_dim,
            reac_in_dim=reac_in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

        self.cell_encoder = CellEncoder(
            cell1_dim=cell1_dim,
            cell2_dim=cell2_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.head = PairFusionHead(
            hidden_dim=hidden_dim,
            n_output=n_output,
            dropout=dropout,
        )

        self.initialize_weights()

    def initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm) and module.elementwise_affine:
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, data1, data2):
        device = next(self.parameters()).device

        drug1_emb = self.drug_encoder(data1)
        drug2_emb = self.drug_encoder(data2)

        cell1 = data1.cell1.float().to(device)
        cell2 = data1.cell2.float().to(device)

        if cell1.dim() > 2:
            cell1 = cell1.view(cell1.size(0), -1)
        if cell2.dim() > 2:
            cell2 = cell2.view(cell2.size(0), -1)

        cell_emb = self.cell_encoder(cell1, cell2)
        return self.head(drug1_emb, drug2_emb, cell_emb)