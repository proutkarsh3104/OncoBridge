"""OncoBridge-CMT: the four-modality cross-modal transformer backbone.

This is the Stage 1 pan-cancer classifier described in Section 2.3 of the
paper. Each modality (mRNA, CNV, mutation, methylation) is encoded
independently, exchanged through cross-modal attention, and fused into a
single patient embedding. In Stage 2 this backbone is reused with its
classifier head removed and its weights frozen (see
`oncobridge.models.drug_response`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

MODALITIES = ("mrna", "cnv", "mut", "meth")


class GeneImportanceLayer(nn.Module):
    """Per-gene learnable sigmoid gate (Equation 1).

    Each gene gets a learnable logit; the gate multiplies the raw gene
    value by sigmoid(logit). Initialized so gates start mostly open
    (sigmoid(1.5) ≈ 0.82) and are pushed toward 0 or 1 by the training
    signal as the model learns which genes are informative.
    """

    def __init__(self, num_genes: int, init_val: float = 1.5):
        super().__init__()
        self.logits = nn.Parameter(torch.full((num_genes,), init_val))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.logits)


class ModalityEncoder(nn.Module):
    """Single-modality encoder: gene gate -> token projection -> CNN
    compression -> transformer (Equations 2-4).

    Each scalar gene value is projected to `embed_dim`, treated as a
    token, and the resulting sequence is compressed with a strided 1D
    convolution before a pre-norm transformer models gene-gene
    interactions within the modality.
    """

    def __init__(
        self,
        num_genes: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        cnn_kernel: int,
        cnn_stride: int,
        ff_dim: int,
        dropout: float,
        gate_init: float = 1.5,
        use_grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_grad_checkpoint = use_grad_checkpoint

        self.gene_gate = GeneImportanceLayer(num_genes, init_val=gate_init)
        self.input_proj = nn.Linear(1, embed_dim)
        self.cnn = nn.Sequential(
            nn.Conv1d(
                embed_dim,
                embed_dim,
                kernel_size=cnn_kernel,
                stride=cnn_stride,
                padding=cnn_kernel // 2,
            ),
            nn.GELU(),
            nn.BatchNorm1d(embed_dim),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        compressed_len = (num_genes + cnn_kernel // 2 * 2 - cnn_kernel) // cnn_stride + 1 + 1
        self.pos_emb = nn.Parameter(torch.randn(1, compressed_len, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def _run_transformer(self, x: torch.Tensor) -> torch.Tensor:
        return self.transformer(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, num_genes)
        x = self.gene_gate(x).unsqueeze(-1)          # (B, G, 1)
        x = self.input_proj(x).transpose(1, 2)        # (B, E, G)
        x = self.cnn(x).transpose(1, 2)                # (B, G//stride, E)

        batch_size = x.size(0)
        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_emb[:, : x.size(1) + 1, :]

        if self.use_grad_checkpoint and self.training:
            x = grad_checkpoint(self._run_transformer, x, use_reentrant=False)
        else:
            x = self._run_transformer(x)

        return self.norm(x)  # (B, T+1, E)


class CrossModalAttention(nn.Module):
    """One layer of four-way cross-modal attention (Equations 5-7).

    Each modality forms queries from its own tokens and attends over the
    concatenated tokens of the other three, so information flows across
    all four molecular layers before fusion.
    """

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.cross_attns = nn.ModuleDict(
            {
                m: nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
                for m in MODALITIES
            }
        )
        self.q_norms = nn.ModuleDict({m: nn.LayerNorm(embed_dim) for m in MODALITIES})

        def make_ffn() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(embed_dim, ff_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ff_dim, embed_dim),
                nn.Dropout(dropout),
            )

        self.ffns = nn.ModuleDict({m: make_ffn() for m in MODALITIES})
        self.ffn_norms = nn.ModuleDict({m: nn.LayerNorm(embed_dim) for m in MODALITIES})

    def forward(
        self,
        mrna_seq: torch.Tensor,
        cnv_seq: torch.Tensor,
        mut_seq: torch.Tensor,
        meth_seq: torch.Tensor,
    ):
        seqs = {"mrna": mrna_seq, "cnv": cnv_seq, "mut": mut_seq, "meth": meth_seq}
        out = {}

        for modality, query_seq in seqs.items():
            context = torch.cat([s for k, s in seqs.items() if k != modality], dim=1)
            q = self.q_norms[modality](query_seq)
            attn_out, _ = self.cross_attns[modality](q, context, context, need_weights=False)
            residual = query_seq + attn_out
            out[modality] = residual + self.ffns[modality](self.ffn_norms[modality](residual))

        return out["mrna"], out["cnv"], out["mut"], out["meth"]


class GatedFusion(nn.Module):
    """Softmax-gated fusion of the four modality CLS tokens (Equation 8).

    A linear gate maps the concatenated CLS tokens to four per-sample
    weights; the fused embedding is their weighted average. Because the
    weights are per-sample, they can also be read out to interpret how
    much each modality contributed to a given tumor's prediction.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.gate = nn.Linear(embed_dim * 4, 4)

    def forward(self, cls_mrna, cls_cnv, cls_mut, cls_meth):
        concat = torch.cat([cls_mrna, cls_cnv, cls_mut, cls_meth], dim=-1)
        gates = F.softmax(self.gate(concat), dim=-1)
        fused = (
            gates[:, 0:1] * cls_mrna
            + gates[:, 1:2] * cls_cnv
            + gates[:, 2:3] * cls_mut
            + gates[:, 3:4] * cls_meth
        )
        return fused, gates


class OncoBridgeCMT(nn.Module):
    """OncoBridge cross-modal transformer (Stage 1 pan-cancer classifier).

    Encodes each of the four modalities independently, exchanges
    information through `num_cross_layers` cross-modal attention layers,
    fuses the resulting CLS tokens (Equation 8), and classifies the
    concatenated 5*embed_dim patient embedding (Equation 9).

    In Stage 2, `classifier` is replaced with `nn.Identity()` and the
    module is used purely as a frozen patient encoder.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        E = cfg["embed_dim"]
        H = cfg["num_heads"]
        num_layers = cfg["num_encoder_layers"]
        num_cross_layers = cfg["num_cross_layers"]
        kernel, stride = cfg["cnn_kernel"], cfg["cnn_stride"]
        ff_dim, dropout = cfg["ff_dim"], cfg["dropout"]
        gate_init = cfg["gate_init"]
        use_ckpt = cfg.get("use_grad_checkpoint", False)

        self.mrna_enc = ModalityEncoder(cfg["num_mrna_genes"], E, H, num_layers, kernel, stride, ff_dim, dropout, gate_init, use_ckpt)
        self.cnv_enc = ModalityEncoder(cfg["num_cnv_genes"], E, H, num_layers, kernel, stride, ff_dim, dropout, gate_init, use_ckpt)
        self.mut_enc = ModalityEncoder(cfg["num_mut_genes"], E, H, num_layers, kernel, stride, ff_dim, dropout, gate_init, use_ckpt)
        self.meth_enc = ModalityEncoder(cfg["num_meth_genes"], E, H, num_layers, kernel, stride, ff_dim, dropout, gate_init, use_ckpt)

        self.cross_layers = nn.ModuleList(
            [CrossModalAttention(E, H, ff_dim, dropout) for _ in range(num_cross_layers)]
        )
        self.fusion = GatedFusion(E)

        self.classifier = nn.Sequential(
            nn.LayerNorm(E * 5),
            nn.Linear(E * 5, E * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(E * 2, E),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(E, cfg["num_classes"]),
        )

    def forward(self, mrna, cnv, mut, meth):
        mrna_seq = self.mrna_enc(mrna)
        cnv_seq = self.cnv_enc(cnv)
        mut_seq = self.mut_enc(mut)
        meth_seq = self.meth_enc(meth)

        for layer in self.cross_layers:
            mrna_seq, cnv_seq, mut_seq, meth_seq = layer(mrna_seq, cnv_seq, mut_seq, meth_seq)

        cls_mrna, cls_cnv = mrna_seq[:, 0], cnv_seq[:, 0]
        cls_mut, cls_meth = mut_seq[:, 0], meth_seq[:, 0]

        fused, gates = self.fusion(cls_mrna, cls_cnv, cls_mut, cls_meth)
        combined = torch.cat([cls_mrna, cls_cnv, cls_mut, cls_meth, fused], dim=-1)
        return self.classifier(combined)
