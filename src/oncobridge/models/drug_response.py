"""Stage 2: drug-response regression on top of the frozen OncoBridge-CMT
backbone (Section 2.4 of the paper).

The pretrained Stage 1 encoder supplies a 1,920-dim patient embedding for
each cell line. Drugs are encoded by a dual-branch module (ChemBERTa +
Morgan fingerprint), and a cross-attention fusion layer combines the drug
and patient embeddings before a small regression head predicts ln(IC50).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class ChemBERTaDrugEncoder(nn.Module):
    """Dual-branch drug encoder (Section 2.4, Equation 10).

    Branch 1 passes the canonical SMILES string through ChemBERTa-77M and
    projects its CLS token. Branch 2 projects a 1,024-bit ECFP4 Morgan
    fingerprint. The two half-dimensional projections are concatenated
    and passed through a final fusion layer to produce the drug
    embedding.

    ChemBERTa captures SMILES-level semantics, while the Morgan
    fingerprint is substructure-based and invariant to SMILES notation;
    combining both gives the encoder a semantic and a structural view of
    each molecule.
    """

    def __init__(
        self,
        model_name: str,
        drug_embed_dim: int,
        freeze_n_layers: int = 6,
        dropout: float = 0.1,
        morgan_dim: int = 1024,
    ):
        super().__init__()
        assert drug_embed_dim % 2 == 0, "drug_embed_dim must be even"
        half_dim = drug_embed_dim // 2

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        for p in self.encoder.embeddings.parameters():
            p.requires_grad = False
        for i, layer in enumerate(self.encoder.encoder.layer):
            if i < freeze_n_layers:
                for p in layer.parameters():
                    p.requires_grad = False

        self.smiles_proj = nn.Sequential(
            nn.Linear(hidden_size, half_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(half_dim),
        )
        self.morgan_proj = nn.Sequential(
            nn.Linear(morgan_dim, half_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(half_dim),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(drug_embed_dim, drug_embed_dim),
            nn.LayerNorm(drug_embed_dim),
        )
        self.drug_embed_dim = drug_embed_dim

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, morgan_fp: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        smiles_emb = self.smiles_proj(out.last_hidden_state[:, 0, :])
        morgan_emb = self.morgan_proj(morgan_fp)
        combined = torch.cat([smiles_emb, morgan_emb], dim=-1)
        return self.fusion_proj(combined)


class DrugPatientCrossAttention(nn.Module):
    """Cross-attention fusion of drug and patient embeddings (Equations 11-13).

    The patient embedding (1,920-dim) is viewed as five 384-dim tokens
    (the four modality CLS tokens plus the fused token). The drug
    embedding forms the query and attends over these five tokens, so
    different compounds draw on different parts of the tumor
    representation while the backbone itself stays frozen.
    """

    def __init__(
        self,
        patient_dim: int,
        drug_embed_dim: int,
        embed_dim: int,
        num_heads: int,
        dropout: float,
        output_dim: int,
    ):
        super().__init__()
        assert patient_dim % embed_dim == 0
        self.n_patient_tokens = patient_dim // embed_dim
        self.embed_dim = embed_dim

        self.drug_proj = nn.Sequential(nn.Linear(drug_embed_dim, embed_dim), nn.LayerNorm(embed_dim))
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(embed_dim)

        combined_dim = embed_dim + drug_embed_dim
        self.output_mlp = nn.Sequential(
            nn.Linear(combined_dim, combined_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(combined_dim // 2, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, patient_embed: torch.Tensor, drug_embed: torch.Tensor):
        batch_size = patient_embed.size(0)
        patient_tokens = patient_embed.view(batch_size, self.n_patient_tokens, self.embed_dim)
        drug_query = self.drug_proj(drug_embed).unsqueeze(1)

        attn_out, attn_weights = self.cross_attn(drug_query, patient_tokens, patient_tokens, need_weights=True)
        attn_out = self.attn_norm(drug_query + attn_out)
        refined = self.ffn_norm(attn_out + self.ffn(attn_out))

        combined = torch.cat([refined.squeeze(1), drug_embed], dim=-1)
        return self.output_mlp(combined), attn_weights


class OncoBridgeDrugResponse(nn.Module):
    """Full Stage 2 model: frozen backbone + drug encoder + cross-attention
    fusion + regression head, predicting ln(IC50).
    """

    def __init__(self, backbone: nn.Module, cfg: dict):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = True

        patient_dim = cfg["embed_dim"] * 5  # 4 modality CLS tokens + fused token

        self.drug_encoder = ChemBERTaDrugEncoder(
            cfg["chemberta_model"],
            cfg["chemberta_dim"],
            cfg["chemberta_freeze_layers"],
            cfg["fusion_dropout"],
            cfg["morgan_dim"],
        )

        fusion_out_dim = 512
        self.fusion = DrugPatientCrossAttention(
            patient_dim=patient_dim,
            drug_embed_dim=cfg["chemberta_dim"],
            embed_dim=cfg["embed_dim"],
            num_heads=cfg["fusion_heads"],
            dropout=cfg["fusion_dropout"],
            output_dim=fusion_out_dim,
        )

        self.regression_head = nn.Sequential(
            nn.LayerNorm(fusion_out_dim),
            nn.Linear(fusion_out_dim, 256),
            nn.GELU(),
            nn.Dropout(cfg["fusion_dropout"]),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(cfg["fusion_dropout"]),
            nn.Linear(64, 1),
        )

    def forward(self, mrna, cnv, mut, meth, input_ids, attention_mask, morgan_fp):
        if self.freeze_backbone:
            with torch.no_grad():
                patient_embed = self.backbone(mrna, cnv, mut, meth)
        else:
            patient_embed = self.backbone(mrna, cnv, mut, meth)

        drug_embed = self.drug_encoder(input_ids, attention_mask, morgan_fp)
        fused, _ = self.fusion(patient_embed, drug_embed)
        return self.regression_head(fused)
