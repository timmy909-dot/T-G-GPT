
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block083(nn.Module):
    def __init__(self, embed_dim=128, heads=4):
        super().__init__()

        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim,
            heads,
            batch_first=True
        )

        self.ln2 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, x):
        seq_len = x.size(1)

        mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        normalized = self.ln1(x)

        attended, _ = self.attn(
            normalized,
            normalized,
            normalized,
            attn_mask=mask,
            need_weights=False
        )

        x = x + attended
        x = x + self.mlp(self.ln2(x))

        return x


class TGGPT083(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        heads=4,
        layers=2,
        block_size=128
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, embed_dim
        )

        self.position_embedding = nn.Embedding(
            block_size, embed_dim
        )

        self.blocks = nn.Sequential(
            *[
                Block083(embed_dim, heads)
                for _ in range(layers)
            ]
        )

        self.final_ln = nn.LayerNorm(embed_dim)

        self.output = nn.Linear(
            embed_dim, vocab_size
        )

    def forward(self, idx):
        batch_size, seq_len = idx.shape

        positions = torch.arange(
            seq_len, device=idx.device
        )

        x = (
            self.token_embedding(idx)
            + self.position_embedding(positions)
        )

        x = self.blocks(x)
        x = self.final_ln(x)

        return self.output(x)
