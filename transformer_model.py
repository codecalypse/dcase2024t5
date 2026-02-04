import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class TransformerConfig:
    d_model: int
    n_heads: int
    ffn_dim: int
    dropout: float = 0.1


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 10000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class EncoderBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ffn_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_dim, cfg.d_model),
        )
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ffn_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_dim, cfg.d_model),
        )
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.norm3 = nn.LayerNorm(cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        attn_out, _ = self.cross_attn(x, memory, memory)
        x = self.norm2(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))
        return x


class Encoder(nn.Module):
    def __init__(self, cfg: TransformerConfig, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([EncoderBlock(cfg) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class Decoder(nn.Module):
    def __init__(self, cfg: TransformerConfig, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([DecoderBlock(cfg) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, memory)
        return x


class EncoderDecoderTransformer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        num_classes: int,
        dropout: float = 0.1,
        use_positional_encoding: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        cfg = TransformerConfig(d_model=d_model, n_heads=n_heads, ffn_dim=ffn_dim, dropout=dropout)
        self.pos_enc = SinusoidalPositionalEncoding(d_model) if use_positional_encoding else None
        self.encoder = Encoder(cfg, num_layers=num_encoder_layers)
        self.decoder = Decoder(cfg, num_layers=num_decoder_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, enc_in: torch.Tensor, dec_in: torch.Tensor) -> torch.Tensor:
        # enc_in: (batch, n, d_model), dec_in: (batch, n, d_model)
        if self.pos_enc is not None:
            enc_in = self.pos_enc(enc_in)
            dec_in = self.pos_enc(dec_in)
        memory = self.encoder(enc_in)
        out = self.decoder(dec_in, memory)
        logits = self.classifier(out)  # (batch, n, num_classes)
        return logits


class TorchTransformerClassifier(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        num_classes: int,
        dropout: float = 0.1,
        use_positional_encoding: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.pos_enc = SinusoidalPositionalEncoding(d_model) if use_positional_encoding else None
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=n_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, enc_in: torch.Tensor, dec_in: torch.Tensor) -> torch.Tensor:
        # enc_in: (batch, src_len, d_model), dec_in: (batch, tgt_len, d_model)
        if enc_in.ndim != 3 or dec_in.ndim != 3:
            raise ValueError("enc_in and dec_in must be 3D tensors")
        if enc_in.size(0) != dec_in.size(0):
            raise ValueError("enc_in and dec_in must have the same batch size")
        if self.pos_enc is not None:
            enc_in = self.pos_enc(enc_in)
            dec_in = self.pos_enc(dec_in)
        out = self.transformer(src=enc_in, tgt=dec_in)
        logits = self.classifier(out)
        return logits

