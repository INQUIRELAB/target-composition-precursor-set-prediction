"""Target-composition-only autoregressive precursor-set generator.

The encoder input is a single standardized 264-dimensional target-composition vector,
projected to one memory token. There are no precursor-feature inputs, retrieval
context, structure encoder or auxiliary heads: every parameter lies on the path from
the target vector to the next-token logits.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import InitConfig, ModelConfig
from .sequences import TokenSpec

# Structural facts fixed by this module (recorded verbatim in the resolved protocol).
ARCHITECTURE = {
    "input": "standardized 264-dimensional target-composition vector only",
    "target_projection": "Linear(input_dim, d_model) to one encoder memory token",
    "encoder": "nn.TransformerEncoder of nn.TransformerEncoderLayer (batch_first, no final norm, no nested tensor)",
    "decoder": "nn.TransformerDecoder of nn.TransformerDecoderLayer (batch_first, no final norm), causal self-attention",
    "decoder_key_padding": "PAD positions of the decoder input are masked in self-attention",
    "token_embedding": "Embedding(vocab_size, d_model, padding_idx=PAD, no max_norm, dense gradients) "
                       "scaled by sqrt(d_model)",
    "memory_masks": "none (one unpadded memory token)",
    "positional_encoding": "fixed sinusoidal (base 10000) over max_total_length positions, followed by dropout",
    "output_head": "Linear(d_model, vocab_size) next-token logits",
    "precision": "float32",
}


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class TargetCompositionGenerator(nn.Module):
    def __init__(self, input_dim: int, spec: TokenSpec, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.input_dim = input_dim
        self.spec = spec
        self.d_model = cfg.d_model
        layer_kwargs = dict(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation=cfg.activation,
            layer_norm_eps=cfg.layer_norm_eps,
            batch_first=True,
            norm_first=cfg.norm_first,
            bias=True,
        )
        self.target_proj = nn.Linear(input_dim, cfg.d_model, bias=True)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer_kwargs),
            num_layers=cfg.num_encoder_layers,
            norm=None,
            enable_nested_tensor=False,
            mask_check=True,
        )
        self.embedding = nn.Embedding(
            spec.vocab_size,
            cfg.d_model,
            padding_idx=spec.pad_id,
            max_norm=None,
            scale_grad_by_freq=False,
            sparse=False,
        )
        self.pos_encoder = SinusoidalPositionalEncoding(cfg.d_model, spec.max_total_length, cfg.dropout)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**layer_kwargs),
            num_layers=cfg.num_decoder_layers,
            norm=None,
        )
        self.fc_out = nn.Linear(cfg.d_model, spec.vocab_size, bias=True)

    def encode(self, target_features: torch.Tensor) -> torch.Tensor:
        if target_features.dim() != 2 or target_features.size(1) != self.input_dim:
            raise ValueError(f"expected target features (B, {self.input_dim}), got {tuple(target_features.shape)}")
        return self.encoder(self.target_proj(target_features).unsqueeze(1))

    def decode(self, decoder_input: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        length = decoder_input.size(1)
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=decoder_input.device), diagonal=1
        )
        x = self.pos_encoder(self.embedding(decoder_input) * math.sqrt(self.d_model))
        out = self.decoder(
            x,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=decoder_input == self.spec.pad_id,
            tgt_is_causal=True,
        )
        return self.fc_out(out)

    def forward(self, target_features: torch.Tensor, decoder_input: torch.Tensor) -> torch.Tensor:
        """Return next-token logits of shape (B, T, vocab_size)."""
        if decoder_input.dim() != 2 or decoder_input.size(0) != target_features.size(0):
            raise ValueError("decoder_input must be (B, T) with the same batch size as the features")
        if decoder_input.size(1) > self.spec.max_total_length - 1:
            raise ValueError("decoder_input is longer than max_total_length - 1")
        return self.decode(decoder_input, self.encode(target_features))


@torch.no_grad()
def initialize_parameters(model: nn.Module, cfg: InitConfig, generator: torch.Generator) -> dict[str, str]:
    """Draw every parameter from `generator` by an explicit rule; return the rule per parameter.

    Parameters are visited in `named_modules` order, so the draw sequence is fixed. Each
    layer gets its own draw, unlike the deep-copied defaults of nn.TransformerEncoder and
    nn.TransformerDecoder, which start every layer with identical weights. Raises if any
    parameter is not covered by a rule or is covered twice.
    """
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("initialize on CPU before moving the model to a device")
    rules: dict[str, str] = {}

    def assign(name: str, rule: str) -> None:
        if name in rules:
            raise RuntimeError(f"parameter {name} initialized twice")
        rules[name] = rule

    def xavier(name: str, tensor: torch.Tensor) -> None:
        nn.init.xavier_uniform_(tensor, gain=cfg.matrix_gain, generator=generator)
        assign(name, f"xavier_uniform(gain={cfg.matrix_gain})")

    def zeros(name: str, tensor: torch.Tensor) -> None:
        nn.init.zeros_(tensor)
        assign(name, "zeros")

    for prefix, module in model.named_modules():
        dot = f"{prefix}." if prefix else ""
        if isinstance(module, nn.MultiheadAttention):
            if not module._qkv_same_embed_dim or module.bias_k is not None or module.bias_v is not None:
                raise RuntimeError(f"{prefix}: unsupported attention parameterisation")
            xavier(f"{dot}in_proj_weight", module.in_proj_weight)
            zeros(f"{dot}in_proj_bias", module.in_proj_bias)
        elif isinstance(module, nn.Linear):
            xavier(f"{dot}weight", module.weight)
            if module.bias is not None:
                zeros(f"{dot}bias", module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=cfg.embedding_std, generator=generator)
            if module.padding_idx is not None:
                module.weight[module.padding_idx].zero_()
            assign(f"{dot}weight", f"normal(0, {cfg.embedding_std}); padding row zeros")
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            assign(f"{dot}weight", "ones")
            zeros(f"{dot}bias", module.bias)

    names = [name for name, _ in model.named_parameters()]
    uncovered = [n for n in names if n not in rules]
    unknown = [n for n in rules if n not in set(names)]
    if uncovered or unknown:
        raise RuntimeError(f"initialization rules do not match parameters: uncovered {uncovered[:5]}, unknown {unknown[:5]}")
    return rules


def masked_token_loss(logits: torch.Tensor, target: torch.Tensor, pad_id: int, gamma: float) -> torch.Tensor:
    """Focal token loss averaged over non-PAD target positions (gamma 0 is cross-entropy).

    PAD positions are the only masked positions; EOS and every precursor label count.
    """
    if logits.shape[:2] != target.shape:
        raise ValueError(f"logits {tuple(logits.shape)} do not match target {tuple(target.shape)}")
    keep = target != pad_id
    n_keep = keep.sum()
    if int(n_keep) == 0:
        raise ValueError("batch has no non-PAD target positions")
    log_p = F.log_softmax(logits.float(), dim=-1)
    safe_target = target.masked_fill(~keep, 0)
    log_pt = log_p.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
    nll = -log_pt
    if gamma:
        nll = (1.0 - log_pt.exp()).pow(gamma) * nll
    return (nll * keep).sum() / n_keep
