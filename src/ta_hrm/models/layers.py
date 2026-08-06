from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.float().square().mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x * scale.to(x.dtype)) * self.weight


class SwiGLUFeedForward(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, hidden_dim)
        self.value = nn.Linear(d_model, hidden_dim)
        self.output = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.dropout(F.silu(self.gate(x)) * self.value(x)))


def _window_view(
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    batch, length, dim = x.shape
    padded_length = ((length + window_size - 1) // window_size) * window_size
    pad = padded_length - length
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
        valid_mask = F.pad(valid_mask, (0, pad), value=False)
    windows = x.view(batch, padded_length // window_size, window_size, dim)
    masks = valid_mask.view(batch, padded_length // window_size, window_size)
    return windows.flatten(0, 1), masks.flatten(0, 1), length


class WangAttentionMLPBlock(nn.Module):
    """RMSNorm, self-attention and SwiGLU with optional local windows."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        *,
        attention_window: int | None = None,
    ) -> None:
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead.")
        self.attention_window = attention_window
        self.attn_norm = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLUFeedForward(d_model, dim_feedforward, dropout)
        self.ffn_dropout = nn.Dropout(dropout)

    def _attention(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        original_length = x.shape[1]
        if self.attention_window and original_length > self.attention_window:
            windows, masks, original_length = _window_view(
                x,
                valid_mask,
                self.attention_window,
            )
            all_padding = ~masks.any(dim=1)
            safe_masks = masks.clone()
            safe_masks[all_padding, 0] = True
            normed = self.attn_norm(windows)
            output, _ = self.attn(
                normed,
                normed,
                normed,
                key_padding_mask=~safe_masks,
                need_weights=False,
            )
            output[all_padding] = 0
            output = output.reshape(x.shape[0], -1, x.shape[-1])
            return output[:, :original_length]

        safe_mask = valid_mask.clone()
        all_padding = ~safe_mask.any(dim=1)
        safe_mask[all_padding, 0] = True
        normed = self.attn_norm(x)
        output, _ = self.attn(
            normed,
            normed,
            normed,
            key_padding_mask=~safe_mask,
            need_weights=False,
        )
        output[all_padding] = 0
        return output

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_dropout(self._attention(x, valid_mask))
        x = x + self.ffn_dropout(self.ffn(self.ffn_norm(x)))
        return x * valid_mask.unsqueeze(-1)


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        divisor = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(
            position * divisor[: encoding[:, 1::2].shape[1]]
        )
        self.register_buffer("encoding", encoding, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.encoding.shape[0]:
            raise ValueError(
                f"Sequence length {x.shape[1]} exceeds positional limit "
                f"{self.encoding.shape[0]}."
            )
        return x + self.encoding[: x.shape[1]].to(dtype=x.dtype)


class TemporalBranch(nn.Module):
    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Temporal kernels must be odd.")
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.pointwise = nn.Conv1d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.depthwise(x.transpose(1, 2))
        output = self.pointwise(self.activation(output)).transpose(1, 2)
        return self.dropout(output)


class MultiScaleTemporalEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        kernels: tuple[int, ...],
        dropout: float,
        max_len: int = 4096,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position = SinusoidalPositionEncoding(d_model, max_len=max_len)
        self.branches = nn.ModuleList(
            TemporalBranch(d_model, kernel_size, dropout) for kernel_size in kernels
        )
        self.fusion = nn.Linear(d_model * len(kernels), d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = RMSNorm(d_model)

    def forward(
        self,
        features: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        base = self.position(self.input_projection(features))
        base = base * frame_mask.unsqueeze(-1)
        multi_scale = torch.cat([branch(base) for branch in self.branches], dim=-1)
        output = self.norm(base + self.dropout(self.fusion(multi_scale)))
        return output * frame_mask.unsqueeze(-1)


class TransitionExtractor(nn.Module):
    """Represent each inter-frame gap using states on both sides."""

    def __init__(self, d_model: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(7 * d_model + 1, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(output_dim),
        )

    def forward(
        self,
        base: torch.Tensor,
        low: torch.Tensor,
        high_up: torch.Tensor,
        transition_mask: torch.Tensor,
    ) -> torch.Tensor:
        if low.shape[1] < 2:
            output_dim = self.projection[0].out_features
            return low.new_zeros(low.shape[0], 0, output_dim)
        low_left, low_right = low[:, :-1], low[:, 1:]
        high_left, high_right = high_up[:, :-1], high_up[:, 1:]
        cosine = 1.0 - F.cosine_similarity(
            high_left,
            high_right,
            dim=-1,
        ).unsqueeze(-1)
        raw = torch.cat(
            [
                low_left,
                low_right,
                high_left,
                high_right,
                (low_right - low_left).abs(),
                (high_right - high_left).abs(),
                (base[:, 1:] - base[:, :-1]).abs(),
                cosine,
            ],
            dim=-1,
        )
        return self.projection(raw) * transition_mask.unsqueeze(-1)


class BoundaryHead(nn.Module):
    """Predict a boundary logit for every valid frame transition."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heatmap = nn.Linear(hidden_dim, 1)

    def forward(self, transitions: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.shared(transitions)
        return {"boundary_logits": self.heatmap(hidden).squeeze(-1)}
