"""Inference policies and metrics for the paper's frozen-backbone comparison."""

from __future__ import annotations

import numpy as np
import torch

from ta_hrm.evaluation.metrics import decode_batch
from ta_hrm.models.factory import build_model

from analyze_attention_window_edges import match_events


FIXED = ("fixed_1", "fixed_2", "fixed_3")
REFERENCES = ("act_q", "act_e")
DEPLOYABLE = (*FIXED, "confidence", *REFERENCES)
TOL = 5


def fixed_views(config, act):
    """Make true fixed-depth forwards using exactly the ACT backbone weights."""
    state = act.state_dict()
    q_keys = {k for k in state if k.startswith("q_head.")}
    if q_keys != {"q_head.weight", "q_head.bias"} or act.config.high_cycles != 3:
        raise ValueError("Expected a three-cycle ACT checkpoint with a standard Q-head")
    backbone = {k: v for k, v in state.items() if k not in q_keys}
    fixed = {}
    for depth, name in enumerate(FIXED, 1):
        fixed[name] = build_model(dict(config, name="ta_hrm", high_cycles=depth))
        fixed[name].load_state_dict(backbone, strict=True)
        fixed[name].to(next(act.parameters()).device).eval()
    return fixed


def model_args(batch):
    return (batch["motion"], batch["frame_mask"]), {"transition_mask": batch["transition_mask"]}


def allowed_confidence(logits, mask):
    return torch.sigmoid(logits).masked_fill(~mask, -1.0).amax(dim=-1)


def confidence_forward(backbone, batch, cutoff):
    """Stop when the highest allowed boundary probability reaches the cutoff."""
    (motion, frames), kw = model_args(batch)
    mask = kw["transition_mask"]
    base = backbone.encode_motion(motion, frames)
    active = torch.arange(len(base), device=base.device)
    low = high = None
    logits = base.new_zeros(mask.shape)
    depth_out = torch.zeros(len(base), dtype=torch.long, device=base.device)
    for depth in (1, 2, 3):
        out, (low, high) = backbone._forward_segment_from_base(
            base.index_select(0, active), frames.index_select(0, active),
            mask.index_select(0, active), carry_low=low, carry_high=high, segment_index=depth,
        )
        values = out["boundary_logits"]
        halt = allowed_confidence(values, mask.index_select(0, active)) >= cutoff
        if depth == 3:
            halt = torch.ones_like(halt)
        stopped = active[halt]
        logits.index_copy_(0, stopped, values[halt].to(logits.dtype))
        depth_out[stopped] = depth
        active = active[~halt]
        if active.numel() == 0:
            break
        low, high = low[~halt], high[~halt]
    return {"boundary_logits": logits, "compute_depth": depth_out}


def forward_policy(act, fixed, batch, name, policy):
    args, kwargs = model_args(batch)
    if name in fixed:
        return fixed[name](*args, **kwargs)
    if name == "confidence":
        return confidence_forward(fixed["fixed_3"], batch, policy["confidence_threshold"])
    if name in REFERENCES:
        act.act_halt_threshold = policy["act_halt_threshold"]
        return act(*args, **kwargs)
    raise ValueError(f"Unknown policy: {name}")


def decode(logits, batch, policy):
    return decode_batch(logits, None, batch["transition_mask"], threshold=policy["threshold"],
                        min_distance=policy["min_distance"])


def peak_bank(probability, mask, floor):
    """Cache peaks once; same >= plateaus and score-then-index tie order as decode_batch."""
    x = np.where(mask, probability, -1.0)
    padded = np.pad(x, 1, constant_values=-np.inf)
    ids = np.flatnonzero((x >= floor) & (x >= padded[:-2]) & (x >= padded[2:]))
    order = np.argsort(-x[ids], kind="stable")
    return [(int(i), float(x[i])) for i in ids[order]]


def decode_bank(peaks, threshold, min_distance):
    kept = []
    for position, score in peaks:
        if score < threshold:
            break
        if all(abs(position - prev) >= min_distance for prev, _ in kept):
            kept.append((position, score))
    return sorted(kept)


def counts(events, targets):
    match = match_events([x["transition"] for x in events], targets, TOL)
    return match.tp, match.fp, match.fn


def micro_f1(count):
    tp, fp, fn = (int(x) for x in count)
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def oracle_depths(choices):
    """Optimize pooled micro-F1 over the three frozen decoded choices per input.

    At ratio n/d, maximize d*2TP - n*(2TP+FP+FN) independently per input.
    Integer arithmetic avoids approximate stopping and makes shallow ties deterministic.
    """
    a = np.asarray(choices, dtype=np.int64)
    if a.ndim != 3 or a.shape[1:] != (3, 3):
        raise ValueError("Expected instance x depth x (TP, FP, FN)")
    numerator = 2 * a[:, :, 0]
    denominator = numerator + a[:, :, 1] + a[:, :, 2]
    if not np.all(a[:, :, 0] + a[:, :, 2] == (a[:, :1, 0] + a[:, :1, 2])):
        raise ValueError("References differ across oracle choices")
    n, d = 0, 1
    row_index = np.arange(len(a))
    seen = set()
    while (n, d) not in seen:
        seen.add((n, d))
        selected = np.argmax(d * numerator - n * denominator, axis=1)
        new_n = int(numerator[row_index, selected].sum())
        new_d = int(denominator[row_index, selected].sum())
        if new_d == 0 or new_n * d == n * new_d:
            return selected
        n, d = new_n, new_d
    raise RuntimeError("Oracle did not converge")
