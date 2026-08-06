from __future__ import annotations

from dataclasses import fields

from ta_hrm.models.common import TAHRMConfig
from ta_hrm.models.ta_hrm import TAHRM
from ta_hrm.models.ta_hrm_act import TAHRMACT
from ta_hrm.models.transformer import TransitionTransformer


def config_from_dict(values: dict) -> TAHRMConfig:
    allowed = {field.name for field in fields(TAHRMConfig)}
    values = {key: value for key, value in values.items() if key in allowed}
    if "temporal_kernels" in values:
        values["temporal_kernels"] = tuple(values["temporal_kernels"])
    return TAHRMConfig(**values)


def build_model(values: dict):
    name = values.get("name", "ta_hrm")
    config = config_from_dict(values)
    if name == "ta_hrm":
        return TAHRM(config)
    if name == "ta_hrm_act":
        return TAHRMACT(config)
    if name == "transition_transformer":
        return TransitionTransformer(config, num_layers=values.get("num_layers", 3))
    raise ValueError(f"Unknown model name: {name!r}")
