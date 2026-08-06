import unittest

import torch

from ta_hrm.models.factory import build_model


def small_config(name: str) -> dict:
    return {
        "name": name,
        "d_model": 24,
        "nhead": 4,
        "ff_dim": 48,
        "dropout": 0.0,
        "temporal_kernels": [3, 5],
        "attention_window": 8,
        "slow_stride": 4,
        "high_cycles": 2,
        "low_steps": 1,
        "act_min_high_cycles": 1,
        "act_max_high_cycles": 2,
        "act_halt_threshold": 0.55,
    }


def batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    motion = torch.randn(2, 24, 66)
    frame_mask = torch.ones(2, 24, dtype=torch.bool)
    transition_mask = frame_mask[:, :-1] & frame_mask[:, 1:]
    return motion, frame_mask, transition_mask


class ModelTests(unittest.TestCase):
    def test_ta_hrm_is_q_free_and_fixed_depth(self) -> None:
        model = build_model(small_config("ta_hrm")).eval()
        motion, frame_mask, transition_mask = batch()
        with torch.no_grad():
            output = model(motion, frame_mask, transition_mask=transition_mask)
        self.assertFalse(any(name.startswith("q_head.") for name, _ in model.named_parameters()))
        self.assertEqual(output["boundary_logits"].shape, (2, 23))
        self.assertEqual(output["compute_depth"].tolist(), [2, 2])

    def test_act_adds_only_q_head_to_ta_hrm_state(self) -> None:
        fixed = build_model(small_config("ta_hrm"))
        adaptive = build_model(small_config("ta_hrm_act"))
        fixed_keys = set(fixed.state_dict())
        adaptive_keys = set(adaptive.state_dict())
        self.assertEqual(adaptive_keys - fixed_keys, {"q_head.weight", "q_head.bias"})
        self.assertFalse(fixed_keys - adaptive_keys)

    def test_act_q_only_mode_freezes_backbone_and_rolls_out_all_depths(self) -> None:
        model = build_model(small_config("ta_hrm_act"))
        model.enable_q_head_only_training()
        model.train()
        self.assertTrue(all(parameter.requires_grad for parameter in model.q_head.parameters()))
        self.assertTrue(
            all(
                not parameter.requires_grad
                for name, parameter in model.named_parameters()
                if not name.startswith("q_head.")
            )
        )
        motion, frame_mask, transition_mask = batch()
        output = model(motion, frame_mask, transition_mask=transition_mask)
        self.assertEqual(len(output["depth_outputs"]), 2)
        self.assertTrue(output["full_depth_rollout"])

    def test_transformer_matches_boundary_output_contract(self) -> None:
        model = build_model(small_config("transition_transformer")).eval()
        motion, frame_mask, transition_mask = batch()
        with torch.no_grad():
            output = model(motion, frame_mask, transition_mask=transition_mask)
        self.assertEqual(output["boundary_logits"].shape, (2, 23))
