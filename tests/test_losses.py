import unittest

import torch

from ta_hrm.training.losses import LossConfig, compute_ta_hrm_loss


class LossTests(unittest.TestCase):
    def test_boundary_weight_scales_the_only_active_boundary_objective(self) -> None:
        output = {"boundary_logits": torch.tensor([[0.2, -0.4]], requires_grad=True)}
        batch = {
            "boundary_heatmap": torch.tensor([[1.0, 0.0]]),
            "transition_mask": torch.tensor([[True, True]]),
        }
        unit_loss, unit_details = compute_ta_hrm_loss(
            output, batch, LossConfig(boundary_weight=1.0, act_q_weight=0.0)
        )
        scaled_loss, _ = compute_ta_hrm_loss(
            output, batch, LossConfig(boundary_weight=4.0, act_q_weight=0.0)
        )
        self.assertTrue(torch.allclose(scaled_loss, 4.0 * unit_loss))
        self.assertEqual(set(unit_details), {"loss", "boundary_loss", "act_q_loss"})
