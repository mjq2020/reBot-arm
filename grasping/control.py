"""Damped IK without a CPU synchronization for every small matrix inverse."""

import torch

from isaaclab.controllers import DifferentialIKController


class AsyncDLSController(DifferentialIKController):
    def __init__(self, cfg, num_envs, device):
        super().__init__(cfg, num_envs, device)
        if cfg.ik_method != "dls" or cfg.ik_params["lambda_val"] <= 0:
            raise ValueError("AsyncDLSController requires positive damped least squares")
        self.damping_matrix = cfg.ik_params["lambda_val"] ** 2 * torch.eye(6, device=device)

    def _compute_delta_joint_pos(self, delta_pose, jacobian):
        # Positive damping makes this matrix positive definite. solve_ex avoids
        # the host-side error check/synchronization performed by torch.inverse.
        system = jacobian @ jacobian.mT + self.damping_matrix
        solution, _ = torch.linalg.solve_ex(system, delta_pose.unsqueeze(-1), check_errors=False)
        return (jacobian.mT @ solution).squeeze(-1)
