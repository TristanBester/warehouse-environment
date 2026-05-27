import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm
from stable_baselines3.common.utils import safe_mean

from pycrm.agents.sb3.sac import CounterfactualSAC


class LoggingMixin(OffPolicyAlgorithm):
    """Mix subtask-completion logging into an SB3 off-policy algorithm."""

    def dump_logs(self) -> None:
        super().dump_logs()

        if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:  # type: ignore
            custom_keys = [k for k in self.ep_info_buffer[0].keys() if "complete" in k]  # type: ignore
            for key in custom_keys:
                self.logger.record(
                    f"subtask/{key}",
                    safe_mean(
                        [ep_info[key] for ep_info in self.ep_info_buffer]  # type: ignore
                    ),
                )

    def _update_info_buffer(
        self, infos: list[dict], dones: np.ndarray | None = None
    ) -> None:
        super()._update_info_buffer(infos, dones)

        for i, done in enumerate(dones):  # type: ignore
            if done:
                infos[i]["episode"].update(infos[i]["subtask_info"])


class LoggingSAC(LoggingMixin, SAC):
    """SAC with subtask logging."""


class LoggingCounterfactualSAC(LoggingMixin, CounterfactualSAC):
    """Counterfactual SAC with subtask logging."""
