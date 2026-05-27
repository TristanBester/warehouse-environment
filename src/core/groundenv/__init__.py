import gymnasium as gym
from gymnasium.envs.registration import register

from core.groundenv.environment import PackCustomerOrderEnvironment
from core.groundenv.wrapper import EEStateWrapper


def make_warehouse_environment(**kwargs) -> gym.Env:
    """Factory function to create a warehouse environment."""
    env = PackCustomerOrderEnvironment(**kwargs)
    return EEStateWrapper(env)


register(
    id="WarehouseGround-v0",
    entry_point="core.groundenv:make_warehouse_environment",
)
