import gymnasium as gym
from gymnasium.envs.registration import register

from core import groundenv  # noqa: F401  (registers WarehouseGround-v0)
from core.crossproduct import WarehouseCrossProduct
from core.label import WarehouseLabellingFunction
from core.machine import WarehouseCRM


def make_warehouse_environment(**kwargs) -> gym.Env:
    """Create the warehouse cross-product environment."""
    ground_env_kwargs = kwargs.get("ground_env_kwargs", {})
    crm_kwargs = kwargs.get("crm_kwargs", {})
    lf_kwargs = kwargs.get("lf_kwargs", {})
    crossproduct_kwargs = kwargs.get("crossproduct_kwargs", {})

    ground_env = gym.make("WarehouseGround-v0", **ground_env_kwargs)
    crm = WarehouseCRM(**crm_kwargs)
    lf = WarehouseLabellingFunction(**lf_kwargs)
    return WarehouseCrossProduct(ground_env, crm, lf, **crossproduct_kwargs)


register(
    id="Warehouse-v0",
    entry_point="core:make_warehouse_environment",
)

__all__ = [
    "WarehouseCRM",
    "WarehouseCrossProduct",
    "WarehouseLabellingFunction",
    "make_warehouse_environment",
]
