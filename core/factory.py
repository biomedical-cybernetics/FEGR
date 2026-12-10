"""Reservoir registry."""

from typing import Dict, Type

from core.reservoirs.block import BlockReservoir
from core.reservoirs.dense import DenseReservoir
from core.reservoirs.sparse import SparseReservoir, StaticSparseReservoir
from core.traits import ESNTrait

RESERVOIR_REGISTRY: Dict[str, Type[ESNTrait]] = {
    "sparse": SparseReservoir,              # binary recurrent weights, evolvable
    "sparse_static": StaticSparseReservoir,  # uniform random, not evolvable
    "dense": DenseReservoir,                 # uniform random, not evolvable
    "block": BlockReservoir,                 # independent 2x2 rotation blocks
}


def create_reservoir(mode: str, **kwargs) -> ESNTrait:
    if mode not in RESERVOIR_REGISTRY:
        raise ValueError(f"Unknown reservoir mode: {mode!r}. Available: {list(RESERVOIR_REGISTRY)}")
    return RESERVOIR_REGISTRY[mode](**kwargs)
