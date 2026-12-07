"""Instance data structures for the rolling-horizon method."""
from __future__ import annotations
import math
import random
import os
from dataclasses import dataclass


@dataclass
class Order:
    id: str | int
    placement: float
    ready: float
    px: float  # pickup (restaurant) location
    py: float
    dx: float  # delivery (customer) location
    dy: float


@dataclass
class Courier:
    id: str | int
    on: float
    off: float
    x: float
    y: float


@dataclass
class Instance:
    name: str
    orders: list
    couriers: list
    speed: float = 150.0          # meters per minute
    pickup_service: float = 4.0   # minutes
    dropoff_service: float = 2.0  # minutes
    target_ctd: float = 40.0      # target click-to-door (minutes), used for lateness
    max_ctd: float = 45.0
    manhattan: bool = True

    def travel(self, x1, y1, x2, y2) -> float:
        d = abs(x1 - x2) + abs(y1 - y2) if self.manhattan else math.hypot(x1 - x2, y1 - y2)
        return math.ceil(d / self.speed)


def from_mdrp_instance(source) -> Instance:
    """Convert the repository's official `mdrp_data.Instance` to this solver's model."""
    orders = []
    for oid, row in source.orders.iterrows():
        px, py = source.loc[row["restaurant"]]
        dx, dy = source.loc[oid]
        orders.append(Order(
            oid, float(row["placement_time"]), float(row["ready_time"]),
            px, py, dx, dy,
        ))

    couriers = []
    for cid, row in source.couriers.iterrows():
        x, y = source.loc[cid]
        couriers.append(Courier(
            cid, float(row["on_time"]), float(row["off_time"]), x, y,
        ))

    return Instance(
        os.path.basename(source.path.rstrip("/\\")),
        orders,
        couriers,
        speed=source.speed,
        pickup_service=source.pickup_service,
        dropoff_service=source.dropoff_service,
        target_ctd=source.target_c2d,
        max_ctd=source.max_c2d,
        manhattan=False,
    )


def load_instance(folder: str) -> Instance:
    """Load an instance through the project's shared MDRP data loader."""
    from mdrp_data import Instance as MDRPInstance

    return from_mdrp_instance(MDRPInstance(folder))


def make_synthetic(n_orders=100, n_couriers=12, horizon=120.0, seed=0, size=3000.0) -> Instance:
    """Small random instance for tests / smoke runs (not Grubhub data)."""
    rng = random.Random(seed)
    orders = []
    for i in range(n_orders):
        pl = rng.uniform(0, horizon)
        orders.append(Order(i, pl, pl + rng.uniform(8, 20),
                            rng.uniform(0, size), rng.uniform(0, size),
                            rng.uniform(0, size), rng.uniform(0, size)))
    couriers = [Courier(i, rng.uniform(-10, horizon / 3), horizon + 90,
                        rng.uniform(0, size), rng.uniform(0, size)) for i in range(n_couriers)]
    return Instance(f"synthetic_{n_orders}_{n_couriers}_{seed}", orders, couriers, speed=250.0)
