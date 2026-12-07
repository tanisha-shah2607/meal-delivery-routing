"""Smoke tests: python test_rolling.py   (uses greedy solver; adds OR-Tools if installed)"""
import os
import tempfile
from types import SimpleNamespace

import pandas as pd

from rh_instance import from_mdrp_instance
from rh_instance import make_synthetic
from rh_sim import Weights, metrics, validate
from rolling_horizon import run_rolling
from run_rolling import write_official_solution


def test_shared_loader_and_solution_format():
    orders = pd.DataFrame(
        [{"placement_time": 0, "ready_time": 2, "restaurant": "r0", "x": 6, "y": 8}],
        index=pd.Index(["o0"], name="order"),
    )
    couriers = pd.DataFrame(
        [{"on_time": 0, "off_time": 60, "x": 0, "y": 0}],
        index=pd.Index(["c0"], name="courier"),
    )
    source = SimpleNamespace(
        path="/tmp/tiny",
        orders=orders,
        couriers=couriers,
        loc={"o0": (6, 8), "r0": (3, 4), "c0": (0, 0)},
        speed=2,
        pickup_service=2,
        dropoff_service=1,
        target_c2d=40,
        max_c2d=45,
    )
    model = from_mdrp_instance(source)
    assert model.orders[0].id == "o0"
    assert model.couriers[0].id == "c0"
    assert model.travel(0, 0, 3, 4) == 3
    assert Weights() == Weights(travel=0.2, delivery=1, late=1, food=0.5)

    events = [
        {"order": "o0", "courier": "c0", "kind": "P", "depart_from": 0, "depart": 4},
        {"order": "o0", "courier": "c0", "kind": "D", "depart_from": 4, "depart": 8},
    ]
    with tempfile.TemporaryDirectory() as out_dir:
        write_official_solution(source, events, out_dir)
        with open(os.path.join(out_dir, "solution_info_orders.txt")) as f:
            lines = f.read().splitlines()
        assert lines[1] == "o0 0 2 4 8 c0"
        with open(os.path.join(out_dir, "solution_info_couriers.txt")) as f:
            assert f.read().splitlines()[1:] == ["c0 0 c0 r0", "c0 4 r0 o0"]

def check(solver, **kw):
    inst = make_synthetic(80, 10, seed=1)
    ev, st = run_rolling(inst, solver=solver, **kw)
    errs = validate(inst, ev)
    m = metrics(inst, ev, Weights(), st["solve_time"])
    print(solver, m, st)
    assert not errs, errs[:5]
    assert m["delivered"] > 0.9 * len(inst.orders), "too many undelivered"

if __name__ == "__main__":
    test_shared_loader_and_solution_format()
    check("greedy", interval=5, lookahead=15)
    check("greedy", interval=5, lookahead=None)
    try:
        import ortools  # noqa
        check("ortools", interval=5, lookahead=15, time_limit=1)
    except ImportError:
        print("ortools not installed -> skipped")
    print("OK")
