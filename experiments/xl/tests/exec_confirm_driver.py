"""run_exec.py with one fit made to diverge (tests/test_exec_confirm.py): `python exec_confirm_driver.py SEED ARM ...`,
the rest as for run_exec.py. The fit gets a rate that is not a number at its first update, so its parameters do too."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import run_exec as E  # noqa: E402


def broken(world, seed: int, arm: str):
    """The world, with the first update of that fit on the positive control broken."""
    if world.sealed and world.env.name == "positive":
        whole, bad = world.update, world.policy_key(seed, arm)

        def update(name, horizon):
            f = whole(name, horizon)
            return lambda params, opt, ep, key, u, lr: f(params, opt, ep, key, u, jnp.float32(
                np.nan if int(u) == 0 and np.array_equal(key, bad) else lr))
        world.update = update
    return world


if __name__ == "__main__":
    seed, arm, *args = sys.argv[1:]
    World = E.World
    E.World = lambda *a: broken(World(*a), int(seed), arm)
    sys.exit(E.main(args))
