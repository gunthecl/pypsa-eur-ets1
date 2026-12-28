"""Tests for the cost noise (solving.options.noisy_costs) and its removal."""

import sys
from pathlib import Path

import numpy as np
import pypsa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.solve_network import prepare_network, remove_cost_noise  # noqa: E402


def small_network() -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(range(3))
    n.add("Bus", ["a", "b"])
    n.add("Generator", "g", bus="a", marginal_cost=5.0, p_nom=10)
    n.add(
        "Link",
        "l",
        bus0="a",
        bus1="b",
        marginal_cost=1.0,
        capital_cost=100.0,
        length=50.0,
        p_nom=1,
    )
    n.add(
        "Line", "x", bus0="a", bus1="b", x=0.1, s_nom=1, capital_cost=10.0, length=20.0
    )
    n.add("Store", "s", bus="b", marginal_cost=0.5, e_nom=1)
    return n


def prepare(n: pypsa.Network, noisy: bool) -> dict:
    config = {"electricity": {"autarky": {"enable": False}}}
    return prepare_network(
        n,
        config=config,
        solve_opts={"noisy_costs": noisy},
        foresight="myopic",
        planning_horizons="2030",
        co2_sequestration_potential={},
    )


def costs(n: pypsa.Network) -> list[np.ndarray]:
    return [
        n.generators.marginal_cost.to_numpy().copy(),
        n.links.marginal_cost.to_numpy().copy(),
        n.links.capital_cost.to_numpy().copy(),
        n.lines.capital_cost.to_numpy().copy(),
        n.stores.marginal_cost.to_numpy().copy(),
    ]


def test_noise_added_then_removed():
    n = small_network()
    before = costs(n)
    noise = prepare(n, noisy=True)
    noisy = costs(n)
    assert all((a != b).all() for a, b in zip(noisy, before))
    remove_cost_noise(n, noise)
    for a, b in zip(costs(n), before):
        np.testing.assert_allclose(a, b)


def test_repeated_solves_do_not_accumulate():
    # a rolling run carries the saved network into the next solve
    n = small_network()
    before = costs(n)
    for _ in range(6):
        remove_cost_noise(n, prepare(n, noisy=True))
    for a, b in zip(costs(n), before):
        np.testing.assert_allclose(a, b)


def test_no_noise_option():
    n = small_network()
    assert prepare(n, noisy=False) == {}


def test_components_added_after_noise_are_ignored():
    n = small_network()
    noise = prepare(n, noisy=True)
    n.add("Generator", "new", bus="a", marginal_cost=7.0)
    remove_cost_noise(n, noise)
    assert n.generators.at["new", "marginal_cost"] == pytest.approx(7.0)
    assert n.generators.at["g", "marginal_cost"] == pytest.approx(5.0)
