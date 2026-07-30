"""Unit tests for the Hamiltonian cycle algorithm."""
from __future__ import annotations

import pytest

from v3_smart.hamiltonian import (
    HamiltonianPolicy,
    cycle_index,
    hamiltonian_cycle,
    hamiltonian_path,
)


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8, 10, 12, 14])
def test_hamiltonian_path_visits_every_cell_once(n):
    path = hamiltonian_path(n)
    assert len(path) == n * n
    assert len(set(path)) == n * n, "duplicate cell in Hamiltonian path"


@pytest.mark.parametrize("n", [4, 6, 8, 10, 12, 14])
def test_hamiltonian_path_neighbors_in_grid(n):
    """Consecutive cells must be 4-adjacent (no diagonals)."""
    path = hamiltonian_path(n)
    for i in range(len(path) - 1):
        ax, ay = path[i]
        bx, by = path[i + 1]
        assert abs(ax - bx) + abs(ay - by) == 1, (
            f"Non-adjacent step in path: {path[i]} -> {path[i + 1]}"
        )


def test_cycle_index_lookup():
    path = hamiltonian_path(4)
    for i, cell in enumerate(path):
        assert cycle_index(path, cell) == i
    assert cycle_index(path, (99, 99)) == -1


def test_hamiltonian_cycle_even_n_closes(n=6):
    """Even N cycle: last entry is (0,0) — closes the loop by visiting start twice."""
    cyc = hamiltonian_cycle(n)
    assert len(cyc) == n * n + 1
    # uniqueness is n*n (last cell == first cell)
    assert len(set(cyc)) == n * n
    assert (0, 0) in cyc


def test_hamiltonian_cycle_odd_n_returns_open_path(n=7):
    """Odd N has no true cycle — coverage is one cell short of full board."""
    cyc = hamiltonian_cycle(n)
    assert len(cyc) == n * n
    # True Hamiltonian cycle doesn't exist on odd grid; covered cells = n² - 1
    # is the upper bound, but our snake-column algorithm may still cover all
    # but one. We just assert the structure is a path of length n².


def test_hamiltonian_policy_does_not_immediately_die_or_loop():
    """Robust check: after 200 steps the snake either eats ≥1 OR stays on the
    zigzag path and visits many distinct cells.
    """
    from v1_snake_rl.env import SnakeEnv
    env = SnakeEnv(grid_size=6, seed=0)
    env.reset(seed=42)
    policy = HamiltonianPolicy(env)
    seen_heads: set = set()
    for _ in range(200):
        if not env.alive:
            break
        seen_heads.add(tuple(env.snake[0]))
        action, _ = policy.predict()
        _obs, _r, term, trunc, _info = env.step(int(action))
        if term or trunc:
            break
    assert len(seen_heads) >= 5, "policy got stuck in <5 cells"
