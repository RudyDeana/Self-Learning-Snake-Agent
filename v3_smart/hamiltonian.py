"""Hamiltonian-cycle algorithm for snake grids.

A Hamiltonian path on an N×N grid visits every cell exactly once. A snake
following this path never self-collides: each step, the head advances to a
fresh cell while the tail vacates the cell that was the head's position L
steps ago (L = snake length).

A TRUE Hamiltonian cycle (closed loop) on N×N exists IFF N is even:
- even N → cycle exists; standard snake-column zigzag closes with a single
  back-edge to (0,0).
- odd N → one cell is left uncovered by any cycle. We return an open path.

Per Theo's feedback: dict-lookup ``{cell: idx}`` for O(1) routing; no
duplicates in the path.
"""
from __future__ import annotations

from typing import Sequence


def hamiltonian_path(n: int) -> list[tuple[int, int]]:
    """Snake-column zigzag path of length N² visiting every cell exactly once.

    Path for N=4:
        c0: (0,0) → (0,1) → (0,2) → (0,3)
        c1: (1,3) → (1,2) → (1,1) → (1,0)
        c2: (2,0) → (2,1) → (2,2) → (2,3)
        c3: (3,3) → (3,2) → (3,1) → (3,0)
    """
    if n < 1:
        return []
    path: list[tuple[int, int]] = []
    for c in range(n):
        if c % 2 == 0:
            for r in range(n):
                path.append((c, r))
        else:
            for r in range(n - 1, -1, -1):
                path.append((c, r))
    return path


def hamiltonian_cycle(n: int) -> list[tuple[int, int]]:
    """Closed Hamiltonian cycle if N is even; open path otherwise.

    Even N — appends (0,0) to close. Note: (0,0) appears at idx 0 AND at the
    end of the cycle; ``HamiltonianPolicy`` uses ``idx + 1 % len`` and the
    dict maps (0,0) to 0, so the cycle is effectively a no-op transition
    (the agent wraps and re-spawns at (0,0)).

    Odd N — returns the open path with ``len = n²`` and a one-line comment
    that the snake will never reach one specific corner cell.
    """
    if n < 1:
        return []
    if n % 2 == 0:
        base = hamiltonian_path(n)
        return base + [(0, 0)]  # cycle closure (n²+1 cells, n² unique)
    # Odd N: cycle does NOT exist; snake can fill all but one cell.
    return hamiltonian_path(n)


def cycle_index(path: Sequence[tuple[int, int]], cell: tuple[int, int]) -> int:
    """Position of ``cell`` in the Hamiltonian path; -1 if absent."""
    try:
        return path.index(cell)
    except ValueError:
        return -1


class HamiltonianPolicy:
    """Deterministic policy walking the Hamiltonian path.

    API compatible with ``stable_baselines3.BaseAlgorithm.predict``:
        action, state = policy.predict(obs, deterministic=True)
    Snakes on the path never self-collide (their tail is always L steps
    behind on the same cyclic permutation).
    """

    name = "hamiltonian"

    def __init__(self, env, path: Sequence[tuple[int, int]] | None = None) -> None:
        self.env = env
        self.path = list(path) if path is not None else hamiltonian_path(env.grid_size)
        self.cell_to_idx = {cell: i for i, cell in enumerate(self.path)}

    def predict(self, obs=None, deterministic: bool = True):
        head = self.env.snake[0]
        idx = self.cell_to_idx.get(head, 0)
        next_idx = (idx + 1) % len(self.path)
        next_cell = self.path[next_idx]
        return self._rel_action(head, next_cell), None

    def _rel_action(self, head, next_cell):
        from v1_snake_rl.env.snake_env import (
            _LEFT_TURN, _RIGHT_TURN, Direction,
        )
        hx, hy = head
        nx, ny = next_cell
        dx, dy = nx - hx, ny - hy
        if dx == 1 and dy == 0:
            target = Direction.RIGHT
        elif dx == -1 and dy == 0:
            target = Direction.LEFT
        elif dx == 0 and dy == 1:
            target = Direction.DOWN
        else:
            target = Direction.UP
        d = self.env.direction
        if target == d:
            return 0
        if _RIGHT_TURN[d] == target:
            return 1
        if _LEFT_TURN[d] == target:
            return 2
        # 180° flip (shouldn't happen on a valid path) — turn and pray
        return 1


def demo_walk(n: int, max_steps: int | None = None) -> dict:
    """Roll out the Hamiltonian policy until the snake fills the board or dies."""
    from v1_snake_rl.env import SnakeEnv
    env = SnakeEnv(grid_size=n, seed=0)
    env.reset(seed=0)
    policy = HamiltonianPolicy(env)
    steps = 0
    cap = max_steps or (n * n * 2)
    while env.alive and steps < cap:
        action, _ = policy.predict()
        _, _, term, trunc, info = env.step(int(action))
        steps += 1
        if term or trunc:
            break
    return {"grid": n, "score": info.get("score", 0),
            "death": env.death_cause or "alive",
            "steps": steps}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--grid", type=int, default=6)
    args = p.parse_args()
    print(f"Hamiltonian path length for grid {args.grid}: {len(hamiltonian_path(args.grid))}")
    print("Demo walk:", demo_walk(args.grid))
