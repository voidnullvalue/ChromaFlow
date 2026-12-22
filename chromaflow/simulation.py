"""Deterministic cellular-automaton simulation for the ``game_of_life`` generator.

Generators must be pure functions of ``(coords, t, params)``, but a cellular automaton is a recurrence.
The bridge is a *seeded, replayable* timeline: generation ``k`` of a simulation is fully determined by
``(rule, seed, grid size, wrap, density)``, so :class:`LifeCache` memoises evolved grids and computes any
requested generation by stepping forward from the nearest cached earlier one. Memory is bounded (entry
count and bytes, least recently used first), and the cache is thread-safe, so previews, the engine loop
and tests may all ask for any ``(key, step)`` in any order and always get the same grid.
"""

from __future__ import annotations

import threading
from bisect import bisect_right, insort
from collections import OrderedDict
from typing import NamedTuple

import numpy as np

MIN_GRID = 2
MAX_GRID = 128
NEVER = 255  # "generations since death" of a cell that has not died yet (and the cap of both counters)
CHECKPOINT = 16  # intermediate generations kept while stepping forward

#: Rule presets: (birth digits, survive digits) in B/S notation.
RULES: dict[str, tuple[str, str, str]] = {
    "conway": ("Conway's Life (B3/S23)", "3", "23"),
    "highlife": ("HighLife (B36/S23)", "36", "23"),
    "seeds": ("Seeds (B2/S)", "2", ""),
    "day_night": ("Day & Night (B3678/S34678)", "3678", "34678"),
    "replicator": ("Replicator (B1357/S1357)", "1357", "1357"),
    "maze": ("Maze (B3/S12345)", "3", "12345"),
}


def parse_digits(text: str, what: str = "rule") -> tuple[int, ...]:
    """Neighbour counts 0-8 from text such as ``"23"`` or ``"2, 3"``; raises ValueError otherwise."""
    if not isinstance(text, str):
        raise ValueError(f"{what} must be text")
    out: set[int] = set()
    for ch in text:
        if ch in " ,/":
            continue
        if ch not in "012345678":
            raise ValueError(f"{what} may only contain neighbour counts 0-8 (got {ch!r})")
        out.add(int(ch))
    return tuple(sorted(out))


def rule_masks(birth: str, survive: str) -> tuple[int, int]:
    """Bit masks (bit n = count n) for a birth/survive pair."""
    b = sum(1 << n for n in parse_digits(birth, "birth"))
    s = sum(1 << n for n in parse_digits(survive, "survive"))
    return b, s


class SimKey(NamedTuple):
    birth: int
    survive: int
    seed: int
    width: int
    height: int
    wrap: bool
    density_q: int  # density in 1/1000 so the key is hashable and stable


class State(NamedTuple):
    alive: np.ndarray  # (H, W) bool
    age: np.ndarray  # (H, W) uint8: consecutive generations alive (0 when dead)
    dead: np.ndarray  # (H, W) uint8: generations since death (NEVER when it has not lived)

    @property
    def nbytes(self) -> int:
        return int(self.alive.nbytes + self.age.nbytes + self.dead.nbytes)


def _freeze(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def initial_state(key: SimKey) -> State:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([key.seed & 0xFFFFFFFF, key.width, key.height])))
    alive = rng.random((key.height, key.width)) < key.density_q / 1000.0
    return State(_freeze(alive), _freeze(alive.astype(np.uint8)),
                 _freeze(np.where(alive, 0, NEVER).astype(np.uint8)))


def _neighbours(alive: np.ndarray, wrap: bool) -> np.ndarray:
    a = alive.astype(np.uint8)
    if wrap:
        total = sum(np.roll(np.roll(a, dy, axis=0), dx, axis=1)
                    for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
        return total
    p = np.pad(a, 1)
    h, w = a.shape
    return sum(p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
               for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))


def step(state: State, birth: int, survive: int, wrap: bool) -> State:
    n = _neighbours(state.alive, wrap)
    b = np.array([(birth >> i) & 1 for i in range(9)], dtype=bool)
    s = np.array([(survive >> i) & 1 for i in range(9)], dtype=bool)
    alive = np.where(state.alive, s[n], b[n])
    age = np.where(alive, np.minimum(state.age.astype(np.int16) + 1, NEVER), 0).astype(np.uint8)
    died = state.alive & ~alive
    dead = np.where(alive, 0, np.where(died, 1, np.minimum(state.dead.astype(np.int16) + 1, NEVER))).astype(np.uint8)
    return State(_freeze(alive), _freeze(age), _freeze(dead))


class LifeCache:
    """Thread-safe LRU of evolved generations keyed by ``(SimKey, step)``."""

    def __init__(self, max_entries: int = 1024, max_bytes: int = 32 * 1024 * 1024):
        self.max_entries = max(2, int(max_entries))
        self.max_bytes = max(1024, int(max_bytes))
        self._items: OrderedDict[tuple[SimKey, int], State] = OrderedDict()
        self._steps: dict[SimKey, list[int]] = {}
        self._bytes = 0
        self._lock = threading.Lock()
        self.computed = 0  # generations actually evolved (tests / diagnostics)

    # -- internals (lock held)

    def _insert(self, key: SimKey, k: int, state: State) -> None:
        if (key, k) in self._items:
            self._items.move_to_end((key, k))
            return
        self._items[(key, k)] = state
        insort(self._steps.setdefault(key, []), k)
        self._bytes += state.nbytes
        while len(self._items) > 1 and (len(self._items) > self.max_entries or self._bytes > self.max_bytes):
            (old_key, old_k), old = self._items.popitem(last=False)
            self._bytes -= old.nbytes
            steps = self._steps[old_key]
            steps.remove(old_k)
            if not steps:
                del self._steps[old_key]

    def _base(self, key: SimKey, k: int) -> tuple[int, State | None]:
        steps = self._steps.get(key)
        if steps:
            i = bisect_right(steps, k) - 1
            if i >= 0:
                self._items.move_to_end((key, steps[i]))
                return steps[i], self._items[(key, steps[i])]
        return -1, None

    # -- public

    def state_at(self, key: SimKey, k: int) -> State:
        """Generation ``k`` (>= 0) of the simulation ``key``."""
        k = max(0, int(k))
        with self._lock:
            base_k, state = self._base(key, k)
        if state is not None and base_k == k:
            return state
        if state is None:
            base_k, state = 0, initial_state(key)
            with self._lock:
                self._insert(key, 0, state)
        pending: list[tuple[int, State]] = []
        done = 0
        for g in range(base_k + 1, k + 1):
            state = step(state, key.birth, key.survive, key.wrap)
            done += 1
            if g % CHECKPOINT == 0:
                pending.append((g, state))
        pending.append((k, state))
        with self._lock:
            self.computed += done
            for g, s in pending:
                self._insert(key, g, s)
        return state

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._steps.clear()
            self._bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"entries": len(self._items), "bytes": self._bytes, "simulations": len(self._steps),
                    "computed": self.computed}


#: Shared by every ``game_of_life`` layer.
LIFE_CACHE = LifeCache()
