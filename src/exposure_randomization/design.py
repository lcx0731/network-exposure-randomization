"""Combinatorial counts; no assignment enumeration inside probability methods."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb


def integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be a Python int in [{low}, {high}]")
    return value


def choose(n, k):
    """Zero outside the binomial coefficient's combinatorial support."""
    return comb(n, k) if 0 <= k <= n else 0


@dataclass(frozen=True, order=True)
class Exposure:
    own: int
    neighbors: int

    def __post_init__(self):
        integer(self.own, 0, 1, "own treatment")
        integer(self.neighbors, 0, 31, "treated-neighbor count")


@dataclass(frozen=True)
class CompleteRandomization:
    """Simple undirected graph, n <= 32, uniform over assignments with m ones.

    Each neighbors[i] is an iterable of distinct node indices. Inputs are copied
    into immutable sets. End budgets m=0 and m=n are supported for probability
    diagnostics; most two-arm contrasts then fail positivity.
    """

    neighbors: tuple[frozenset[int], ...]
    treated: int

    def __post_init__(self):
        rows = tuple(tuple(row) for row in self.neighbors)
        n = integer(len(rows), 2, 32, "number of units")
        integer(self.treated, 0, n, "treated budget")
        for i, row in enumerate(rows):
            for j in row:
                integer(j, 0, n - 1, "neighbor index")
            if len(set(row)) != len(row) or i in row:
                raise ValueError("self loops and duplicate neighbors are forbidden")
        sets = tuple(frozenset(row) for row in rows)
        if any(i not in sets[j] for i, row in enumerate(sets) for j in row):
            raise ValueError("graph must be undirected")
        object.__setattr__(self, "neighbors", sets)

    @property
    def n(self):
        return len(self.neighbors)

    @property
    def assignment_count(self):
        return comb(self.n, self.treated)

    def _event(self, i, exposure):
        integer(i, 0, self.n - 1, "unit")
        if not isinstance(exposure, Exposure):
            raise ValueError("event must be an Exposure")
        if exposure.neighbors > len(self.neighbors[i]):
            raise ValueError("exposure count exceeds the unit's degree")

    def marginal(self, i, exposure):
        """Exact P(Z_i=a, sum_{j in N_i} Z_j=k)."""
        self._event(i, exposure)
        degree = len(self.neighbors[i])
        count = choose(degree, exposure.neighbors) * choose(
            self.n - 1 - degree, self.treated - exposure.own - exposure.neighbors
        )
        return Fraction(count, self.assignment_count)

    def joint(self, i, left, j, right):
        """Exact pair probability using four disjoint neighbor-membership cells.

        Fix Z_i and Z_j first. Partition remaining nodes into shared, left-only,
        right-only and neither. A single sum over treated shared nodes determines
        all other cell counts. Adjacent i,j contribute the already-fixed own bits.
        """
        self._event(i, left)
        self._event(j, right)
        if i == j:
            return self.marginal(i, left) if left == right else Fraction(0)
        ni, nj = self.neighbors[i] - {j}, self.neighbors[j] - {i}
        shared = len(ni & nj)
        only_i, only_j = len(ni - nj), len(nj - ni)
        neither = self.n - 2 - len(ni | nj)
        ki = left.neighbors - (right.own if j in self.neighbors[i] else 0)
        kj = right.neighbors - (left.own if i in self.neighbors[j] else 0)
        remaining = self.treated - left.own - right.own
        count = 0
        for h in range(shared + 1):
            a, b = ki - h, kj - h
            c = remaining - h - a - b
            count += (choose(shared, h) * choose(only_i, a)
                      * choose(only_j, b) * choose(neither, c))
        return Fraction(count, self.assignment_count)

    def assignment(self, z):
        z = tuple(z)
        if len(z) != self.n:
            raise ValueError("assignment length must equal n")
        for bit in z:
            integer(bit, 0, 1, "assignment bit")
        if sum(z) != self.treated:
            raise ValueError("assignment does not obey the fixed treatment budget")
        return z

    def exposures(self, z):
        z = self.assignment(z)
        return tuple(Exposure(z[i], sum(z[j] for j in row))
                     for i, row in enumerate(self.neighbors))

    def assignments(self):
        """Enumerate only small designs (at most 50,000 assignments)."""
        if self.assignment_count > 50_000:
            raise ValueError("exact enumeration is limited to 50,000 assignments")
        for selected in combinations(range(self.n), self.treated):
            chosen = set(selected)
            yield tuple(int(i in chosen) for i in range(self.n))
