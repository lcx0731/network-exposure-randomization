from dataclasses import FrozenInstanceError
from fractions import Fraction as F
from itertools import product

import pytest

from exposure_randomization import CompleteRandomization as Design, Exposure as E
from exposure_randomization import HTContrast, PositivityError, full_neighborhood


def exact_moments(values):
    mean = sum(values, F(0)) / len(values)
    return mean, sum(((v - mean) ** 2 for v in values), F(0)) / len(values)


def test_no_interference_reduces_to_difference_in_means_and_neyman_variance():
    d = Design([set()] * 4, 2)
    ht = full_neighborhood(d)
    yp, ym = [2, 3, 4, 5], [0, 1, 2, 3]
    values = []
    for z in d.assignments():
        y = [yp[i] if z[i] else ym[i] for i in range(4)]
        difference = sum(v for bit, v in zip(z, y) if bit) / F(2) - sum(v for bit, v in zip(z, y) if not bit) / F(2)
        assert ht.estimate(z, y) == difference
        values.append(difference)
    oracle = ht.oracle_moments(yp, ym)
    assert (oracle.mean, oracle.variance) == exact_moments(values) == (2, F(5, 3))


def test_general_count_contrast_oracle_matches_exhaustive_randomization():
    adj = [{1, 2, 5}, {0, 2}, {0, 1, 3}, {2, 4}, {3, 5}, {0, 4}]
    d = Design(adj, 3)
    ht = HTContrast(d, [E(1, 1)] * 6, [E(0, 1)] * 6)
    def potential(i, own, k):
        return F(i - 3, 2) + own * F(i + 2, 3) + F(k * k, 5)
    yp, ym = [potential(i, 1, 1) for i in range(6)], [potential(i, 0, 1) for i in range(6)]
    values = []
    for z in product((0, 1), repeat=6):
        if sum(z) == 3:
            values.append(ht.estimate(z, [potential(i, z[i], sum(z[j] for j in adj[i])) for i in range(6)]))
    oracle = ht.oracle_moments(yp, ym)
    assert (oracle.mean, oracle.variance) == exact_moments(values)
    assert oracle.zero_joint_pairs >= 6  # Within-unit mutually exclusive targets.
    assert oracle.variance != oracle.unit_independent_variance


def test_zero_joint_probabilities_are_retained_in_oracle_variance():
    # Paired neighbors: m=2. Only 2/6 assignments contain any target event.
    d = Design([{1}, {0}, {3}, {2}], 2)
    ht = full_neighborhood(d)
    values = [ht.estimate(z, [z[i] + z[next(iter(d.neighbors[i]))] for i in range(4)]) for z in d.assignments()]
    oracle = ht.oracle_moments([2] * 4, [0] * 4)
    assert (oracle.mean, oracle.variance) == (2, 8) == exact_moments(values)
    assert values.count(0) == 4
    assert oracle.zero_joint_pairs > 4
    assert oracle.unit_independent_variance == 5


def test_positivity_is_global_not_conditioned_on_observed_events():
    star = Design([{1, 2, 3, 4}, {0}, {0}, {0}, {0}], 2)
    with pytest.raises(PositivityError, match=r"plus\[0\].*minus\[0\]"):
        full_neighborhood(star)
    for m in (0, 4):
        with pytest.raises(PositivityError):
            full_neighborhood(Design([set()] * 4, m))


def test_relabeling_preserves_estimates_and_oracle_moments():
    d = Design([{1}, {0, 2}, {1, 3}, {2, 4}, {3, 5}, {4}], 3)
    perm = [3, 0, 4, 1, 5, 2]  # new index of old node
    adj = [set() for _ in range(6)]
    for old, row in enumerate(d.neighbors):
        adj[perm[old]] = {perm[j] for j in row}
    def relabel(values):
        output = [None] * 6
        for old, value in enumerate(values):
            output[perm[old]] = value
        return output
    left, right = full_neighborhood(d), full_neighborhood(Design(adj, 3))
    yp, ym = [1, -2, 3, 0, 4, -1], [-1, 2, 0, 3, -2, 1]
    assert left.oracle_moments(yp, ym) == right.oracle_moments(relabel(yp), relabel(ym))
    for z in d.assignments():
        y = [F(i, 3) + sum(z[j] for j in d.neighbors[i]) for i in range(6)]
        assert left.estimate(z, y) == right.estimate(relabel(z), relabel(y))


def test_outcome_scaling_and_contrast_reversal():
    d = Design([{1}, {0}, {3}, {2}], 2)
    ht = full_neighborhood(d)
    reverse = HTContrast(d, ht.minus, ht.plus)
    yp, ym = [2, -1, 0, 3], [0, 1, 4, -2]
    result = ht.oracle_moments(yp, ym)
    scaled = ht.oracle_moments([7 * y for y in yp], [7 * y for y in ym])
    rev = reverse.oracle_moments(ym, yp)
    assert scaled.mean == 7 * result.mean
    assert scaled.variance == 49 * result.variance
    assert rev.mean == -result.mean and rev.variance == result.variance


def test_contrast_and_outcome_validation_and_immutability():
    d = Design([set()] * 4, 2)
    p, m = [E(1, 0)] * 4, [E(0, 0)] * 4
    ht = HTContrast(d, p, m)
    p[0] = E(0, 0)
    assert ht.plus[0] == E(1, 0)
    with pytest.raises(FrozenInstanceError):
        ht.plus = ()
    for pp, mm in (([], m), (m, m), ([None] * 4, m)):
        with pytest.raises(ValueError):
            HTContrast(d, pp, mm)
    for y in ([1, 2], [1, 2, 3, 4.0], [1, 2, True, 4], [1, 2, "3", 4]):
        with pytest.raises(ValueError):
            ht.estimate([1, 1, 0, 0], y)
        with pytest.raises(ValueError):
            ht.oracle_moments(y, [0] * 4)
