"""References enumerate bit vectors directly, independently of the counting code."""

from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb

import pytest

from exposure_randomization import CompleteRandomization as Design, Exposure as E


def rows(n, edges):
    result = [set() for _ in range(n)]
    for i, j in edges:
        result[i].add(j)
        result[j].add(i)
    return result


def bit_vectors(n, m):
    return [z for z in product((0, 1), repeat=n) if sum(z) == m]


def test_every_four_node_graph_every_budget_every_event_pair():
    """64 graphs x 5 budgets, including empty/clique/adjacent/shared neighbors."""
    possible_edges = list(combinations(range(4), 2))
    for mask in range(64):
        adjacency = rows(4, [edge for bit, edge in enumerate(possible_edges) if (mask >> bit) & 1])
        events = [(i, E(a, k)) for i in range(4) for a in (0, 1) for k in range(len(adjacency[i]) + 1)]
        for m in range(5):
            d = Design(adjacency, m)
            marginal, joint = Counter(), Counter()
            assignments = bit_vectors(4, m)
            for z in assignments:
                realized = [(i, E(z[i], sum(z[j] for j in adjacency[i]))) for i in range(4)]
                marginal.update(realized)
                joint.update(product(realized, repeat=2))
            for i, ei in events:
                assert d.marginal(i, ei) == Fraction(marginal[i, ei], len(assignments))
                for j, ej in events:
                    assert d.joint(i, ei, j, ej) == Fraction(joint[(i, ei), (j, ej)], len(assignments))


def test_joint_normalizes_to_marginal_and_is_symmetric():
    d = Design(rows(7, [(0, 1), (0, 2), (0, 3), (1, 2), (2, 4), (4, 5)]), 3)
    for i in range(7):
        for a in (0, 1):
            for k in range(len(d.neighbors[i]) + 1):
                ei = E(a, k)
                for j in range(7):
                    probs = []
                    for b in (0, 1):
                        for l in range(len(d.neighbors[j]) + 1):
                            ej = E(b, l)
                            q = d.joint(i, ei, j, ej)
                            assert q == d.joint(j, ej, i, ei)
                            probs.append(q)
                    assert sum(probs) == d.marginal(i, ei)


def test_complementing_treatments_preserves_event_probabilities():
    adj = rows(7, [(0, 1), (0, 2), (0, 3), (1, 2), (2, 4), (4, 5)])
    d, complement = Design(adj, 2), Design(adj, 5)
    for i in range(7):
        for j in range(7):
            ei, ej = E(1, min(1, len(adj[i]))), E(0, 0)
            ci, cj = E(0, len(adj[i]) - ei.neighbors), E(1, len(adj[j]))
            assert d.marginal(i, ei) == complement.marginal(i, ci)
            assert d.joint(i, ei, j, ej) == complement.joint(i, ci, j, cj)


def test_large_design_probabilities_do_not_enumerate(monkeypatch):
    d = Design([set(range(32)) - {i} for i in range(32)], 16)
    def forbidden(*args, **kwargs):
        raise AssertionError("probability methods must not enumerate")
    monkeypatch.setattr(Design, "assignments", forbidden)
    assert d.assignment_count == comb(32, 16)
    assert d.marginal(0, E(1, 15)) == Fraction(1, 2)
    assert d.joint(0, E(1, 15), 1, E(0, 16)) == Fraction(8, 31)
    assert d.joint(0, E(1, 15), 1, E(1, 15)) == Fraction(15, 62)


def test_assignment_iterator_and_guard():
    for m in range(6):
        d = Design([set() for _ in range(5)], m)
        actual = list(d.assignments())
        assert set(actual) == set(bit_vectors(5, m))
        assert len(actual) == len(set(actual)) == comb(5, m)
    with pytest.raises(ValueError, match="50,000"):
        list(Design([set() for _ in range(32)], 16).assignments())


def test_same_unit_events_and_impossible_budget():
    d = Design([{1}, {0, 2}, {1}], 1)
    assert d.joint(0, E(1, 0), 0, E(1, 0)) == Fraction(1, 3)
    assert d.joint(0, E(1, 0), 0, E(0, 0)) == 0
    assert d.marginal(1, E(1, 2)) == 0


@pytest.mark.parametrize("adj,m", [
    ([{1}, set()], 1), ([{0}, set()], 1), ([[1, 1], [0]], 1),
    ([{2}, {0}], 1), ([{True}, {0}], 1), ([set()], 0),
    ([set()] * 33, 2), ([set(), set()], True), ([set(), set()], 3),
])
def test_graph_and_budget_validation(adj, m):
    with pytest.raises(ValueError):
        Design(adj, m)


def test_inputs_copied_and_strict_event_assignment_validation():
    adj = [{1}, {0}]
    d = Design(adj, 1)
    adj[0].clear()
    assert d.neighbors[0] == frozenset({1})
    for e in ((True, 0), (1, -1), (1, 32), (1.0, 0)):
        with pytest.raises(ValueError):
            E(*e)
    for i, e in ((-1, E(0, 0)), (True, E(0, 0)), (0, (0, 0)), (0, E(0, 2))):
        with pytest.raises(ValueError):
            d.marginal(i, e)
    for z in ((0,), (0, 0), (1, 1), (True, 0), (1.0, 0), (2, -1)):
        with pytest.raises(ValueError):
            d.exposures(z)
