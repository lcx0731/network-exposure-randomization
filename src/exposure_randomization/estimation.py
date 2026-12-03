"""Exposure-contrast estimation, plus explicitly oracle design moments."""

from dataclasses import dataclass, field
from fractions import Fraction

from .design import CompleteRandomization, Exposure


class PositivityError(ValueError):
    """Some target potential outcomes cannot be observed under this design."""


def exact_vector(values, n):
    values = tuple(values)
    if len(values) != n or any(type(v) not in (int, Fraction) for v in values):
        raise ValueError("outcomes must be n Python ints or Fractions; floats are rejected")
    return tuple(Fraction(v) for v in values)


@dataclass(frozen=True)
class OracleMoments:
    mean: Fraction
    variance: Fraction
    unit_independent_variance: Fraction
    zero_joint_pairs: int


@dataclass(frozen=True)
class HTContrast:
    """Population mean of plus minus minus, with unit-specific exposure targets.

    Positivity is checked for ALL units, not only the realized observations.
    No clipping or post hoc dropping of unsupported units is performed.
    """

    design: CompleteRandomization
    plus: tuple[Exposure, ...]
    minus: tuple[Exposure, ...]
    probabilities: tuple[tuple[Fraction, ...], ...] = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.design, CompleteRandomization):
            raise ValueError("design must be CompleteRandomization")
        plus, minus = tuple(self.plus), tuple(self.minus)
        if len(plus) != self.design.n or len(minus) != self.design.n:
            raise ValueError("one plus and minus exposure is required per unit")
        bad = []
        probabilities = []
        for label, events in (("plus", plus), ("minus", minus)):
            row = []
            for i, event in enumerate(events):
                p = self.design.marginal(i, event)
                row.append(p)
                if not p:
                    bad.append(f"{label}[{i}]")
            probabilities.append(tuple(row))
        if any(a == b for a, b in zip(plus, minus)):
            raise ValueError("plus and minus exposures must differ at every unit")
        if bad:
            raise PositivityError("zero-probability target events: " + ", ".join(bad))
        object.__setattr__(self, "plus", plus)
        object.__setattr__(self, "minus", minus)
        object.__setattr__(self, "probabilities", tuple(probabilities))

    def estimate(self, z, observed_outcomes):
        exposures = self.design.exposures(z)
        outcomes = exact_vector(observed_outcomes, self.design.n)
        total = Fraction(0)
        for events, ps, sign in zip((self.plus, self.minus), self.probabilities, (1, -1)):
            total += sum((sign * y / p for e, target, y, p
                          in zip(exposures, events, outcomes, ps) if e == target), Fraction(0))
        return total / self.design.n

    def oracle_moments(self, plus_outcomes, minus_outcomes):
        """Exact mean/variance assuming a correctly specified exposure mapping.

        Requires BOTH potential-outcome vectors. This is a synthetic benchmark,
        not an estimator of variance from one experiment. Zero joint inclusion
        probabilities are retained and contribute covariance terms.

        The additional unit_independent_variance deliberately omits cross-unit
        covariances while retaining within-unit exclusivity; it is a diagnostic
        negative control, NOT a variance estimate or bound.
        """
        d = self.design
        yp, ym = exact_vector(plus_outcomes, d.n), exact_vector(minus_outcomes, d.n)
        terms = []
        for events, ps, ys, sign in zip((self.plus, self.minus), self.probabilities, (yp, ym), (1, -1)):
            terms.extend((i, e, p, sign * y / (p * d.n))
                         for i, (e, p, y) in enumerate(zip(events, ps, ys)))
        variance, independent, zero_pairs = Fraction(0), Fraction(0), 0
        for a, (i, ei, pi, wi) in enumerate(terms):
            for b in range(a, len(terms)):
                j, ej, pj, wj = terms[b]
                q = d.joint(i, ei, j, ej)
                contribution = (1 if a == b else 2) * wi * wj * (q - pi * pj)
                variance += contribution
                if i == j:
                    independent += contribution
                if a != b and q == 0:
                    zero_pairs += 1
        if variance < 0:
            raise ArithmeticError("negative exact variance: internal inconsistency")
        return OracleMoments(sum((a - b for a, b in zip(yp, ym)), Fraction(0)) / d.n,
                             variance, independent, zero_pairs)


def full_neighborhood(design):
    """All treated in the closed neighborhood versus all control."""
    return HTContrast(design,
                      tuple(Exposure(1, len(row)) for row in design.neighbors),
                      tuple(Exposure(0, 0) for _ in design.neighbors))
