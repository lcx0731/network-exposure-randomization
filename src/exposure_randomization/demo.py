"""Deterministic synthetic network experiment; all 924 assignments are examined."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

from .design import CompleteRandomization, Exposure
from .estimation import PositivityError, full_neighborhood


def graph(chords=True):
    rows = [set() for _ in range(12)]
    edges = [(i, (i + 1) % 12) for i in range(12)]
    if chords:
        edges += [(0, 6), (2, 8), (4, 10)]
    for i, j in edges:
        rows[i].add(j)
        rows[j].add(i)
    return tuple(frozenset(row) for row in rows)


def baseline(i):
    return 1 + Fraction(i % 4, 4)


def outcomes(neighbors, z):
    """Known synthetic truth: baseline + own treatment + 2*treated fraction."""
    return tuple(baseline(i) + z[i] + 2 * Fraction(sum(z[j] for j in row), len(row))
                 for i, row in enumerate(neighbors))


def moments(values):
    values = tuple(values)
    mean = sum(values, Fraction(0)) / len(values)
    return mean, sum(((v - mean) ** 2 for v in values), Fraction(0)) / len(values)


def checked(condition, message):
    if not condition:
        raise ArithmeticError(message)


def encode(value):
    if isinstance(value, Fraction):
        return {"exact": str(value), "decimal": float(value)}
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


def run(output):
    true_graph = graph()
    design = CompleteRandomization(true_graph, 6)
    ht = full_neighborhood(design)
    misspecified = full_neighborhood(CompleteRandomization(graph(chords=False), 6))
    plus, minus = outcomes(true_graph, (1,) * 12), outcomes(true_graph, (0,) * 12)
    oracle = ht.oracle_moments(plus, minus)
    estimates, naive, omitted = [], [], []
    no_target_events = 0
    for z in design.assignments():
        y = outcomes(true_graph, z)
        estimates.append(ht.estimate(z, y))
        omitted.append(misspecified.estimate(z, y))
        naive.append(sum((v for v, bit in zip(y, z) if bit), Fraction(0)) / 6
                     - sum((v for v, bit in zip(y, z) if not bit), Fraction(0)) / 6)
        exps = design.exposures(z)
        no_target_events += all(e != p and e != m for e, p, m in zip(exps, ht.plus, ht.minus))
    ht_mean, ht_var = moments(estimates)
    checked((ht_mean, ht_var) == (oracle.mean, oracle.variance), "joint-probability moments disagree with enumeration")
    naive_mean, naive_var = moments(naive)
    omitted_mean, omitted_var = moments(omitted)
    checked(naive_mean == Fraction(9, 11), "assignment-only expectation reference failed")
    checked(omitted_mean == Fraction(23, 9), "omitted-chord expectation reference failed")
    budgets = []
    for m in range(1, 12):
        d = CompleteRandomization(true_graph, m)
        try:
            estimator = full_neighborhood(d)
        except PositivityError as error:
            budgets.append({"treated": m, "supported": False, "reason": str(error)})
            continue
        result = estimator.oracle_moments(plus, minus)
        values = [estimator.estimate(z, outcomes(true_graph, z)) for z in d.assignments()]
        checked(moments(values) == (result.mean, result.variance), "budget audit failed")
        budgets.append({"treated": m, "supported": True,
                        "assignments": d.assignment_count,
                        "max_inverse_probability": max(1 / p for ps in estimator.probabilities for p in ps),
                        "oracle_variance": result.variance,
                        "unit_independent_variance": result.unit_independent_variance})
    star = CompleteRandomization((frozenset(range(1, 12)),) + tuple(frozenset({0}) for _ in range(11)), 6)
    star_plus, star_minus = star.marginal(0, Exposure(1, 11)), star.marginal(0, Exposure(0, 0))
    checked(star_plus == star_minus == 0, "star support counterexample failed")
    try:
        full_neighborhood(star)
    except PositivityError:
        pass
    else:
        raise ArithmeticError("unsupported star contrast was not rejected")
    report = {
        "data": "Deterministic synthetic cycle with chords (0,6), (2,8), (4,10); no sampled or private data.",
        "outcome_model": "Y_i(z) = 1 + (i mod 4)/4 + z_i + 2 * treated_neighbor_fraction",
        "units": 12, "treated": 6, "assignments": design.assignment_count,
        "target_all_treated_minus_all_control": oracle.mean,
        "controlled_direct_effect": Fraction(1),
        "probability_by_degree": {str(degree): design.marginal(i, ht.plus[i]) for i, row in enumerate(true_graph) for degree in [len(row)]},
        "correct_mapping_ht": {"mean": ht_mean, "variance": ht_var,
                               "min": min(estimates), "max": max(estimates),
                               "unit_independent_variance_negative_control": oracle.unit_independent_variance,
                               "zero_joint_pairs_among_24_target_events": oracle.zero_joint_pairs,
                               "assignments_without_any_target_exposure": no_target_events},
        "assignment_only_difference_in_means": {"mean": naive_mean, "variance": naive_var,
                                               "bias_for_total_effect": naive_mean - oracle.mean},
        "omitted_chords_ht": {"mean": omitted_mean, "variance": omitted_var,
                              "bias_for_total_effect": omitted_mean - oracle.mean},
        "budget_sweep": budgets,
        "star_hub": {"full_treated_probability": star_plus, "full_control_probability": star_minus,
                     "population_contrast_rejected": True},
        "validation": {"main_moments_equal_exhaustive_enumeration": True,
                       "supported_budget_moments_equal_exhaustive_enumeration": True},
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(encode(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    plot(output, true_graph, estimates, naive, omitted, budgets, report)
    return encode(report)


def plot(output, neighbors, estimates, naive, omitted, budgets, report):
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    blue, orange, green = "#21618c", "#c65d22", "#26734d"
    ax = axes[0, 0]
    xy = [(math.cos(2 * math.pi * i / 12), math.sin(2 * math.pi * i / 12)) for i in range(12)]
    for i, row in enumerate(neighbors):
        for j in row:
            if i < j:
                chord = (j - i) == 6
                ax.plot([xy[i][0], xy[j][0]], [xy[i][1], xy[j][1]], color=orange if chord else "#aab7b8",
                        linestyle="--" if chord else "-", zorder=1)
    for degree, color in ((2, blue), (3, orange)):
        ids = [i for i, row in enumerate(neighbors) if len(row) == degree]
        ax.scatter([xy[i][0] for i in ids], [xy[i][1] for i in ids], s=310, color=color,
                   label=f"degree {degree}: target probability 1/{11 if degree == 2 else 33}", zorder=2)
    for i, (x, y) in enumerate(xy):
        ax.text(x, y, str(i), color="white", ha="center", va="center", zorder=3)
    ax.set(aspect="equal", xlim=(-1.25, 1.25), ylim=(-1.3, 1.3), title="Synthetic network: 12 units, exactly 6 treated")
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), frameon=False, markerscale=0.6)
    ax = axes[0, 1]
    for values, label, color in ((estimates, "Correct-mapping HT", blue), (naive, "Assignment-only mean difference", orange)):
        counts = Counter(values)
        ordered = sorted(counts)
        cumulative = 0
        ys = []
        for value in ordered:
            cumulative += counts[value]
            ys.append(cumulative / len(values))
        ax.step([float(v) for v in ordered], ys, where="post", color=color, label=label)
    ax.axvline(3, color=green, linestyle="--", label="Total-effect target = 3")
    ax.set(title="Exact randomization distributions (924 assignments)", xlabel="Estimate", ylabel="Cumulative probability", ylim=(0, 1.03))
    ax.legend(loc="lower right", fontsize=8)
    ax = axes[1, 0]
    means = [float(moments(v)[0]) for v in (estimates, omitted, naive)]
    bars = ax.bar(["Correct graph\nHT", "Chords omitted\nHT", "Assignment only\nmean difference"], means, color=[blue, orange, "#7f8c8d"])
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in means], padding=4)
    ax.axhline(3, color=green, linestyle="--", label="Total effect = 3")
    ax.axhline(1, color="#884ea0", linestyle=":", label="Controlled direct effect = 1")
    ax.set(title="Weighting needs the intended exposure mapping", ylabel="Exact expectation", ylim=(0, 3.7))
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1, 1]
    valid = [row for row in budgets if row["supported"]]
    for key, label, color in (("oracle_variance", "Exact oracle SD", blue), ("unit_independent_variance", "Cross-unit covariance omitted", orange)):
        ax.plot([row["treated"] for row in valid], [math.sqrt(float(row[key])) for row in valid], "o-", color=color, label=label)
    ax.axvspan(0.5, 3.5, facecolor="#eeeeee", hatch="///", edgecolor="#cccccc")
    ax.axvspan(8.5, 11.5, facecolor="#eeeeee", hatch="///", edgecolor="#cccccc")
    ax.set(title="Budget changes precision and support", xlabel="Number treated (out of 12)", ylabel="Randomization SD", xticks=list(range(1, 12)), xlim=(0.5, 11.5))
    ax.legend(fontsize=8)
    ax.text(0.5, -0.21, "Hatched budgets: population contrast fails positivity", transform=ax.transAxes, ha="center", fontsize=9)
    fig.suptitle("Network exposure audit | exact finite-population calculations, synthetic outcomes", fontsize=14)
    fig.savefig(output / "exposure_audit.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps({"assignments": report["assignments"],
                      "ht_mean": report["correct_mapping_ht"]["mean"],
                      "ht_variance": report["correct_mapping_ht"]["variance"],
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
