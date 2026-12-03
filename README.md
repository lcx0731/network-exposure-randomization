# Network exposure randomization

What does an A/B comparison estimate when treatment spills over to neighbors?
This small Python project separates **assignment**, **network exposure**, and
the **effect being targeted**. It computes exact exposure probabilities under
complete randomization, estimates exposure contrasts, and checks oracle moments
against every assignment in a deterministic synthetic experiment.

The worked example has a total effect of **3**. The ordinary treated-minus-control
mean difference has expectation **9/11**, while an inverse-probability estimator
using an incomplete graph has expectation **23/9**. With the correct graph, the
exposure estimator has expectation **3**, but its randomization variability is
substantial. These are exact finite-population calculations, not fitted effects
from real people or evidence of performance on an external dataset.

![Exact network exposure audit](results/exposure_audit.png)

## What is implemented

- Exact `Fraction` marginal and pairwise probabilities for an exposure
  `(own treatment, number of treated neighbors)` on a simple undirected graph.
- A combinatorial pair calculation that accounts for adjacency, overlapping
  neighborhoods, and the fixed treatment budget without enumerating assignments.
- Horvitz–Thompson (HT) contrasts with **global positivity checks**. Unsupported
  units cause an error; weights are not clipped and the population is not silently
  changed.
- Exact **oracle** means and variances given both target potential-outcome
  vectors, including terms whose joint exposure probability is zero.
- Exhaustive reference checks, a treatment-budget sweep, and two counterexamples:
  omitted network edges and an unsupported hub in a star graph.

The core uses only the Python standard library. Matplotlib is used for the
demonstration figure; pytest runs the validation suite. The implementation is
written for this repository. It is not a replication of a field experiment or
a port of a published software package.

## Reproduce

Python 3.11 or later; CI exercises 3.11 and 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
exposure-audit --output results
```

The command writes `results/metrics.json` (exact fractions and decimal views) and
`results/exposure_audit.png`. It checks the main experiment and every supported
budget against exhaustive enumeration before writing results. There is no random
seed: no random numbers are drawn. The example is fixed synthetic data described
below. No network access or external dataset is needed after installation.

For a separate output directory and a byte-for-byte check of the numerical report:

```bash
exposure-audit --output /tmp/exposure-audit
cmp results/metrics.json /tmp/exposure-audit/metrics.json
```

The JSON report is deterministic. PNG bytes can differ across plotting-library
or font environments; numerical results do not depend on plotting. The
requirements pin the direct example/test dependencies, not all transitive packages.

## Probability model

Let `N_i` be the neighbor set of unit `i`, with degree `d_i`. The design samples
uniformly from all binary vectors `z` with exactly `m` ones, out of `n` units.
The exposure mapping is

```text
D_i(z) = (z_i, sum(z_j for j in N_i)).
```

For a target exposure `e=(a,k)`, the exact marginal probability is

```text
pi_i(a,k) = choose(d_i,k) choose(n-1-d_i, m-a-k) / choose(n,m).
```

Out-of-support binomial coefficients are zero. For two different units, fix
`z_i=a` and `z_j=b`. Remove these units from the two neighbor sets, and split all
remaining units into four cells: shared, only `i`, only `j`, and neither.
Let their sizes be `s,u,v,w`, and put

```text
r_i = k - b * 1[j in N_i]
r_j = l - a * 1[i in N_j]
t   = m - a - b.
```

If `h` shared neighbors are treated, the other treated cell counts must be
`r_i-h`, `r_j-h`, and `t-r_i-r_j+h`. Therefore the joint numerator is

```text
sum_h choose(s,h) choose(u,r_i-h) choose(v,r_j-h)
      choose(w,t-r_i-r_j+h).
```

Divide by `choose(n,m)`. At the same unit, identical exposure events have their
marginal probability and different events have probability zero. This calculation
is `O(n)` per pair after constructing the sets, using exact integer arithmetic;
it does not grow with the number of possible assignments. An oracle contrast
variance evaluates `O(n^2)` pairs. Python integer bit costs are not constant.

## Estimand and oracle variance

Each unit has specified plus and minus exposure targets `e_i+` and `e_i-`.
Assume the graph and exposure mapping are correct: assignments with the same
exposure at a unit must produce the same potential outcome at that unit.
The target and estimator are

```text
tau = (1/n) sum_i [Y_i(e_i+) - Y_i(e_i-)]

tau_hat = (1/n) sum_i [1(D_i=e_i+) Y_i_obs / pi_i+
                      - 1(D_i=e_i-) Y_i_obs / pi_i-].
```

All target marginals must be positive, including for units not observed in a
target exposure in the realized experiment. An assignment with no target events
contributes an estimate of zero; it is not dropped from the randomization law.

Index the `2n` target events by `r`, with signed weights
`w_r = sign_r * Y_r / (n*pi_r)`. Given both potential-outcome vectors,

```text
Var(tau_hat) = sum_r sum_s w_r w_s [pi_rs - pi_r*pi_s].
```

**This is an oracle benchmark, not a variance estimator available from one
experiment.** It requires outcomes that would not jointly be observed.
When `pi_rs=0`, the covariance term is still present. The diagnostic
`unit_independent_variance` omits cross-unit covariances but retains within-unit
exclusivity. It is deliberately incorrect in general, is not a bound, and should
not be used to build confidence intervals. No normal-approximation intervals or
claims of asymptotic validity are made here.

## Synthetic experiment

The graph is a 12-node cycle with extra edges `(0,6)`, `(2,8)`, `(4,10)`.
Six nodes have degree 2 and six have degree 3. For unit `i`,

```text
Y_i(z) = 1 + (i mod 4)/4 + z_i + 2 * (treated neighbors / degree).
```

The controlled direct effect is 1, and the all-treated versus all-control effect
is 3. The latter is estimated through full closed-neighborhood exposures:
`(1,d_i)` versus `(0,0)`. Global all-treated/all-control assignments need not be
in the design support: a unit's relevant **local** exposures must be observable,
and the stated exposure mapping must be sufficient.

With exactly six treated units, there are `choose(12,6)=924` assignments. Each
target exposure has probability `1/11` at degree-2 nodes and `1/33` at degree-3
nodes, so inverse weights vary threefold even though own-treatment probabilities
are all `1/2`.

The correct-mapping HT variance is `128683/5376 ≈ 23.9366`; estimates range from
`-6.875` to `20.625`. In 234 of 924 assignments, no unit receives either target
exposure. Population-level positivity does not ensure that target events appear
in a particular realized experiment. Omitting cross-unit covariances gives
`7061/192 ≈ 36.7760`, a different variance. There are 138 zero-probability joint
pairs among the 276 unordered distinct pairs of the 24 target events, including
the mutually exclusive plus/minus events at the same unit.

| Analysis of the same observed outcomes | Exact expectation | Total-effect target |
| --- | ---: | ---: |
| Correct graph, exposure HT | 3 | 3 |
| Chords omitted, exposure HT | 23/9 ≈ 2.5556 | 3 |
| Ordinary treated-minus-control mean | 9/11 ≈ 0.8182 | 3 |

For the ordinary difference, a treated unit has expected neighbor treatment
fraction `(m-1)/(n-1)`, while a control unit has `m/(n-1)`. Thus its expectation
here is `1 - 2/(n-1) = 9/11`, not even the controlled direct effect of 1.
This is a target mismatch for the all-treated/all-control effect; it does not
mean that the ordinary estimator has no well-defined randomization expectation.

For the omitted-chord mapping, degree-2 units still contribute an expected effect
of 3. At a degree-3 unit, the two cycle neighbors are fixed by the working
exposure, but the omitted neighbor has conditional treatment probabilities `1/3`
and `2/3` in the two exposures. Its contribution is `19/9`, giving the population
average `23/9`. Weighting by exact probabilities of the **wrong** exposure does
not recover the intended total effect.

The budget sweep uses the same fixed graph, outcomes, and target. Only `m=4,...,8`
support the population contrast: degree-3 nodes need four treated units for the
plus exposure and four controls for the minus exposure. A 12-node star is more
severe: at `m=6`, the hub's two full-neighborhood targets both have probability
zero. The library rejects the contrast instead of reporting a partial-population
effect as the full-population effect. Changing the randomization design or target
is a separate decision; this project does not optimize that decision.

## Minimal API example

```python
from fractions import Fraction
from exposure_randomization import CompleteRandomization, full_neighborhood

# Two disconnected pairs, with exactly two treated units.
design = CompleteRandomization([{1}, {0}, {3}, {2}], treated=2)
contrast = full_neighborhood(design)
estimate = contrast.estimate([1, 1, 0, 0], [2, 2, 0, 0])
oracle = contrast.oracle_moments([2, 2, 2, 2], [0, 0, 0, 0])
assert estimate == 6
assert oracle.mean == 2
assert oracle.variance == 8
assert contrast.probabilities[0][0] == Fraction(1, 6)
```

`HTContrast` also accepts custom per-unit plus/minus count exposures. The two
targets must differ at every unit. Outcomes accept Python integers or `Fraction`
values; floats and booleans are rejected to keep numerical semantics explicit.
Graphs and contrast targets are copied into immutable containers. Graphs must be
simple and undirected, with 2–32 units. Budgets 0 and `n` are accepted for support
diagnostics. Exhaustive assignment iteration is capped at 50,000 assignments;
the probability methods work independently of that cap.

## Validation and scope

Tests compare every marginal and pair event against direct bit-vector enumeration
for **all 64 undirected four-node graphs at all five budgets**. Additional checks
cover normalization, treatment complementation, node relabeling, the ordinary
no-interference Neyman variance, nonlinear count exposures, exact oracle moments,
zero joint probabilities, input validation, immutable inputs, and the installed
CLI. A 32-node clique verifies probability calculations without enumeration.
CI installs the package, runs tests and the full example, and compares the exact
JSON report with the committed result.

This is a small finite-population research/engineering example, not an analysis
of a real social network. It assumes uniform fixed-budget randomization,
deterministic outcomes, an undirected known graph, and interference captured by
own treatment plus neighbor count. It does not implement cluster randomization,
unknown-graph inference, observational propensity estimation, noisy-outcome
models, general exposure categories, variance estimation from observed data,
or large-network scalability. Positive probabilities alone do not ensure useful
precision or validate an exposure mapping.

## Method reference

The general design/exposure/estimand framework and exposure HT estimator are
described in [Aronow and Samii, *Estimating Average Causal Effects Under General
Interference*](https://arxiv.org/abs/1305.6156). This repository specializes to
own-treatment/neighbor-count exposures under uniform fixed-budget assignment.
The four-cell counting implementation, graph example, omission calculation,
tests, and artifacts are constructed here. The paper's conservative variance
estimators and asymptotic results are not implemented or invoked.

MIT licensed. No personal, application, or unpublished research data are used.
