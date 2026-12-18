# Polynomial-Time 0.1938-Approximate Nash Equilibria in Bimatrix Games

Peiwei Wu and Qian Peng · December 18, 2026 · 1.0.0  
Correspondence: Qian Peng, qianpeng@student.unimelb.edu.au

For two explicit, equally shaped, nonempty rational payoff matrices in
`[0,1]`, the full deterministic algorithm returns independent rational
strategies. Neither player's expected payoff can increase by more than
`969/5000 = 0.1938` under a unilateral deviation. This is an additive
Nash guarantee, not a bound on every supported action. The complexity
statement fixes the target and measures the binary lengths of all
numerators and denominators. It does not use the length of a compressed
decimal exponent as a substitute for that size.

`main.pdf` contains the proof, certificate parameters and references.
Rebuild from `main.tex` with `tectonic main.tex`. The Python programs use
only the standard library (tested with CPython 3.8 and 3.12). Run the
commands here from the directory containing this file. No downloads,
optimization packages or archived code are needed for the checks.

## Rational certificate

```sh
python3 -B verify.py
python3 -B -O verify.py
```

`verify.py` works as a single file. Both invocations must exit 0 with
identical output. Explicit exceptions remain active under `-O`. The
verifier regenerates the closed covers, not a list of rounded samples:

- `bands`, `area`, `minimax`, `cap_cover`: 28 bands and 1,387 dual
  intervals. A rational multiplier for each interval pays for the
  aggregate active-column constraint. Dominance covers larger slopes.
- `envelope`, `curvature`, `box_cover`: 2,941 rational boxes, maximum
  depth 15. Each bound includes all three curvature penalties. Both
  formulas at a band boundary are checked on their respective closures.
- `reserves`: the mesh, oracle, rounding and skip budgets. The window
  error is `210013223223883244581/1048576000000000000000000000 < 1/50000`.
- `obstruction`: the separate limitation at 0.19 of one relaxation,
  not a lower bound for games or an ingredient of the main contradiction.

The program checks finite arithmetic. It does not formalize the analytic
reduction, prove bit complexity by testing, or run the game algorithm.

## Solver

Keep `solve_nash.py` beside `verify.py`; it imports constants and a check
function without running the cover. For example:

```sh
python3 -B solve_nash.py --no-warmup <<'JSON'
{"R":[["8907/17500","8907/17500"],[1,0]],"C":[[1,0],[0,1]]}
JSON
```

This takes one primary call and returns row `(3/4, 1/4)` and column
`(141076571, 58923429)/200000000`. JSON decimal tokens and fraction
strings are parsed exactly. For the Python interface, pass `Fraction`
values or strings for intended rationals; a supplied float denotes its
binary value. The output gives fraction strings in `row`, `col` and
`regrets`, plus the successful branch, primary call count and completed
sparse run exponents. The solver rechecks all unilateral deviations on
the original game after undoing any swap and rounding the result.

For a player with `d` actions, the anchor, stored responses, primary
queries and output use denominator `10^8 d` before reduction. Optional
mixed probes use exact **unrounded** strategies. The small bit bound
applies to the strategy pair, not to the exact regret strings or the
whole diagnostic record.

- Exit 0 means a checked answer. Exit 2 with `status: inconclusive` means
  the primary-call budget (`--budget`, default 64) or a pivot budget was
  reached. This bounded wrapper need not succeed. Invalid game data are
  rejected. The primary count excludes probes, security and transpose tests.
- `--full` permits the entire mathematical algorithm, including the
  multiplicative-weights fallback and a fresh direct search. The time
  bound is polynomial for the fixed target but has an astronomical
  constant. It is not a promise of completion on finite hardware.
- `--no-warmup` skips the initial candidate profiles. `--no-probes` skips
  the extra response tests. Neither option removes the transpose screen.

### Why the sparse error bound holds

Write `B = 2^44`, `J = 10000`, `K = 3709 * 10^20`, `h = 1/(5 * 10^23)`.
For a nonempty suffix let `e` be its largest stored exponent, including
the capped floor of the base-`B` logarithm of a positive tentative age.
If `e < K`, at most `J` completed runs have length at most `B^e` each,
and at most one tentative run has length strictly below `B^(e+1)`.
Consequently `B^e <= n < (B+J) B^e`. For
`F(n) = h sum_{i=1}^K min(1,n/B^i)`, the first `e` terms saturate, the
next costs at most one, and the rest cost at most
`(B+J) sum_{t=2}^infinity B^(-t) = (B+J)/(B(B-1))`. Thus
`0 <= F(n)/h - e <= 1 + (B+J)/(B(B-1)) < 2`. This includes `e = 0`
and requires no tentative run. Empty suffixes and `e = K` are exact.
Summation by parts pairs at most `J+1` cumulative errors with differences
of adjacent probability vectors, including the anchor. Each difference
has total variation at most one. The resulting normalized separation
cost is at most `4(J+1)h = 8.0008e-20 < 10^(-6)/4`.

### Finite negative control

```sh
python3 -B check_delay.py
```

The two-by-two example takes 0, 1 and 21 primary calls with both optional
accelerators, probes alone and neither, respectively. For the paper's
six-by-five game, warmup uses zero primary calls; without
warmup, probes succeed after one. With both disabled, the default limit
is inconclusive. The script records 71 actual failures that reached the
skip routine. The complete predictor state repeats after failures 63 and
67, including a period of four distinct jumps. The 10,000-run guard then
forces a restart in full mode. The script checks the rounding inequality
that implies at least `2^4400000000000000` failed direct calls for these
opt-out settings; it does **not** execute them. This is not a lower bound
in the input length or a cycle of the exact reference trace.

## Context and optional historical comparison

The one-third-plus-slack bimatrix result is due to Deligkas, Fasoulakis
and Markakis, not to the team studying graphical-game hardness. The paper
compares the November 25 Cogentic manuscript (1/5), the November 28
Gondauri preprint (124/625), and the December single-filter barriers.
The difference from 124/625 is 23/5000. The cited preprint guarantees
are reported comparisons, not proof dependencies or a claim of priority.

`python3 -B inspect_legacy.py` reproduces the four-band localization of
the earlier unpublished 0.1983 envelope using the included formulas. It
checks 135, 214, 706 and 144 leaves, respectively. This comparison is
not part of `verify.py`. To compare every evaluation to your own copy
of the historical verifier, pass `--source PATH` to `inspect_legacy.py`.
The optional file is executed only after matching SHA-256
`17a52739791f85493feea9057160f4f6412fbb59853577ba4153537bbbed1020`.
There is no assumed directory layout.

## Author contributions and disclosure

Peiwei Wu and Qian Peng conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.

See `CITATION.cff` for citation metadata and `LICENSE` for the MIT terms.
