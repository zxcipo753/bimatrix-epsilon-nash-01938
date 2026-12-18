"""Compute a 969/5000-Nash pair from JSON on stdin, or report a bounded cutoff."""

import argparse
import json
import sys
from fractions import Fraction as Rat
from math import gcd
from typing import NamedTuple

if __package__:
    from .verify import (ACCURACY, GRID, MW_SCALE, RADIX_BITS, RATE, RETURN,
                         RUN_LIMIT, SCALES, SLACK, STEP, TARGET, require)
else:
    from verify import (ACCURACY, GRID, MW_SCALE, RADIX_BITS, RATE, RETURN,
                        RUN_LIMIT, SCALES, SLACK, STEP, TARGET, require)


def transpose(matrix):
    return tuple(zip(*matrix))


def rational(value):
    if not isinstance(value, Rat) and hasattr(value, 'as_integer_ratio'):
        return Rat(*value.as_integer_ratio())
    return Rat(value)


def game(first, second):
    require(all(not isinstance(matrix, (str, bytes, dict)) for matrix in (first, second)),
            'expected two payoff matrices')
    first, second = tuple(first), tuple(second)
    require(all(not isinstance(line, (str, bytes, dict)) for line in first + second),
            'expected payoff rows')
    payoffs = tuple(tuple(tuple(map(rational, line)) for line in matrix)
                    for matrix in (first, second))
    left, right = payoffs
    require(len(left) == len(right) > 0 and len(left[0]) > 0, 'empty or unmatched game')
    for line in left + right:
        require(len(line) == len(left[0]) and min(line) >= 0 and max(line) <= 1,
                'rectangular payoffs in [0,1] required')
    return left, right


def dot(left, right):
    require(len(left) == len(right), 'dot dimension')
    return sum((entry * mass for entry, mass in zip(left, right) if mass), Rat(0))


def scores(matrix, mix):
    return tuple(dot(line, mix) for line in matrix)


def unit(size, index):
    return tuple(Rat(pos == index) for pos in range(size))


def distribution(strategy, size):
    require(len(strategy) == size and all(isinstance(val, Rat) for val in strategy)
            and min(strategy) >= 0 and sum(strategy) == 1, 'not a rational distribution')


def mix(left, right, weight):
    return tuple(before + weight * (after - before) for before, after in zip(left, right))


def rounded(strategy):
    """Project to a fixed denominator by largest remainders, breaking ties by index."""
    denom = GRID * len(strategy)
    counts = [mass * denom // 1 for mass in strategy]
    missing = denom - sum(counts)
    order = sorted(range(len(strategy)), key=lambda pos: counts[pos] - strategy[pos] * denom)
    for pos in order[:missing]:
        counts[pos] += 1
    result = tuple(Rat(count, denom) for count in counts)
    distribution(result, len(strategy))
    require(sum(abs(val - old) for val, old in zip(result, strategy)) <= Rat(2, GRID), 'rounding')
    return result


def checked_saddle(matrix, row, col, tolerance):
    distribution(row, len(matrix))
    distribution(col, len(matrix[0]))
    lower = min(scores(transpose(matrix), row))
    upper = max(scores(matrix, col))
    require(0 <= upper - lower <= tolerance, ('saddle residual', lower, upper))
    return row, col, lower, upper


def packing(matrix, limit):
    """Fraction-free packing LP with a pivot budget. Return None on budget exhaustion."""
    height, width = len(matrix), len(matrix[0])
    scale = 1
    for line in matrix:
        for val in line:
            scale = scale // gcd(scale, val.denominator) * val.denominator
    basic = list(range(width, width + height))
    tableau = [[(val + 2) * scale // 1 for val in line]
               + [int(pos == slot) for slot in range(height)] + [1]
               for pos, line in enumerate(matrix)]
    tableau.append([-1] * width + [0] * (height + 1))
    previous = 1
    count = 0
    while True:
        prices = tableau[-1][:-1]
        if limit is not None and count < 4 * (width + height):
            best = min(prices)
            enter = prices.index(best) if best < 0 else None
        else:
            enter = next((idx for idx, val in enumerate(prices) if val < 0), None)
        if enter is None:
            break
        if limit is not None and count >= limit:
            return None
        _, _, leave = min((Rat(line[-1], line[enter]), basic[pos], pos)
                          for pos, line in enumerate(tableau[:-1]) if line[enter] > 0)
        source = tableau[leave]
        pivot = source[enter]
        for pos, line in enumerate(tableau):
            if pos != leave:
                factor = line[enter]
                tableau[pos] = [(pivot * old - factor * val) // previous
                                for old, val in zip(line, source)]
        previous = pivot
        basic[leave] = enter
        count += 1
    optimum = tableau[-1][-1]
    row = tuple(Rat(price, optimum) for price in tableau[-1][width:-1])
    col = [Rat(0)] * width
    for pos, index in enumerate(basic):
        if index < width:
            col[index] = Rat(tableau[pos][-1], optimum)
    return checked_saddle(matrix, row, tuple(col), Rat(0))


def no_regret(matrix, scale=MW_SCALE):
    """Rational multiplicative weights; the full horizon is impractical."""
    height, width = len(matrix), len(matrix[0])
    rounds = scale**2 * height.bit_length()
    weights = [Rat(1)] * height
    counts = [0] * width
    accumulated = [Rat(0)] * height
    columns = transpose(matrix)
    for _ in range(rounds):
        total = sum(weights)
        chosen = min(range(width), key=lambda pos: dot(columns[pos], weights))
        counts[chosen] += 1
        for pos, val in enumerate(columns[chosen]):
            accumulated[pos] += weights[pos] / total
            weights[pos] *= 1 + (val + 1) / (2 * scale)
    return checked_saddle(matrix, tuple(val / rounds for val in accumulated),
                          tuple(Rat(val, rounds) for val in counts), Rat(4, scale))


class PivotBudgetExceeded(Exception):
    pass


def saddle(matrix, allow_fallback=True):
    result = packing(matrix, 32 * (len(matrix) + len(matrix[0]))**2)
    if result is not None:
        return result
    if not allow_fallback:
        raise PivotBudgetExceeded
    result = no_regret(matrix)
    require(result[3] - result[2] <= ACCURACY, 'MW accuracy')
    return result


def regrets(first, second, row, col):
    distribution(row, len(first))
    distribution(col, len(first[0]))
    own, other = scores(first, col), scores(transpose(second), row)
    return max(own) - dot(row, own), max(other) - dot(col, other)


def repair(first, second, row, col, rate):
    own, other = scores(first, col), scores(transpose(second), row)
    left, right = max(own) - dot(row, own), max(other) - dot(col, other)
    if (1 - rate) * max(left, right) + rate * min(left, right) > rate:
        return None
    if left > rate:
        row = mix(unit(len(row), own.index(max(own))), row, rate / left)
    elif right > rate:
        col = mix(unit(len(col), other.index(max(other))), col, rate / right)
    require(max(regrets(first, second, row, col)) <= rate, 'repair failed')
    return row, col


class Witness(NamedTuple):
    row: tuple
    slope: Rat
    active: int
    primal: tuple


def separation(first, second, witness, query, rate):
    baseline = scores(transpose(first), query)
    moves = scores(transpose(second), query)
    benefit = scores(transpose(first), witness.row)
    return tuple((val - old + witness.slope * (moves[witness.active] - other))
                 / (1 + witness.slope) - rate
                 for val, old, other in zip(benefit, baseline, moves))


def query(first, second, row, rate=RATE, accept=RETURN, oracle=saddle):
    """Test a fixed strategy against all actions; return a pair or a dual witness."""
    baseline = scores(transpose(first), row)
    moves = scores(transpose(second), row)
    active = moves.index(max(moves))
    gaps = tuple(moves[active] - val for val in moves)
    actions = tuple(tuple((1 - weight) * (entry - old) + weight * gap
                          for entry, old, gap in zip(line, baseline, gaps))
                    for line in first for weight in (rate, 1 - rate))
    dual, col, lower, upper = oracle(actions)
    require(0 <= upper - lower <= ACCURACY, 'matrix game residual')
    if upper <= accept:
        answer = repair(first, second, row, col, accept)
        require(answer is not None, 'LP primal')
        return answer, None
    weights = tuple((1 - rate) * dual[pos] + rate * dual[pos+1]
                    for pos in range(0, len(dual), 2))
    total = sum(weights)
    response = tuple(val / total for val in weights)
    witness = Witness(response, 1 / total - 1, active, col)
    distribution(response, len(row))
    ratio = rate / (1 - rate)
    require(ratio <= witness.slope <= 1 / ratio and lower > accept - ACCURACY > rate,
            'dual slope or separation reserve')
    require(min(separation(first, second, witness, row, rate)) == lower - rate, 'separation')
    return None, witness


def probe(first, second, row, witness, oracle):
    """Test unrounded mixed probes with full, not restricted, matrix games."""
    col = witness.primal
    own = scores(first, col)
    rival = scores(transpose(second), witness.row)
    best_row = unit(len(first), own.index(max(own)))
    best_col = unit(len(col), rival.index(max(rival)))
    again = scores(first, best_col)
    follow = unit(len(first), again.index(max(again)))
    probes = (mix(row, witness.row, Rat(1, 4)), mix(row, best_row, Rat(1, 2)),
              mix(mix(row, witness.row, Rat(2, 3)), follow, Rat(1, 4)), witness.row)
    for test in dict.fromkeys(probes):
        answer, _ = query(first, second, test, oracle=oracle)
        if answer is not None:
            return answer
    for test in (mix(col, best_col, Rat(1, 3)), mix(col, best_col, Rat(3, 4))):
        answer, _ = query(transpose(second), transpose(first), test, oracle=oracle)
        if answer is not None:
            return answer[::-1]
    return None


def compressed(anchor, runs, level=0, current=None):
    """Saturated mass model of a suffix padded with a tentative run."""
    result = list(anchor)
    if current is not None:
        result = list(mix(anchor, current, level * STEP))
    for exponent, response in reversed(runs):
        if exponent > level:
            for idx, val in enumerate(response):
                result[idx] += (exponent - level) * STEP * (val - anchor[idx])
            level = exponent
    return tuple(result)


def skip(first, second, anchor, runs, witness):
    """Scan affine margins for one frozen column and round the first crossing down."""
    def margins(level):
        predicted = compressed(anchor, runs, level, witness.row)
        return separation(first, second, witness, predicted, RATE + SLACK / 4)

    lower, before = 0, margins(0)
    require(min(before) >= 0, 'insufficient skip reserve')
    for upper in sorted({level for level, _ in runs if level} | {SCALES}):
        after = margins(upper)
        if min(after) < 0:
            increment = min((upper - lower) * left // (left - right)
                            for left, right in zip(before, after) if right < 0)
            return lower + increment
        lower, before = upper, after
    raise ArithmeticError('constant continuation contradicts the certificate')


def direct(anchor, sums, count):
    """Count complete windows exactly, assigning all longer windows to the anchor."""
    result = list(anchor)
    width = 1 << RADIX_BITS
    while width <= count:
        for idx, val in enumerate(anchor):
            result[idx] += STEP * ((sums[count][idx] - sums[count-width][idx]) / width - val)
        width <<= RADIX_BITS
    return tuple(result)


class Solution(NamedTuple):
    row: tuple
    col: tuple
    regrets: tuple
    branch: str
    queries: int
    runs: tuple


def quick(first, second):
    height, width = len(first), len(first[0])
    row, col = (Rat(1, height),) * height, (Rat(1, width),) * width
    answer = repair(first, second, row, col, RETURN)
    if answer is not None:
        return answer
    maxima = tuple(map(max, transpose(first)))
    for idx, line in enumerate(second):
        best = max(line)
        for dest, val in enumerate(line):
            if best - val <= RETURN and maxima[dest] - first[idx][dest] <= RETURN:
                return unit(height, idx), unit(width, dest)
    rival = transpose(second)
    for iteration in range(1, 9):
        own, other = scores(first, col), scores(rival, row)
        row = mix(row, unit(height, own.index(max(own))), Rat(1, iteration))
        col = mix(col, unit(width, other.index(max(other))), Rat(1, iteration))
        answer = repair(first, second, row, col, RETURN)
        if answer is not None:
            return answer
    return None


def solve(first, second, budget=64, probes=True, warmup=True):
    """Return a Solution or None at a cutoff. Only budget=None enables full search."""
    return search(game(first, second), budget, probes, warmup)


def search(original, budget, probes, warmup):
    try:
        return run(original, budget, probes, warmup)
    except PivotBudgetExceeded:
        require(budget is not None, 'unexpected full-mode cutoff')
        return None


def run(original, budget, probes, warmup):
    first, second = original
    require(budget is None or budget >= 1, 'positive budget required')
    swapped = False
    used = 0
    runs = []

    def oracle(matrix):
        return saddle(matrix, allow_fallback=budget is None)

    def finish(pair, branch):
        oriented = pair[::-1] if swapped else pair
        left, right = map(rounded, oriented)
        gaps = regrets(*original, left, right)
        require(0 <= min(gaps) and max(gaps) <= RETURN + Rat(3, GRID) < TARGET,
                'invalid return')
        return Solution(left, right, gaps, branch, used, tuple(level for level, _ in runs))

    if warmup:
        answer = quick(first, second)
        if answer is not None:
            return finish(answer, 'warmup')
    anchor, col, _, high_row = oracle(first)
    alternate, row, _, high_col = oracle(transpose(second))
    if max(high_row, high_col) <= RETURN:
        return finish((row, col), 'security')
    if high_col > high_row:
        first, second, anchor = transpose(second), transpose(first), alternate
        swapped = True
    anchor = rounded(anchor)
    require(min(scores(transpose(first), anchor)) >= RATE, 'anchor')
    sums = {0: tuple(Rat(0) for _ in anchor)}
    count = 0
    while budget is None or used < budget:
        sparse = len(runs) < RUN_LIMIT
        if sparse:
            predicted = compressed(anchor, runs)
        else:
            require(count.bit_length() <= RADIX_BITS * (SCALES + 1), 'exhausted')
            predicted = direct(anchor, sums, count)
        current = rounded(predicted)
        answer, witness = query(first, second, current, oracle=oracle)
        used += 1
        if answer is not None:
            return finish(answer, 'primary')
        if probes:
            answer = probe(first, second, current, witness, oracle)
            if answer is not None:
                return finish(answer, 'probe')
        if used == 1:
            for index in range(len(second[0])):
                pure = unit(len(second[0]), index)
                answer, _ = query(transpose(second), transpose(first), pure, oracle=oracle)
                if answer is not None:
                    return finish(answer[::-1], 'transpose')
        witness = witness._replace(row=rounded(witness.row))
        if sparse:
            exponent = skip(first, second, anchor, runs, witness)
            runs.append((exponent, witness.row))
        else:
            sums[count + 1] = tuple(val + prob for val, prob in zip(sums[count], witness.row))
            count += 1
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=[1], default=1)
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument('--budget', type=int, default=64, help='primary calls, not LPs (default: 64)')
    limits.add_argument('--full', action='store_true',
                        help='enable the theoretical fallback and restart, potentially infeasible')
    parser.add_argument('--no-probes', action='store_true')
    parser.add_argument('--no-warmup', action='store_true')
    args = parser.parse_args()
    if args.budget < 1:
        parser.error('the budget must be positive')
    try:
        payload = json.load(sys.stdin, parse_float=Rat)
        matrices = game(payload['R'], payload['C'])
    except (ArithmeticError, KeyError, TypeError, ValueError) as error:
        print(json.dumps({'status': 'invalid input', 'detail': str(error)}), file=sys.stderr)
        return 1
    result = search(matrices, budget=None if args.full else args.budget,
                    probes=not args.no_probes, warmup=not args.no_warmup)
    if result is None:
        print(json.dumps({'status': 'inconclusive', 'budget': args.budget}))
        return 2
    print(json.dumps(result._asdict(), default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
