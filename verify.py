"""Check the rational certificates for additive 969/5000-Nash equilibrium."""

import argparse
from fractions import Fraction as Rat
from functools import lru_cache
from itertools import product
from typing import NamedTuple


TARGET = Rat(969, 5000)
RATE = TARGET - Rat(1, 10**6)
RATIO = RATE / (1 - RATE)
LIMIT = 1 / RATIO
MASS = Rat(3709, 5000)
ANCHOR = 1 - MASS
HALF = Rat(1, 2)
QUARTER = Rat(1, 4)
SIZE = QUARTER / ANCHOR - HALF
COST = RATE * (1 + ANCHOR)
SLOPE = Rat(9, 100)
MARGIN = Rat(1, 50000)
ROOT = 10**10
SCALES = 3709 * ROOT**2
RADIX_BITS = 44
RADIX = 2**RADIX_BITS
STEP = MASS / SCALES
GRID = 10**8
SLACK = TARGET - RATE
RETURN = RATE + SLACK / 2
ACCURACY = SLACK / 8
RUN_LIMIT = 10000
MW_SCALE = 64 * 10**6


def require(condition, detail):
    if not condition:
        raise ArithmeticError(detail)


def pos(value):
    return max(Rat(0), value)


class Band(NamedTuple):
    top: Rat
    early: Rat
    late: Rat
    cap: Rat
    price: Rat
    slope: Rat
    balance: Rat

    @property
    def floor(self):
        return pos(HALF - (self.early + self.late) / 4)

    def psi(self, tail):
        return self.price + self.slope * tail


def bands():
    data = (
        (280, 760, -200, 5375, 700, 260),
        (345, 810, -175, 5010, 700, 315),
        (415, 860, -160, 4513, 700, 367),
        (500, 900, -150, 4080, 700, 409),
        (605, 955, -125, 3626, 700, 471),
        (745, 1000, 0, 3254, 1100, 625),
        (860, 1000, 0, 3254, 1100, 540),
        (940, 1060, 50, 3201, 1090, 537),
        (995, 1110, 70, 3184, 1090, 564),
        (1040, 1160, 88, 3170, 1087, 596),
        (1075, 1206, 104, 3159, 1064, 619),
        (1103, 1240, 115, 3151, 1057, 637),
        (1125, 1270, 123, 3147, 1052, 655),
        (1143, 1293, 130, 3143, 1047, 667),
        (1155, 1311, 137, 3138, 1040, 678),
        (1165, 1325, 140, 3137, 1039, 684),
        (1175, 1338, 146, 3133, 1029, 691),
        (1185, 1350, 150, 3130, 1024, 697),
        (1195, 1365, 155, 3128, 1018, 711),
        (1208, 1380, 160, 3125, 1011, 719),
        (1225, 1404, 170, 3119, 992, 734),
        (1248, 1436, 180, 3114, 975, 753),
        (1280, 1475, 195, 3105, 956, 765),
        (1335, 1540, 218, 3093, 918, 797),
        (1435, 1700, 270, 3073, 808, 880),
        (1600, 1940, 360, 3040, 540, 970),
        (1900, 2050, 390, 3034, 350, 927),
        (0, 2100, 400, 3034, 100, 786),
    )
    for top, mean, diff, cap, price, balance in data:
        yield Band(Rat(top, 1000) if top else LIMIT, Rat(mean + diff, 1000),
                   Rat(mean - diff, 1000), Rat(cap, 10000), Rat(price, 10000),
                   SLOPE if top and top <= 605 else Rat(0), Rat(balance, 10000))


def segments(band):
    return ((band.early, band.early), (band.late, (3 * band.late - band.early) / 4))


def area(band, shift):
    """Integral of the positive part of P minus a nonnegative shift."""
    return ((MASS - HALF) * pos(band.floor - shift)
            + sum((pos(start - shift)**2 - pos(start - gate / 2 - shift)**2) / (4 * gate)
                  for gate, start in segments(band)))


def minimax(band, lower, upper):
    """Minimize the integrated three-vertex LP bound on a slope interval."""
    large = RATE * (1 + 1 / upper)
    small = RATE * (1 + lower)
    term = large - RATIO * small / band.cap
    require(0 < term <= large <= 1 and small <= band.cap, 'dual rectangle')
    factor = large / term
    budget = 1 - large - RATE * ANCHOR
    base = -(1 - RATIO) * area(band, Rat(0))
    pieces = [(band.floor, MASS - HALF, 1)]
    for gate, start in segments(band):
        pieces.extend(((start, 1 / (4 * gate), 2),
                       (start - gate / 2, -1 / (4 * gate), 2)))
    terms = [(point / scale, weight * coeff * scale**power, power)
             for point, coeff, power in pieces if point > 0
             for scale, weight in ((Rat(1), 1 - large), (factor, term))]
    knots = sorted(set([Rat(0), Rat(3)] + [point for point, _, _ in terms]))
    require(knots[-1] == 3, 'multiplier domain')
    opt = None
    for left, right in zip(knots, knots[1:]):
        quadratic, linear, constant = Rat(0), budget, base
        for point, coeff, power in terms:
            if point <= left:
                continue
            constant += coeff * point**power
            if power == 1:
                linear -= coeff
            else:
                quadratic += coeff
                linear -= 2 * coeff * point
        choices = [left, right]
        if quadratic > 0:
            root = -linear / (2 * quadratic)
            if left < root < right:
                choices.append(root)
        for shift in choices:
            candidate = ((quadratic * shift + linear) * shift + constant, shift)
            if opt is None or candidate < opt:
                opt = candidate
    value, shift = opt
    direct = (base + budget * shift + (1 - large) * area(band, shift)
              + term * area(band, factor * shift))
    require(direct == value, 'piecewise minimax check')
    return value


def cap_cover(band, lower, upper, depth=0):
    """Prove the price inequality on a closed interval, or cover both halves."""
    if minimax(band, lower, upper) <= 0:
        return 1
    require(depth < 22, ('unproved cap', band, lower, upper))
    middle = (lower + upper) / 2
    return (cap_cover(band, lower, middle, depth + 1)
            + cap_cover(band, middle, upper, depth + 1))


def hinge(left, right):
    if min(left, right) >= 0:
        return (left + right) / 8
    if max(left, right) <= 0:
        return Rat(0)
    return max(left, right)**2 / (8 * abs(left - right))


@lru_cache(maxsize=100000)
def envelope(band, first, second, tail):
    """Scalar majorant on a specified closure, including its own jump values."""
    head = (first + second) / 2
    value = band.floor * (MASS - HALF) * tail - SIZE * tail * (COST + RATE * tail)
    value += pos(SIZE * tail - head / 2)**2 / (4 * (1 + RATIO * head))
    value -= band.psi(tail) * (head - tail) + band.balance * (first - second)
    origins = ((band.early * first / 4 + band.late * second / 4 + SIZE * tail) / band.early,
               (second - first) / 4 + SIZE * tail / band.late)
    cutoff = RATIO / band.cap
    for (gate, start), mean, origin in zip(segments(band), (first, second), origins):
        end = origin - mean / 2
        left = origin - cutoff * start / gate
        right = end - cutoff * (start / gate - HALF)
        value += mean * (pos(start)**2 - pos(start - gate / 2)**2) / (4 * gate)
        value -= gate * mean * (COST + RATE * mean) / 4
        value += gate * ((1 - band.cap) * (pos(origin)**2 - pos(end)**2)
                         + band.cap * (pos(left)**2 - pos(right)**2)) / 4
        value += gate * (RATIO * hinge(left, right) + RATIO**2 / (3072 * RATE))
    return value


def curvature(band):
    early, late = band.early, band.late
    return (RATE * early / 2 + (early + late) / 32,
            RATE * late / 2 + (late**2 / early + late) / 32,
            2 * RATE * SIZE + SIZE**2 * (1 / early + 1 / late) / 2)


def box_cover(band, box, bend, depth=0):
    """Bound the entire box by corner values plus all three chord penalties."""
    costs = [weight * (right - left)**2 for weight, (left, right) in zip(bend, box)]
    biggest = max(envelope(band, *point) for point in product(*box))
    bound = biggest + sum(costs) / 8
    if bound <= -MARGIN:
        return 1, depth, bound
    require(biggest <= -MARGIN and depth < 60, ('unproved envelope', band, box, biggest))
    axis = costs.index(max(costs))
    left, right = box[axis]
    middle = (left + right) / 2
    halves = [box_cover(band, box[:axis] + (interval,) + box[axis + 1:], bend, depth + 1)
              for interval in ((left, middle), (middle, right))]
    counts, depths, bounds = zip(*halves)
    return sum(counts), max(depths), max(bounds)


def obstruction():
    """Only for the homogeneous active-column relaxation, not a game lower bound."""
    rate = Rat(19, 100)
    ratio = rate / (1 - rate)
    boundary = Rat(7, 25)
    cases = ((Rat(0), boundary, Rat(1), Rat(17, 4), Rat(4334, 10000),
              Rat(765, 1000), Rat(1), Rat(0)),
             (boundary, Rat(1), ratio, Rat(2), Rat(47, 100),
              Rat(955, 1000), HALF, Rat(85, 100)))
    for low, high, slope, trans, cut, first, other, last in cases:
        require(ratio <= slope <= 1 / ratio and ratio <= trans <= 1 / ratio, 'slopes')
        require(0 <= last <= first <= 1 and 0 <= other <= 1, 'payoff range')
        require(trans * first + other < (1-rate) * (1+trans), 'transposed cut')
        for gamma in sorted({low, high, min(high, 1-cut)}):
            require(low <= gamma <= high, 'anchor interval')
            head = min(cut, 1-gamma)
            slow = 1-gamma-head
            raw = gamma * rate + head * first + slow * last
            require(raw < 1-rate-rate/trans, 'active cut')
            require((1-head)*first - slow*last - rate*(1+slope+gamma) >= Rat(1, 5000),
                    'head obstruction')
            if gamma <= 1-cut:
                require(gamma*last + slope*head*other - rate*(1+slope+gamma) >= Rat(1, 5000),
                        'tail obstruction')


def reserves():
    """Check grid, prediction, oracle and window budgets using exact fractions."""
    require(0 < RATE < RETURN < TARGET == Rat('0.1938') < HALF and LIMIT < 5, 'rate')
    require(0 < SIZE < HALF and MASS > HALF and SLOPE <= RATE * SIZE, 'tail')
    require(QUARTER % STEP == 0 and SCALES * STEP == MASS, 'mesh')
    require(QUARTER / ANCHOR**2 <= 4 and HALF / ANCHOR**3 <= 32, 'tail density')
    require(SCALES >= ROOT**2, 'projection bound')
    require(RUN_LIMIT + 1 < RADIX and SCALES > 0 and RADIX_BITS > 1, 'runs')
    suffix = 1 + Rat(RADIX + RUN_LIMIT, RADIX * (RADIX - 1))
    require(suffix < 2, 'one tentative run plus all completed runs')
    require(Rat(RADIX, RADIX - 1) < 2, 'direct prediction')
    drift = 2 * (RUN_LIMIT + 1) * STEP
    require(2 * drift == Rat('8.0008e-20') < SLACK / 4, 'normalized skip cost')
    require(RETURN + Rat(3, GRID) < TARGET, 'rounded output')
    require(RETURN - ACCURACY - Rat(3, GRID) > RATE + SLACK / 4, 'oracle reserve')
    require(Rat(4, MW_SCALE) <= ACCURACY, 'matrix game fallback')
    projection = Rat(15, RADIX) + Rat(10, ROOT)
    error = 200 * projection + Rat(2000, RADIX) + 3000 * STEP
    require(error < MARGIN, 'window errors')
    return error


def verify():
    error = reserves()
    require(RATE * (1 + 1 / LIMIT) == RATIO, 'dominance endpoint')
    table = tuple(bands())
    require(len(table) == 28 and table[-1].top == LIMIT, 'band coverage')
    bottom, last = RATIO, None
    count, cells, deepest = 0, 0, 0
    for index, band in enumerate(table, 1):
        require(bottom < band.top <= LIMIT and RATIO < band.cap < 1, 'band')
        require(0 < band.early <= 3 and 0 < band.late <= 3, 'gates')
        require(0 <= band.slope <= RATE * SIZE, 'price slope')
        if last is not None:
            require(last.floor >= band.floor and last.psi(bottom) >= band.psi(bottom), 'jump')
        endpoint = band.cap / RATE - 1
        require(RATIO < endpoint < LIMIT, 'dominance interval')
        pieces = cap_cover(band, RATIO, endpoint)
        box = ((RATIO, LIMIT), (RATIO, LIMIT), (bottom, band.top))
        leaves, depth, bound = box_cover(band, box, curvature(band))
        require(bound <= -MARGIN, 'box cover')
        print(f'{index:2d}: {pieces} dual intervals, {leaves} boxes, depth {depth}', flush=True)
        bottom, last = band.top, band
        count += pieces
        cells += leaves
        deepest = max(deepest, depth)
    require((count, cells, deepest) == (1387, 2941, 15), 'unexpected certificate totals')
    obstruction()
    print(f'PASS: epsilon={TARGET}, {count} dual intervals, {cells} rational boxes; '
          f'window error {error} < {MARGIN}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', choices=[1], type=int, default=1)
    parser.parse_args()
    verify()
