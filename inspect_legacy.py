"""Optional localization of the earlier 0.1983 envelope, not a theorem dependency."""

import argparse
import hashlib
import runpy
from fractions import Fraction as Rat
from functools import lru_cache
from itertools import product
from pathlib import Path

if __package__:
    from .verify import hinge, pos, require
else:
    from verify import hinge, pos, require


DIGEST = '17a52739791f85493feea9057160f4f6412fbb59853577ba4153537bbbed1020'
RATE = Rat(1983, 10000)
RATIO = RATE / (1 - RATE)
CUTS = (RATIO, Rat(3, 5), Rat(68, 65), Rat(133, 65), 1 / RATIO)
TOLERANCE = Rat(1, 10**8)


@lru_cache(None)
def legacy(head, tail, low):
    gate = min(Rat(23, 10), max(Rat(1), Rat(13, 10) * tail - Rat(9, 25)))
    total = gate * head + tail
    left = total / 2 - gate
    right = (tail - gate * head) / 2
    value = gate * head / 4 - 5 * RATE * total / 8
    value += ((1 - RATIO) * total**2 + 4 * RATIO * pos(left)**2 - 4 * pos(right)**2) / (16 * gate)
    value += 2 * RATIO * hinge(left, right) - RATE * (gate * head**2 + tail**2) / 2
    value += pos(tail - head)**2 / (16 * (1 + RATIO * head))
    value -= (Rat(61, 500) + tail / 125) * (head - tail)
    variance = RATIO**2 * gate / RATE
    if not low:
        return (value + variance / 384,)
    length = (head + tail - 2 * RATIO) / (4 * (1 - RATIO))
    return value + variance / 96, value + variance * length**3 / 3


def locate(function, box, point, sample, depth=0):
    corners = [function(*pair) for pair in product(*box)]
    widths = [right - left for left, right in box]
    upper = min(max(branch) for branch in zip(*corners)) + sum(width**2 for width in widths) / 8
    inside = all(abs(end - center) <= Rat(1, 1000)
                 for interval, center in zip(box, point) for end in interval)
    if upper < sample or (inside and upper <= sample + TOLERANCE):
        return 1, upper
    require(depth < 64, 'unresolved legacy box')
    axis = int(widths[0] <= widths[1])
    left, right = box[axis]
    middle = (left + right) / 2
    halves = [locate(function, box[:axis] + (part,) + box[axis + 1:], point, sample, depth + 1)
              for part in ((left, middle), (middle, right))]
    counts, bounds = zip(*halves)
    return sum(counts), max(bounds)


def inspect(source=None):
    archived = None
    if source is not None:
        require(hashlib.sha256(source.read_bytes()).hexdigest() == DIGEST, 'archive digest mismatch')
        archived = runpy.run_path(str(source))
        require(archived['BANDS'] == CUTS, 'archived bands')
    points = ((RATIO, RATIO), (Rat('.490429'), CUTS[1]),
              (Rat('1.480815'), Rat('1.406406')), (Rat('.829137'), CUTS[3]))
    expected = ((135, -946028, -945973), (214, -11662742, -11662648),
                (706, -820831, -820731), (144, -181620964, -181620885))
    for index, point in enumerate(points):
        def value(head, tail):
            result = legacy(head, tail, index == 0)
            if archived is not None:
                require(result == archived['envelopes'](head, tail, index == 0), 'archive comparison')
            return result

        box = ((CUTS[0], CUTS[-1]), CUTS[index:index + 2])
        require(all(left <= center <= right for (left, right), center in zip(box, point)), 'sample')
        sample = min(value(*point))
        leaves, bound = locate(value, box, point, sample)
        require(sample <= bound <= sample + TOLERANCE, 'localization')
        result = leaves, sample * 10**10 // 1, -(-bound * 10**10 // 1)
        require(result == expected[index], 'legacy enclosure')
        print('band, leaves, scaled lower and upper:', index + 1, *result)
    print('PASS: historical band localization only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='compare with the hash-pinned historical verifier')
    inspect(parser.parse_args().source)
