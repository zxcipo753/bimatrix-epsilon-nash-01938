"""Replay the two delay examples, without executing the direct restart."""

from fractions import Fraction as Rat
from unittest.mock import patch

if __package__:
    from . import solve_nash as solver
    from .verify import GRID, RADIX_BITS, RUN_LIMIT, SCALES, STEP, require
else:
    import solve_nash as solver
    from verify import GRID, RADIX_BITS, RUN_LIMIT, SCALES, STEP, require


def state(runs):
    records = []
    highest = 0
    for level, response in reversed(runs):
        if level > highest:
            records.append((level, response))
            highest = level
    return tuple(records), frozenset(level for level, _ in runs)


def check():
    constant = Rat(8907, 17500)
    small = (((constant, constant), (1, 0)), ((1, 0), (0, 1)))
    for warmup, probes, calls in ((True, True, 0), (False, True, 1), (False, False, 21)):
        result = solver.solve(*small, warmup=warmup, probes=probes)
        require(result is not None and result.queries == calls, 'two-by-two delay')
    earlier, later = result.runs[:2]
    require(0 < earlier < later - 1 and earlier + 3 <= SCALES, 'tentative age range')
    radix = 2**RADIX_BITS
    length_lower = radix + 1 - Rat(1, radix)
    extra_lower = 1 + length_lower * (Rat(1, radix**2) + Rat(1, radix**3))
    extra_upper = 1 + Rat(radix + RUN_LIMIT, radix * (radix - 1))
    require(1 + Rat(1, radix - 1) < extra_lower < extra_upper < 2, 'tentative suffix regression')
    print('Two-by-two primary calls: 0 with warmup, 1 with probes only, 21 with neither')

    units = tuple(solver.unit(5, index) for index in range(5))
    first = ((Rat(1, 5),) * 5,) + units[1:] + units[:1]
    second = (units[0],) + units
    anchor = solver.unit(6, 0)
    row_game = solver.saddle(first, allow_fallback=False)
    col_game = solver.saddle(solver.transpose(second), allow_fallback=False)
    require(row_game[0] == anchor and row_game[2:] == col_game[2:] == (Rat(1, 5),) * 2,
            'security values or orientation')
    for warmup, calls, regrets in ((True, 0, (0, Rat(2, 15))), (False, 1, (Rat(1, 10),) * 2)):
        result = solver.solve(first, second, warmup=warmup)
        require(result is not None and (result.queries, result.regrets) == (calls, regrets),
                'accelerated return')
        print('warmup:', warmup, 'primary calls:', calls, 'regrets:', *regrets)
    require(solver.solve(first, second, warmup=False, probes=False) is None, 'bounded exit')

    history = []
    original = solver.skip

    def observe(rows, cols, fixed, runs, witness):
        require(fixed == anchor and len(runs) == len(history), 'prefix')
        jump = original(rows, cols, fixed, runs, witness)
        require(0 <= jump < SCALES, 'jump')
        history.append((state(runs), witness, jump))
        return jump

    with patch.object(solver, 'skip', observe):
        result = solver.solve(first, second, budget=71, warmup=False, probes=False)
    require(result is None and len(history) == 71, 'not all failures reached the predictor')
    require(history[63:67] == history[67:71], 'period-four state recurrence')
    jumps = tuple(entry[2] for entry in history[63:67])
    require(len(set(jumps)) == 4 and RUN_LIMIT == 10000, 'period or guard')
    print('Equal states after 63 and 67 failures; repeated jumps:', *jumps)
    threshold = 10**14
    require(threshold < SCALES and threshold * STEP < Rat(1, 2 * GRID * len(anchor)),
            'rounding radius')
    print(f'PASS: at least 2^{RADIX_BITS * threshold} failed direct calls by the rounding bound')


if __name__ == '__main__':
    check()
