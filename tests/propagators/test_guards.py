###############################################################################
# __   _            _____    _____
# | \ | |          / ____|  / ____|
# |  \| |  _   _  | |      | (___
# | . ` | | | | | | |       \___ \
# | |\  | | |_| | | |____   ____) |
# |_| \_|  \__,_|  \_____| |_____/
#
# Fast constraint solving in Python  - https://github.com/yangeorget/nucs
#
# Copyright 2024-2027 - Yan Georget
###############################################################################
import functools
import random

import numpy as np
import pytest

from nucs.constants import EVENT_MASK_MIN_MAX, PROP_CONSISTENCY, PROP_FLAG_REPORTS_CHANGES
from nucs.problems.problem import OFFSETS_STATE, OFFSETS_STATE_HINT, Problem
from nucs.propagators.element_l_eq_c_propagator import compute_domains_element_l_eq_c
from nucs.propagators.element_l_eq_propagator import compute_domains_element_l_eq
from nucs.propagators.guards import (
    GUARD_BIAS,
    clear_guard,
    guard_inner_value,
    guard_nothing,
    guard_unbound,
    guard_value,
    guard_value_and_neighbor,
    tighten_guard,
    write_guard,
)
from nucs.propagators.propagators import (
    ALG_ELEMENT_L_EQ,
    ALG_ELEMENT_L_EQ_C,
    ALG_EQ_C_IMP,
    ALG_EQ_C_REIF,
    ALG_EQ_IMP,
    ALG_EQ_REIF,
    ALG_LEQ_C,
    ALG_LEQ_C_IMP,
    ALG_LEQ_C_REIF,
    ALG_LINEAR_NEQ_C,
    ALG_NEQ,
    ALG_NEQ_C_IMP,
    ALG_NEQ_C_REIF,
    ALG_NEQ_IMP,
    ALG_NEQ_REIF,
    ALGORITHM_FLAGS,
    COMPUTE_DOMAINS_FCTS,
    GET_COMPLEXITY_FCTS,
    GET_TRIGGERS_FCTS,
    get_state_sz,
    register_propagator,
)
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.buckets import STORAGE_OFFSET
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.propagation_steps import update_propagators, utrail_state_prefix
from nucs.solvers.searches import Search
from nucs.solvers.tree_search_solver import TreeSearchSolver
from nucs.statistics import STATS_ALG_IDX_FILTER_NB, STATS_ALG_WIDTH, STATS_IDX_SOLVER_CHOICE_NB, STATS_MAX

INT32_MAX = np.iinfo(np.int32).max
INT32_MIN = np.iinfo(np.int32).min

B = (0, 1)  # a free boolean
ELEMENT = [(0, 9), (0, 9), (2, 12), (0, 9), (0, 20), (0, 3), (1, 11)]  # l0 to l4, i, v


class TestGuards:
    @pytest.mark.parametrize(
        "guard,domain,woken",
        [
            # a new state block has no guard, also for the smallest minimum
            (None, (INT32_MIN, 10), True),
            (None, (-5, 5), True),
            # the two bounds must be strictly outside
            ((4, 4), (3, 5), False),
            ((4, 4), (4, 5), True),
            ((4, 4), (3, 4), True),
            ((-4, -4), (-5, 0), False),
            ((-4, -4), (-4, 0), True),
            # each side has its own value
            ((6, 2), (5, 3), False),
            ((6, 2), (6, 7), True),
            ((6, 2), (1, 2), True),
            # the int32 limits
            ((INT32_MAX, INT32_MIN), (0, 0), False),
            ((INT32_MIN, INT32_MIN), (INT32_MIN, 0), True),
        ],
    )
    def test_update_propagators(self, guard: tuple[int, int] | None, domain: tuple[int, int], woken: bool) -> None:
        problem = Problem([(0, 1), (0, 1), (0, 1)])
        problem.add_propagator(ALG_LEQ_C, [2, 0], [0])  # not on x1
        problem.add_propagator(ALG_NEQ, [0, 1])
        solver = BacktrackSolver(problem, log_level="ERROR")
        if guard is not None:
            start, end = problem.offsets[1:3, OFFSETS_STATE]
            write_guard(solver.state[start:end], 2, 1, *guard)
        assert _get_woken(solver, 1, domain) == [0, woken]

    @pytest.mark.parametrize("bounds", [(0, 1), (0, 2), (-3, 4), (INT32_MIN, INT32_MAX), (INT32_MAX - 1, INT32_MAX)])
    def test_guard_unbound(self, bounds: tuple[int, int]) -> None:
        # the guard accepts the domain that it was written for, and no bound domain
        state = np.zeros(2, dtype=np.int32)
        guard_unbound(state, 1, 0, np.array(bounds, dtype=np.int32))
        middle = (bounds[0] + bounds[1]) >> 1
        expected = np.zeros(2, dtype=np.int32)
        write_guard(expected, 1, 0, middle + 1, middle)
        assert state.tolist() == expected.tolist()
        assert bounds[0] < middle + 1 and bounds[1] > middle

    @pytest.mark.parametrize("value", [INT32_MIN, INT32_MIN + 1, 0, INT32_MAX - 1, INT32_MAX])
    def test_guards_at_the_int32_limits(self, value: int) -> None:
        # a guard that goes out of the int32 range must not wrap: it can only accept fewer changes
        state = np.zeros(2, dtype=np.int32)
        guard_value(state, 1, 0, value)
        assert _get_guard(state) == (min(value + 1, INT32_MAX), max(value - 1, INT32_MIN))
        for x in ((value, INT32_MAX), (INT32_MIN, value)):
            if x[0] < x[1]:
                guard_value_and_neighbor(state, 1, 0, np.array(x, dtype=np.int32), value)
                below, above = _get_guard(state)
                assert {below, above} in ({value, value + 1}, {value - 1, value})
                assert x[0] < below == above + 1 and x[1] > above
        clear_guard(state, 1, 0)
        assert _get_guard(state) == (INT32_MIN, INT32_MAX)

    def test_tighten_guard(self) -> None:
        state = np.zeros(2, dtype=np.int32)
        guard_nothing(state, 1, 0)
        assert _get_guard(state) == (INT32_MAX, INT32_MIN)
        # each side keeps its strongest condition
        for below, above, expected in ((5, 2, (5, 2)), (4, 1, (4, 2)), (6, 3, (4, 3))):
            tighten_guard(state, 1, 0, below, above)
            assert _get_guard(state) == expected

    def test_guards_are_the_last_cells(self) -> None:
        # a report cell, then the guards of x0 and x1
        state = np.full(5, 7, dtype=np.int32)
        guard_inner_value(state, 2, 1, 3)
        assert state[:3].tolist() == [7, 7, 7]
        assert state[4] == 3

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    @pytest.mark.parametrize("algorithm,parameters", [(ALG_NEQ, []), (ALG_LINEAR_NEQ_C, [1, -1, 0])])
    def test_forbidden_value_that_becomes_a_bound(
        self, solver_class: type[TreeSearchSolver], algorithm: int, parameters: list[int]
    ) -> None:
        # x != y with x = 5, and z <= y: the decision z = 5 gives y >= 5, and x != y must then give y >= 6. A propagator
        # that wakes only when a variable becomes bound misses it, and makes 54 choices with BacktrackSolver and 49 with
        # LcgSolver. Without the guards, the 48 choices need 36 calls.
        problem = Problem([(5, 5), (0, 9), (0, 9)])
        problem.add_propagator(algorithm, [0, 1], parameters)
        problem.add_propagator(ALG_LEQ_C, [2, 1], [0])
        solver = solver_class(problem, searches=[Search([2, 1])], log_level="ERROR")
        solutions = [tuple(solution) for solution in solver.solve()]
        assert sorted(solutions) == [(5, y, z) for y in range(10) for z in range(y + 1) if y != 5]
        assert solver.statistics[STATS_IDX_SOLVER_CHOICE_NB] == 48
        assert _get_call_nb(solver) == 22

    @pytest.mark.parametrize(
        "algorithms,domains,parameters,variable,accepted,rejected",
        [
            # b implies x = c: only the loss of c decides
            ([ALG_EQ_C_IMP], [B, (0, 9)], [5], 1, [(5, 5), (0, 5)], [(6, 9), (0, 4)]),
            # x = c is decided when x loses c, or is c
            ([ALG_EQ_C_REIF, ALG_NEQ_C_REIF, ALG_NEQ_C_IMP], [B, (0, 9)], [5], 1, [(5, 6)], [(5, 5), (6, 9), (0, 4)]),
            ([ALG_EQ_C_REIF, ALG_NEQ_C_REIF, ALG_NEQ_C_IMP], [B, (0, 5)], [5], 1, [(4, 5)], [(5, 5), (0, 4)]),
            # x != c must hold: c must become a bound
            ([ALG_EQ_C_REIF], [(0, 0), (0, 9)], [5], 1, [(4, 6)], [(5, 9), (0, 5)]),
            ([ALG_NEQ_C_REIF, ALG_NEQ_C_IMP], [(1, 1), (0, 9)], [5], 1, [(4, 6)], [(5, 9), (0, 5)]),
            # b implies x = y: 7 is the common value
            ([ALG_EQ_IMP], [B, (0, 9), (5, 14)], [], 1, [(7, 7)], [(8, 9), (0, 6)]),
            ([ALG_EQ_IMP], [B, (0, 9), (5, 14)], [], 2, [(7, 7)], [(8, 14), (5, 6)]),
            # x = y is decided when they are disjoint, or bound to the same value
            ([ALG_EQ_REIF, ALG_NEQ_REIF, ALG_NEQ_IMP], [B, (0, 9), (5, 14)], [], 1, [(7, 8)], [(7, 7), (0, 6)]),
            ([ALG_EQ_REIF, ALG_NEQ_REIF, ALG_NEQ_IMP], [B, (0, 9), (5, 14)], [], 2, [(7, 7)], [(8, 14), (5, 6)]),
            ([ALG_EQ_REIF, ALG_NEQ_REIF, ALG_NEQ_IMP], [B, (7, 7), (5, 14)], [], 2, [(7, 8)], [(7, 7), (8, 14)]),
            # x != y must hold
            ([ALG_EQ_REIF], [(0, 0), (0, 9), (5, 14)], [], 1, [(7, 8)], [(7, 7), (0, 6)]),
            ([ALG_NEQ_REIF, ALG_NEQ_IMP], [(1, 1), (0, 9), (5, 14)], [], 2, [(7, 8)], [(7, 7), (8, 14)]),
            ([ALG_NEQ], [(0, 9), (5, 14)], [], 1, [(7, 8)], [(7, 7), (8, 14)]),
            ([ALG_EQ_REIF], [(0, 0), (7, 7), (5, 14)], [], 2, [(6, 8)], [(7, 14), (5, 7)]),
            ([ALG_NEQ_REIF, ALG_NEQ_IMP], [(1, 1), (0, 9), (7, 7)], [], 1, [(6, 8)], [(7, 9), (0, 7)]),
            # x = y must hold: each change filters
            ([ALG_EQ_REIF, ALG_EQ_IMP], [(1, 1), (0, 9), (0, 9)], [], 1, [], [(0, 8), (1, 9)]),
            ([ALG_NEQ_REIF], [(0, 0), (0, 9), (0, 9)], [], 2, [], [(0, 8), (1, 9)]),
            # b implies x <= y + 2: x_min <= 5 <= y_max + 2
            ([ALG_LEQ_C_IMP], [B, (0, 9), (0, 9)], [2], 1, [(5, 9), (0, 0)], [(6, 9)]),
            ([ALG_LEQ_C_IMP], [B, (0, 9), (0, 9)], [2], 2, [(0, 3), (9, 9)], [(0, 2)]),
            # x <= y + 2 is decided when it is false, or when y_min + 2 < 6 <= x_max is false
            ([ALG_LEQ_C_REIF], [B, (0, 9), (0, 9)], [2], 1, [(5, 6)], [(6, 9), (0, 5)]),
            ([ALG_LEQ_C_REIF], [B, (0, 9), (0, 9)], [2], 2, [(3, 3)], [(4, 9), (0, 2)]),
            # x <= y + 2, or its negation, must hold
            ([ALG_LEQ_C_REIF, ALG_LEQ_C_IMP], [(1, 1), (0, 9), (0, 9)], [2], 1, [], [(1, 9)]),
            ([ALG_LEQ_C_REIF], [(0, 0), (0, 9), (0, 9)], [2], 1, [], [(0, 8)]),
            # l_i = v, i in 0..3: l0 must meet v, and has the minimum of v
            ([ALG_ELEMENT_L_EQ], ELEMENT, [], 0, [(1, 9), (0, 1)], [(2, 9), (0, 0)]),
            # l1 is not an end of i, and is not the only one with a bound of v
            ([ALG_ELEMENT_L_EQ], ELEMENT, [], 1, [(9, 9), (0, 0)], []),
            # l2 has the maximum of v, l3 must only meet v, and l4 is not in the range of i
            ([ALG_ELEMENT_L_EQ], ELEMENT, [], 2, [(11, 12)], [(2, 10), (12, 12)]),
            ([ALG_ELEMENT_L_EQ], ELEMENT, [], 3, [(9, 9), (0, 1)], [(0, 0)]),
            ([ALG_ELEMENT_L_EQ], ELEMENT, [], 4, [(20, 20)], []),
            # each change of i and of v
            ([ALG_ELEMENT_L_EQ], ELEMENT, [], 5, [], [(1, 3), (0, 2)]),
            ([ALG_ELEMENT_L_EQ], ELEMENT, [], 6, [], [(2, 11), (1, 10)]),
            # l1 supports the two bounds of v, l0 and l2 must only meet v
            ([ALG_ELEMENT_L_EQ], [(0, 9), (-1, 12), (0, 9), (0, 2), (3, 5)], [], 0, [(5, 9), (0, 3)], [(6, 9), (0, 2)]),
            ([ALG_ELEMENT_L_EQ], [(0, 9), (-1, 12), (0, 9), (0, 2), (3, 5)], [], 1, [(3, 5)], [(4, 12), (-1, 4)]),
            ([ALG_ELEMENT_L_EQ], [(0, 9), (-1, 12), (0, 9), (0, 2), (3, 5)], [], 2, [(5, 9), (0, 3)], [(6, 9), (0, 2)]),
            # only l1 has 3, the minimum of v
            ([ALG_ELEMENT_L_EQ], [(4, 9), (0, 4), (4, 9), (0, 2), (3, 9)], [], 1, [(3, 4)], [(4, 4), (0, 2)]),
            # the call narrows v to 0..9, and writes the guards for these bounds
            ([ALG_ELEMENT_L_EQ], [(0, 8), (0, 9), (0, 1), (-5, 20)], [], 0, [(0, 3)], [(1, 8)]),
            # i = 1: only l1 matters
            ([ALG_ELEMENT_L_EQ], [(0, 9), (0, 9), (1, 1), (1, 11)], [], 0, [(9, 9)], []),
            ([ALG_ELEMENT_L_EQ], [(0, 9), (0, 9), (1, 1), (1, 11)], [], 1, [], [(2, 9), (1, 8)]),
            # the call narrows i to 1..2, and writes the guards for this range
            ([ALG_ELEMENT_L_EQ], [(8, 9), (0, 9), (0, 9), (0, 2), (0, 5)], [], 0, [(9, 9)], []),
            ([ALG_ELEMENT_L_EQ], [(8, 9), (0, 9), (0, 9), (0, 2), (0, 5)], [], 1, [(0, 5)], [(1, 9), (0, 4)]),
            # l_i = 5, i in 0..2: the two ends of i must keep 5
            ([ALG_ELEMENT_L_EQ_C], [(0, 9), (0, 9), (0, 9), (0, 2)], [5], 0, [(5, 9), (5, 5)], [(6, 9), (0, 4)]),
            ([ALG_ELEMENT_L_EQ_C], [(0, 9), (0, 9), (0, 9), (0, 2)], [5], 1, [(6, 9), (0, 4)], []),
            ([ALG_ELEMENT_L_EQ_C], [(0, 9), (0, 9), (0, 9), (0, 2)], [5], 2, [(0, 5)], [(6, 9), (0, 4)]),
        ],
    )
    def test_changes_that_need_a_call(
        self,
        algorithms: list[int],
        domains: list[tuple[int, int]],
        parameters: list[int],
        variable: int,
        accepted: list[tuple[int, int]],
        rejected: list[tuple[int, int]],
    ) -> None:
        for algorithm in algorithms:
            problem = Problem(list(domains))
            problem.add_propagator(algorithm, range(len(domains)), parameters)
            solver = BacktrackSolver(problem, log_level="ERROR")
            start, end = problem.offsets[:2, OFFSETS_STATE]
            box = np.array(domains, dtype=np.int32)
            prop_parameters = np.array(parameters, dtype=np.int32)
            assert COMPUTE_DOMAINS_FCTS[algorithm](box, prop_parameters, solver.state[start:end]) == PROP_CONSISTENCY
            for woken, changes in enumerate((accepted, rejected)):
                for change in changes:
                    assert _get_woken(solver, variable, change) == [woken], f"algorithm {algorithm}: {change}"

    @pytest.mark.parametrize("algorithm,neq", [(ALG_EQ_REIF, 0), (ALG_NEQ_REIF, 1), (ALG_NEQ_IMP, 1)])
    @pytest.mark.parametrize("bound,other", [(1, 2), (2, 1)])
    def test_guards_after_a_backtrack(self, algorithm: int, neq: int, bound: int, other: int) -> None:
        # a call keeps the common value 3. Then x != y must hold with x = 1, and the call guards 1 in y. After the
        # backtrack, the old guard of x would accept (3, 5), and that of y then accepts (0, 2): disjoint, with no call.
        # The box of test_guards_are_sound is too small for this case
        problem = Problem([B, (0, 5), (0, 5)])
        problem.add_propagator(algorithm, [0, 1, 2])
        solver = BacktrackSolver(problem, log_level="ERROR")
        prop_state = solver.state[slice(*problem.offsets[:2, OFFSETS_STATE])]
        parameters = np.zeros(0, dtype=np.int32)
        node = np.array([B, (0, 5), (0, 5)], dtype=np.int32)
        node[bound] = (1, 5)
        assert COMPUTE_DOMAINS_FCTS[algorithm](node.copy(), parameters, prop_state) == PROP_CONSISTENCY
        assert _get_woken(solver, bound, (3, 5)) == [0]
        node[0] = neq
        node[bound] = 1
        assert COMPUTE_DOMAINS_FCTS[algorithm](node, parameters, prop_state) == PROP_CONSISTENCY
        assert _get_woken(solver, other, (0, 2)) == [0]
        assert _get_woken(solver, bound, (3, 5)) == [1]

    def test_guards_of_a_second_call(self) -> None:
        # the first call watches l4 to l7, each for one reason: the two ends of i, and the two bounds of v. The second
        # one does the same with l0 to l3, and l4 to l7 accept all the changes again
        problem = Problem([(3, 5), (0, 5), (3, 9), (3, 5)] * 2 + [(0, 7), (0, 9)])
        problem.add_propagator(ALG_ELEMENT_L_EQ, range(10))
        solver = BacktrackSolver(problem, log_level="ERROR")
        prop_state = solver.state[slice(*problem.offsets[:2, OFFSETS_STATE])]
        for i, watched in (((4, 7), range(4, 8)), ((0, 3), range(4))):
            box = np.array([*problem.domains[:8], i, (0, 9)], dtype=np.int32)
            assert compute_domains_element_l_eq(box, np.zeros(0, np.int32), prop_state) == PROP_CONSISTENCY
            assert [_get_woken(solver, variable, (10, 10)) for variable in range(8)] == [
                [variable in watched] for variable in range(8)
            ]

    def test_local_guards_are_valid_below_the_call(self) -> None:
        # i = 2: the guard of l1 accepts all the changes. The engine sets the first cell to 0 before the call, and only
        # then logs it, so the backtrack to the node where i is 1..2 gives 0: the guard of l1 is not used there
        problem = Problem([(0, 9), (0, 9), (0, 9), (1, 2)])
        problem.add_propagator(ALG_ELEMENT_L_EQ_C, range(4), [5])
        solver = BacktrackSolver(problem, log_level="ERROR")
        prop_state = solver.state[slice(*problem.offsets[:2, OFFSETS_STATE])]
        parameters = np.array([5], dtype=np.int32)
        assert _get_woken(solver, 0, (6, 9)) == [1]  # no call yet
        compute_domains_element_l_eq_c(np.array([(0, 9), (0, 9), (0, 9), (1, 2)], np.int32), parameters, prop_state)
        assert [_get_woken(solver, variable, (6, 9)) for variable in range(3)] == [[0], [1], [1]]
        utrail_sz = utrail_state_prefix(
            solver.state,
            solver.utrail_log,
            solver.utrail_indices,
            0,
            0,
            problem.offsets[0, OFFSETS_STATE],
            problem.offsets[0, OFFSETS_STATE_HINT],
            ALGORITHM_FLAGS[ALG_ELEMENT_L_EQ_C],
        )
        assert utrail_sz == 1
        assert solver.utrail_log[0].tolist() == [problem.offsets[0, OFFSETS_STATE], 0]
        assert [_get_woken(solver, variable, (6, 9)) for variable in range(3)] == [[1], [1], [1]]

    @pytest.mark.parametrize("seed", range(20))
    def test_guards_of_elements_keep_the_search(self, seed: int) -> None:
        # as test_guards_keep_the_search. An element of a list is the index or the value of another one, and a list can
        # have a variable more than once
        results = []
        for replace in (_get_unguarded, lambda algorithm: algorithm):
            rng = random.Random(seed)
            problem = Problem([(0, rng.randint(2, 5)) for _ in range(9)])
            for _ in range(4):
                variables = [rng.randrange(9) for _ in range(rng.randint(4, 6))]
                if rng.random() < 0.7:
                    problem.add_propagator(replace(ALG_ELEMENT_L_EQ), [*variables, rng.randrange(9)])
                else:
                    problem.add_propagator(replace(ALG_ELEMENT_L_EQ_C), variables, [rng.randint(0, 3)])
            for _ in range(3):
                problem.add_propagator(ALG_LEQ_C, sorted(rng.sample(range(9), 2)), [rng.randint(-1, 0)])
            results.append(_get_search(problem))
        assert results[1] == results[0]

    @pytest.mark.parametrize("seed", range(20))
    def test_guards_of_comparisons_keep_the_search(self, seed: int) -> None:
        # as test_guards_keep_the_search, with the reified comparisons; the b of one is an operand of another one
        guarded = [ALG_EQ_C_IMP, ALG_EQ_C_REIF, ALG_NEQ_C_IMP, ALG_NEQ_C_REIF, ALG_EQ_IMP, ALG_EQ_REIF, ALG_NEQ_IMP]
        guarded += [ALG_NEQ_REIF, ALG_LEQ_C_IMP, ALG_LEQ_C_REIF, ALG_NEQ]
        results = []
        for replace in (_get_unguarded, lambda algorithm: algorithm):
            rng = random.Random(seed)
            problem = Problem([(0, 1)] * 5 + [(0, rng.randint(3, 6)) for _ in range(4)])
            for algorithm in rng.choices(guarded, k=9):
                b = rng.randrange(5)
                variables = rng.sample([variable for variable in range(9) if variable != b], 2)
                if algorithm in guarded[:4]:
                    problem.add_propagator(replace(algorithm), [b, variables[0]], [rng.randint(0, 5)])
                elif algorithm == ALG_NEQ:
                    problem.add_propagator(replace(algorithm), variables)
                else:
                    offset = [rng.randint(-2, 2)] if algorithm in guarded[8:10] else []
                    problem.add_propagator(replace(algorithm), [b, *variables], offset)
            problem.add_propagator(ALG_LEQ_C, [5, 6], [0])
            results.append(_get_search(problem))
        assert results[1] == results[0]

    @pytest.mark.parametrize("seed", range(10))
    def test_guards_keep_the_search(self, seed: int) -> None:
        # the guards remove only calls that change nothing: the search must be the same as without them, also after the
        # backtracks, which do not restore the guards. The number of calls is not compared: a skipped call also changes
        # the order of the queue, and the model of the seed 3 makes more calls with the guards
        results = []
        for algorithm in (_get_unguarded(ALG_LINEAR_NEQ_C), ALG_LINEAR_NEQ_C):
            rng = random.Random(seed)
            problem = Problem([(0, rng.randint(2, 6)) for _ in range(6)])
            for _ in range(6):
                variables = [rng.randrange(6) for _ in range(rng.randint(2, 3))]  # with copies
                coefficients = [rng.choice([-2, -1, 1, 2]) for _ in variables]
                problem.add_propagator(algorithm, variables, [*coefficients, rng.randint(-2, 6)])
            for _ in range(3):
                problem.add_propagator(ALG_LEQ_C, sorted(rng.sample(range(6), 2)), [rng.randint(0, 1)])  # no cycle
            results.append(_get_search(problem))
        assert results[1] == results[0]


@functools.cache
def _get_unguarded(algorithm: int) -> int:
    """
    Registers a copy of a guarded propagator whose guards the engine does not read, and returns it.
    """
    return register_propagator(
        GET_TRIGGERS_FCTS[algorithm],
        GET_COMPLEXITY_FCTS[algorithm],
        COMPUTE_DOMAINS_FCTS[algorithm],
        # the same block, with the cells of the guards
        get_state_fct=lambda n, parameters: get_state_sz(algorithm, n, parameters),
        reports_changes=bool(ALGORITHM_FLAGS[algorithm] & PROP_FLAG_REPORTS_CHANGES),
    )


def _get_search(problem: Problem) -> tuple[list[tuple[int, ...]], int]:
    """
    Returns the solutions of a problem, in the order of the search, and the number of choices.
    """
    solver = BacktrackSolver(problem, log_level="ERROR")
    solutions = [tuple(solution) for solution in solver.solve()]
    return solutions, int(solver.statistics[STATS_IDX_SOLVER_CHOICE_NB])


def _get_guard(state: np.ndarray) -> tuple[int, int]:
    """
    Returns the below and above values of the guard of the last variable.
    """
    return int(state[-2]) ^ GUARD_BIAS, int(state[-1])


def _get_woken(solver: BacktrackSolver, variable: int, domain: tuple[int, int]) -> list[int]:
    """
    Returns, for each propagator, whether a change of a variable to a domain puts it in the queue. The variable then gets
    its domain again.
    """
    problem = solver.problem
    bounds = slice(2 * variable, 2 * variable + 2)
    previous = solver.state[bounds].copy()
    solver.triggered_propagators[:] = 0
    solver.state[bounds] = domain
    update_propagators(
        solver.state,
        solver.triggered_propagators,
        solver.entailed,
        problem.triggers,
        problem.triggers_offsets,
        problem.propagator_infos,
        variable,
        EVENT_MASK_MIN_MAX,
        -1,
    )
    solver.state[bounds] = previous
    start = STORAGE_OFFSET + problem.propagator_nb
    return [int(queued) for queued in solver.triggered_propagators[start : start + problem.propagator_nb]]


def _get_call_nb(solver: TreeSearchSolver) -> int:
    """
    Returns the number of calls of the first propagator of the problem, and of those with the same algorithm.
    """
    algorithm = solver.problem.propagators[0][1]
    return int(solver.statistics[STATS_MAX + STATS_ALG_WIDTH * algorithm + STATS_ALG_IDX_FILTER_NB])
