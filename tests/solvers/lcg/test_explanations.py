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
import random
from collections.abc import Callable

import numpy as np
import pytest
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.examples.magic_sequence.magic_sequence_problem import MagicSequenceProblem
from nucs.heuristics.heuristics import DOM_HEURISTIC_MAX_VALUE
from nucs.numba_helper import addresses_from_functions
from nucs.problems.problem import Problem
from nucs.propagators.explanations import EXPLAIN_SIDE, EXPLAIN_VALUE, EXPLAIN_VAR_IDX, explain_naive
from nucs.propagators.leq_c_propagator import compute_domains_leq_c, get_triggers_leq_c
from nucs.propagators.neq_propagator import compute_domains_neq
from nucs.propagators.propagators import (
    ALG_COUNT_EQ,
    ALG_DUMMY,
    ALG_MUL_EQ,
    ALG_NEQ,
    COMPUTE_DOMAINS_FCTS,
    EXPLAIN_FCTS,
    SIGN_COMPUTE_DOMAINS,
    get_complexity_constant,
    get_state_sz,
    get_triggers_min_max,
    register_propagator,
)
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.explanations import (
    EXPLANATION_CONFIRMED,
    EXPLANATION_ENUMERATED,
    EXPLANATION_NO_PROPAGATOR,
    EXPLANATION_NOT_TRUE,
    EXPLANATION_OTHER_VARIABLE,
    EXPLANATION_SUSPICIOUS,
    EXPLANATION_WRONG,
    EXPLANATIONS_VALID,
    bound_at,
    check_explanation,
    check_explanations,
    explanation_literals,
    first_copies,
)
from nucs.solvers.lcg.implication_trail import (
    ITRAIL_NODE,
    ITRAIL_PREV,
    ITRAIL_REASON_DATA,
    ITRAIL_REASON_VAR_IDX,
    ITRAIL_VALUE,
    ITRAIL_VAR_SIDE,
    ITRAIL_WIDTH,
    REASON_PROPAGATOR,
    itrail_push,
)
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.searches import Search
from nucs.solvers.solver import OPTIM_PRUNE
from nucs.solvers.tree_search_solver import SOLVER_SOLUTION
from nucs.statistics import STATS_IDX_SOLUTION_NB, STATS_LCG_MAX
from tests.solvers.lcg.test_implication_trail import random_trails


@njit(cache=True)
def explain_nothing(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    # wrong for each literal that the propagator sets: the root box does not force it
    return 0


@njit(cache=True)
def explain_failures_with_nothing(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    # right for each literal, wrong for each failure
    if var_idx < 0:
        return 0
    return explain_naive(domains, parameters, var_idx, side, value, out)


@njit(cache=True)
def explain_with_a_later_literal(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    # [x >= min + 1] on the first variable: sufficient with the rest of the box, but not true when the call read it
    row_nb = explain_naive(domains, parameters, var_idx, side, value, out)
    out[0, EXPLAIN_VALUE] = domains[0, DOMAIN_MIN] + 1
    return row_nb


def neq_triangle(explain_fct: Callable) -> Problem:
    # three variables in [0, 1], all different: no solution, and each decision makes the neq propagators set literals
    alg = register_propagator(
        get_triggers_min_max, get_complexity_constant, compute_domains_neq, explain_fct=explain_fct, guarded=True
    )
    problem = Problem([(0, 1)] * 3)
    for x, y in [(0, 1), (0, 2), (1, 2)]:
        problem.add_propagator(alg, [x, y])
    return problem


def count_with_its_count_in_the_list() -> Problem:
    # x1 is the number of 1 in [x0, x1, x2]: count_eq has x1 twice, in the list and as the count. With x0 = 1, the root
    # sets [x1 >= 1] on the count only; the only solution is (1, 2, 1).
    problem = Problem([(1, 1), (0, 3), (0, 3)])
    problem.add_propagator(ALG_COUNT_EQ, [0, 1, 2, 1], [1])
    return problem


class TestExplanations:
    @pytest.mark.parametrize(
        "var_side,pos,expected",
        [
            (0, 0, 0),  # no row below pos: the root value
            (0, 1, 2),
            (0, 3, 4),  # row 3 is not below pos 3
            (0, 4, 5),  # the last row of the chain
            (3, 1, 9),  # x1 MAX changes at row 1, which is not below pos 1
            (3, 2, 7),
            (1, 4, 9),  # a bound with no row
        ],
    )
    def test_bound_at(self, var_side: int, pos: int, expected: int) -> None:
        initial_domains = np.array([[0, 9], [0, 9]], dtype=np.int32)
        itrail = np.zeros((4, ITRAIL_WIDTH), dtype=np.int32)
        itrail_last = np.full(4, -1, dtype=np.int32)
        itrail_sz = 0
        for row_var_side, value in [(0, 2), (3, 7), (0, 4), (0, 5)]:
            itrail_sz = itrail_push(itrail, itrail_last, itrail_sz, row_var_side, value, 0, REASON_PROPAGATOR, 0, 0, 0)
        assert bound_at(itrail, itrail_last, initial_domains, var_side, pos) == expected

    @pytest.mark.parametrize("seed", range(3))
    def test_bound_at_against_the_linear_walk(self, seed: int) -> None:
        # the search jumps over the rows at or above pos: it must give the value of the walk down the chain
        rng = random.Random(20261211 + seed)
        for itrail, itrail_top, itrail_last, initial_domains in random_trails(rng):
            for var_side in range(4):
                for pos in rng.sample(range(int(itrail_top[0]) + 1), min(60, int(itrail_top[0]) + 1)):
                    row = itrail_last[var_side]
                    while row >= pos:
                        row = itrail[row, ITRAIL_PREV]
                    expected = itrail[row, ITRAIL_VALUE] if row >= 0 else initial_domains[var_side >> 1, var_side & 1]
                    assert bound_at(itrail, itrail_last, initial_domains, var_side, pos) == expected, (
                        f"{var_side} {pos}"
                    )

    def test_explanation_literals_maps_the_variables_and_drops_the_root_literals(self) -> None:
        initial_domains = np.array([[0, 9]] * 6, dtype=np.int32)
        propagator_variables = np.array([7, 5, 2], dtype=np.int32)  # the propagator starts at index 1
        explanation = np.array(
            [
                [0, DOMAIN_MIN, 0],  # [x5 >= 0] is true at the root
                [0, DOMAIN_MAX, 3],
                [1, DOMAIN_MIN, 1],
                [1, DOMAIN_MAX, 9],  # [x2 <= 9] is true at the root
            ],
            dtype=np.int32,
        )
        literals = np.zeros((4, 2), dtype=np.int32)
        lit_nb = explanation_literals(explanation, 4, propagator_variables, 1, initial_domains, literals)
        assert literals[:lit_nb].tolist() == [[(5 << 1) | DOMAIN_MAX, 3], [2 << 1, 1]]

    @pytest.mark.parametrize(
        "algorithm,parameters,variables,box,var_idx,side,value,expected",
        [
            # the propagation fails
            (ALG_NEQ, [], [0, 1], [(1, 1), (1, 1)], -1, 0, 0, EXPLANATION_CONFIRMED),
            # the propagation sets the literal
            (ALG_NEQ, [], [0, 1], [(1, 1), (1, 2)], 1, DOMAIN_MIN, 2, EXPLANATION_CONFIRMED),
            # x * y = 1 with x, y in [-3, 0] forces x = y = -1, but the propagation leaves the box as it is
            (ALG_MUL_EQ, [], [0, 1, 2], [(-3, 0), (-3, 0), (1, 1)], 0, DOMAIN_MAX, -1, EXPLANATION_ENUMERATED),
            # x = 0, y = 1 satisfies x != y and not [x >= 1]
            (ALG_NEQ, [], [0, 1], [(0, 2), (0, 2)], 0, DOMAIN_MIN, 1, EXPLANATION_WRONG),
            # x = 0, y = 1 satisfies x != y: the box has a solution
            (ALG_NEQ, [], [0, 1], [(0, 2), (0, 2)], -1, 0, 0, EXPLANATION_WRONG),
            # x != x has no solution, but only the tuples with two equal copies show it: (0, 1) is not a tuple
            (ALG_NEQ, [], [0, 0], [(0, 2), (0, 2)], -1, 0, 0, EXPLANATION_ENUMERATED),
            # x1 is the number of 1 in [x0, x1]: the propagation sets [x1 >= 1] on the count, the second copy, and the
            # engine writes it on both copies
            (ALG_COUNT_EQ, [1], [0, 1, 1], [(1, 1), (0, 3), (0, 3)], 1, DOMAIN_MIN, 1, EXPLANATION_CONFIRMED),
            # the same literal on a box of a million tuples
            (ALG_NEQ, [], [0, 1], [(0, 999), (0, 999)], 0, DOMAIN_MIN, 1, EXPLANATION_SUSPICIOUS),
            # 60,000 x 40,000 tuples: an int32 count wraps to a negative number, and nothing is enumerated
            (ALG_NEQ, [], [0, 1], [(0, 59_999), (0, 39_999)], 0, DOMAIN_MIN, 1, EXPLANATION_SUSPICIOUS),
        ],
    )
    def test_check_explanation(
        self,
        algorithm: int,
        parameters: list[int],
        variables: list[int],
        box: list[tuple[int, int]],
        var_idx: int,
        side: int,
        value: int,
        expected: int,
    ) -> None:
        compute_domains_addrs = addresses_from_functions(
            COMPUTE_DOMAINS_FCTS, SIGN_COMPUTE_DOMAINS, np.array([algorithm]), ALG_DUMMY
        )
        verdict = check_explanation(
            compute_domains_addrs,
            algorithm,
            np.array(parameters, dtype=np.int32),
            sum(get_state_sz(algorithm, len(variables), parameters)),
            first_copies(np.array(variables, dtype=np.int32)),
            np.array(box, dtype=np.int32),
            var_idx,
            side,
            value,
        )
        assert verdict == expected

    def test_explain_naive_is_the_default_explanation(self) -> None:
        assert EXPLAIN_FCTS[ALG_NEQ] is explain_naive
        out = np.zeros((4, 3), dtype=np.int32)
        domains = np.array([[1, 3], [2, 2]], dtype=np.int32)
        assert explain_naive(domains, np.zeros(0, dtype=np.int32), 0, DOMAIN_MIN, 2, out) == 4
        assert out[:, [EXPLAIN_VAR_IDX, EXPLAIN_SIDE, EXPLAIN_VALUE]].tolist() == [
            [0, DOMAIN_MIN, 1],
            [0, DOMAIN_MAX, 3],
            [1, DOMAIN_MIN, 2],
            [1, DOMAIN_MAX, 2],
        ]

    def test_debug_mode_accepts_a_correct_explain_function(self) -> None:
        # the control of the three tests below: the same problem, with the naive explanation given explicitly
        assert list(LcgSolver(neq_triangle(explain_naive), debug=True).solve()) == []

    @pytest.mark.parametrize(
        "explain_fct,message",
        [
            (explain_nothing, rf"The explanation of row \d+ of \d+ has the verdict {EXPLANATION_WRONG} "),
            (
                explain_failures_with_nothing,
                rf"The explanation of the failure of propagator \d+ has the verdict {EXPLANATION_WRONG} ",
            ),
            (
                explain_with_a_later_literal,
                rf"The explanation of row \d+ of \d+ has the verdict {EXPLANATION_NOT_TRUE} ",
            ),
        ],
    )
    def test_debug_mode_finds_a_wrong_explanation(self, explain_fct: Callable, message: str) -> None:
        with pytest.raises(AssertionError, match=message):
            list(LcgSolver(neq_triangle(explain_fct), debug=True).solve())

    def test_a_wrong_explanation_of_the_objective_keeps_the_optimum(self) -> None:
        # Minimize x2 with x0 <= x2, the largest values first: the solutions are x2 = 3, 2, 1 and 0. The conflict of a
        # solution is [x2 >= best]. Its explanation is wrong, so without the debug mode the nogood of the decisions
        # x0 and x1 replaces it, and the search goes back to level 1 only. There, x0 still gives [x2 >= best]: the bound
        # of the objective fails after the backjump. This is the only way to that conflict: a correct explanation goes
        # below the level that makes [x2 >= best] true.
        alg = register_propagator(
            get_triggers_leq_c,
            get_complexity_constant,
            compute_domains_leq_c,
            explain_fct=explain_with_a_later_literal,
        )
        problem = Problem([(0, 3), (0, 1), (0, 3)])
        problem.add_propagator(alg, [0, 2], [0])
        solver = LcgSolver(problem, searches=[Search(dom_heuristic=DOM_HEURISTIC_MAX_VALUE)])
        solution = solver.find_best(2, DOMAIN_MIN, mode=OPTIM_PRUNE)  # OPTIM_RESET goes back to the root
        assert solution is not None and solution[2] == 0
        assert solver.statistics[STATS_IDX_SOLUTION_NB] == 4  # no solution comes after a better one
        # two explanations for each of x2 = 3, 2 and 1: for the solution, then for the bound that fails at level 1
        assert solver.lcg_statistics[STATS_LCG_MAX:].sum() == 6

    def test_a_row_records_the_copy_that_the_call_narrowed(self) -> None:
        solver = LcgSolver(count_with_its_count_in_the_list(), debug=True)
        assert solver._run_search_loop() == SOLVER_SOLUTION
        assert solver.domains[:, DOMAIN_MIN].tolist() == [1, 2, 1]
        # the columns of the reason: the node of the clause propagation is not part of it
        rows = solver.itrail[: solver.itrail_top[0], :ITRAIL_NODE].tolist()
        # [x1 >= 1] at the root, by the propagator 0, in a call that starts at row 0, through the copy at index 3
        assert [(1 << 1) | DOMAIN_MIN, 1, -1, 0, REASON_PROPAGATOR, 0, 0, 3] in rows

    @pytest.mark.parametrize(
        "column,value,expected",
        [
            (ITRAIL_REASON_VAR_IDX, 3, (EXPLANATIONS_VALID, EXPLANATION_CONFIRMED)),  # the copy that the call narrowed
            (ITRAIL_REASON_VAR_IDX, 0, (0, EXPLANATION_OTHER_VARIABLE)),  # x0, not x1
            (ITRAIL_REASON_VAR_IDX, 4, (0, EXPLANATION_OTHER_VARIABLE)),  # past the 4 variables of the propagator
            (ITRAIL_REASON_DATA, 1, (0, EXPLANATION_NO_PROPAGATOR)),  # the problem has one propagator
            (ITRAIL_REASON_DATA, -1, (0, EXPLANATION_NO_PROPAGATOR)),
        ],
    )
    def test_debug_mode_checks_the_reason_of_a_row(self, column: int, value: int, expected: tuple[int, int]) -> None:
        solver = LcgSolver(count_with_its_count_in_the_list(), debug=True)
        solver._run_search_loop()
        # the rows from row 0 up: the first one, [x1 >= 1], gets the value under test
        assert solver.itrail[0, ITRAIL_VAR_SIDE] == (1 << 1) | DOMAIN_MIN
        solver.itrail[0, column] = value
        assert (
            check_explanations(
                solver.compute_domains_addrs,
                solver.explain_addrs,
                solver.problem.propagator_infos,
                solver.problem.offsets,
                solver.problem.propagator_variables,
                solver.problem.propagator_parameters,
                solver.problem.initial_domains,
                solver.itrail,
                solver.itrail_top,
                solver.itrail_last,
                0,
                -1,
                -1,
                solver.domain_buffer,
                solver.explanation,
                solver.explanation_lits,
            )
            == expected
        )

    def test_find_all_checks_the_explanations_of_the_tier_b_propagators(self) -> None:
        # count_eq keeps a live set from 16 variables: the debug mode calls it on each explanation box with a new zero
        # state block
        problem = MagicSequenceProblem(16)
        solutions = [solution.tolist() for solution in LcgSolver(problem, debug=True).solve()]
        assert solutions == [solution.tolist() for solution in BacktrackSolver(problem).solve()]
        assert len(solutions) == 1
