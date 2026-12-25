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
# Copyright 2024-2026 - Yan Georget
###############################################################################
from collections.abc import Callable, Sequence

import pytest
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    EVENT_MASK_MIN_MAX,
    LIVE_SET_MIN_ARITY,
    PROP_CONSISTENCY,
    PROP_FLAG_GUARDED,
    PROP_FLAG_REPORTS_CHANGES,
    STATE_REPORT,
)
from nucs.problems.problem import OFFSETS_STATE, Problem
from nucs.propagators.propagators import (
    ALG_COUNT_EQ_C,
    ALGORITHM_FLAGS,
    get_algorithm_nb,
    get_state_sz,
    register_propagator,
)
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver


class TestRegisterPropagator:
    def test_a_propagator_registered_after_import_can_be_solved_with(self) -> None:
        """
        A custom propagator gets an algorithm id past the end of each array built at import.

        np.append returned a new array of idempotence flags, so a module that imported the old one read past its end: an
        IndexError without the JIT, and with it, a random flag, and a wrong "idempotent" is unsound.
        """
        alg = register_propagator(get_triggers_leq, get_complexity_leq, compute_domains_leq)
        assert alg == get_algorithm_nb() - 1
        assert len(ALGORITHM_FLAGS) == get_algorithm_nb()  # the flags cover the new algorithm
        problem = Problem([(0, 2), (0, 2)])
        problem.add_propagator(alg, [0, 1])
        solver = BacktrackSolver(problem, log_level="ERROR")  # constructing it is what runs Problem.init
        assert len(problem.algorithm_flags) == get_algorithm_nb()  # the problem's copy covers it too
        solutions = [tuple(solution) for solution in solver.find_all()]
        assert sorted(solutions) == [(x, y) for x in range(3) for y in range(3) if x <= y]


class TestGuarded:
    @pytest.mark.parametrize(
        "reports_changes,get_state_fct,expected",
        [
            (False, None, (0, 6)),  # two cells for the guard of each of the 3 variables
            (True, None, (0, 7)),  # the report cell stays the first one
            (True, lambda n, parameters: (2, 1 + n), (2, 10)),  # the propagator does not count the cells of the guards
        ],
    )
    def test_the_guards_are_reserved_at_the_end(
        self,
        reports_changes: bool,
        get_state_fct: Callable[[int, Sequence[int]], tuple[int, int]] | None,
        expected: tuple[int, int],
    ) -> None:
        alg = register_propagator(
            get_triggers_leq,
            get_complexity_leq,
            compute_domains_leq,
            get_state_fct=get_state_fct,
            reports_changes=reports_changes,
            guarded=True,
        )
        assert ALGORITHM_FLAGS[alg] & PROP_FLAG_GUARDED
        assert get_state_sz(alg, 3, []) == expected

    def test_the_guards_do_not_replace_the_report_cell(self) -> None:
        alg = register_propagator(
            get_triggers_leq,
            get_complexity_leq,
            compute_domains_leq,
            get_state_fct=lambda n, parameters: (0, 0),
            reports_changes=True,
            guarded=True,
        )
        with pytest.raises(ValueError, match="must reserve one hint cell"):
            get_state_sz(alg, 3, [])


class TestPropagatorStateIsBacktracked:
    def test_optim_reset_clears_propagator_state(self) -> None:
        """
        A restart from the root sets each trailed state block back to its root value.

        OPTIM_RESET drops the undo trail, so choicepoint_init must clear the trailed prefixes; else a propagator reads a
        block of another node: knapsack returned 40 instead of 54. The test checks the block, so it covers each stateful
        propagator.
        """
        alg = register_propagator(
            get_triggers_count_calls,
            get_complexity_count_calls,
            compute_domains_count_calls,
            get_state_fct=get_state_count_calls,
        )
        problem = Problem([(0, 2), (0, 2)])
        problem.add_propagator(alg, [0, 1])
        solver = BacktrackSolver(problem, log_level="ERROR")
        assert problem.state_trailed_width == 1
        block = problem.offsets[0, OFFSETS_STATE]
        assert solver.state[block] == 0  # allocated cold
        assert len(list(solver.find_all())) == 6
        assert solver.state[block] > 0  # the search left the block written, and the undo trail is not unwound
        solver._reset_to_root()  # what OPTIM_RESET and a restart do before they search from the root again
        assert solver.state[block] == 0


class TestReportsChanges:
    def test_the_engine_honours_a_reported_no_change(self) -> None:
        """
        A propagator that reports its changes solves as the same propagator that does not.

        The skipped update_domains is both the write-back and the scheduling. The solutions check the first; the
        statistics check the second, because a wrongly skipped scheduling changes the call and choice counts.
        """
        reporting = register_propagator(
            get_triggers_leq_reporting,
            get_complexity_leq_reporting,
            compute_domains_leq_reporting,
            reports_changes=True,
        )
        assert ALGORITHM_FLAGS[reporting] & PROP_FLAG_REPORTS_CHANGES
        silent = register_propagator(get_triggers_leq_reporting, get_complexity_leq_reporting, compute_domains_leq)
        assert not ALGORITHM_FLAGS[silent] & PROP_FLAG_REPORTS_CHANGES

        results = []
        for algorithm, name in ((silent, "LEQ"), (reporting, "LEQ_REPORTING")):
            problem = Problem([(0, 6), (0, 6), (0, 6)])
            problem.add_propagator(algorithm, [0, 1])
            problem.add_propagator(algorithm, [1, 2])
            solver = BacktrackSolver(problem, log_level="ERROR")
            solutions = sorted(tuple(solution) for solution in solver.find_all())
            # the counters are labelled by algorithm name, and the two algorithms differ: remove the suffix to compare
            # the numbers
            statistics = {
                key.removesuffix(f"_{name}"): value
                for key, value in solver.get_statistics_as_dictionary().items()
                if "TIME" not in key
            }
            results.append((solutions, statistics))
        assert results[0][0] == [(x, y, z) for x in range(7) for y in range(7) for z in range(7) if x <= y <= z]
        assert results[0][0] == results[1][0]
        # every counter, not just the solutions: the reported skip must cost no propagation either
        assert results[0][1] == results[1][1]

    def test_the_report_cell_is_reserved_by_default(self) -> None:
        # without its own cell, the report went into the first cell of the next block: the size of the live set of
        # count_eq_c, and the search lost a solution
        reporting = register_propagator(
            get_triggers_leq_reporting,
            get_complexity_leq_reporting,
            compute_domains_leq_reporting,
            reports_changes=True,
        )
        n = LIVE_SET_MIN_ARITY + 1
        problem = Problem([(0, 1)] * n)
        problem.add_propagator(reporting, [0, 1])
        problem.add_propagator(ALG_COUNT_EQ_C, range(n), [1, 2])
        solver = BacktrackSolver(problem, log_level="ERROR")
        assert problem.offsets[1, OFFSETS_STATE] - problem.offsets[0, OFFSETS_STATE] == 1
        # the pairs of variables equal to 1, but not the n - 2 pairs of x0 and an x_i after x1: x0 <= x1
        assert len(solver.find_all()) == n * (n - 1) // 2 - (n - 2)

    def test_a_state_with_no_cell_for_the_report_is_an_error(self) -> None:
        # get_state_count_calls reserves one trailed cell and no hint cell: the report would go into the next block
        reporting = register_propagator(
            get_triggers_leq_reporting,
            get_complexity_leq_reporting,
            compute_domains_leq_reporting,
            get_state_fct=get_state_count_calls,
            reports_changes=True,
        )
        problem = Problem([(0, 2), (0, 2)])
        problem.add_propagator(reporting, [0, 1])
        with pytest.raises(ValueError, match="LEQ_REPORTING reports its changes"):
            BacktrackSolver(problem, log_level="ERROR")


def get_complexity_leq(n: int, parameters: NDArray) -> int:
    return 1


@njit(cache=True)
def get_triggers_leq(n: int, variable: int, parameters: NDArray) -> int:
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def compute_domains_leq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """x <= y, as a propagator registered from outside the library."""
    domains[0][DOMAIN_MAX] = min(domains[0][DOMAIN_MAX], domains[1][DOMAIN_MAX])
    domains[1][DOMAIN_MIN] = max(domains[1][DOMAIN_MIN], domains[0][DOMAIN_MIN])
    return PROP_CONSISTENCY


def get_complexity_count_calls(n: int, parameters: NDArray) -> int:
    return 1


@njit(cache=True)
def get_triggers_count_calls(n: int, variable: int, parameters: NDArray) -> int:
    return EVENT_MASK_MIN_MAX


def get_state_count_calls(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    return 1, 0  # one trailed cell, no hint


@njit(cache=True)
def compute_domains_count_calls(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """x <= y, recording in its trailed state cell that it has been entered."""
    prop_state[0] += 1
    domains[0][DOMAIN_MAX] = min(domains[0][DOMAIN_MAX], domains[1][DOMAIN_MAX])
    domains[1][DOMAIN_MIN] = max(domains[1][DOMAIN_MIN], domains[0][DOMAIN_MIN])
    return PROP_CONSISTENCY


def get_complexity_leq_reporting(n: int, parameters: NDArray) -> int:
    return 1


@njit(cache=True)
def get_triggers_leq_reporting(n: int, variable: int, parameters: NDArray) -> int:
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def compute_domains_leq_reporting(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """x <= y, reporting to the engine whether it narrowed anything."""
    new_x_max = min(domains[0][DOMAIN_MAX], domains[1][DOMAIN_MAX])
    new_y_min = max(domains[1][DOMAIN_MIN], domains[0][DOMAIN_MIN])
    if new_x_max == domains[0][DOMAIN_MAX] and new_y_min == domains[1][DOMAIN_MIN]:
        prop_state[STATE_REPORT] = 0
        return PROP_CONSISTENCY
    domains[0][DOMAIN_MAX] = new_x_max
    domains[1][DOMAIN_MIN] = new_y_min
    return PROP_CONSISTENCY
