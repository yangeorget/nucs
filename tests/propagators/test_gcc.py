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

import numpy as np
import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT
from nucs.problems.problem import Problem
from nucs.propagators.alldifferent_propagator import SORT_MAX_N
from nucs.propagators.gcc_propagator import compute_domains_gcc, get_state_gcc, is_vacuous_gcc
from nucs.propagators.propagators import ALG_GCC
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from tests.propagators.propagator_test import PropagatorTest, random_bounds


class TestGCC(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # every variable fixed and every count within its capacities: entailed
            ([0], [0, 1, 1], PROP_ENTAILMENT, [[0, 0]]),
            ([0, 1], [0, 1, 1, 1, 1], PROP_ENTAILMENT, [[0, 0], [1, 1]]),
            # undecided but entailed: no value can be taken more than its capacity, and no lower capacity
            ([(0, 1), (1, 2)], [0, 0, 0, 0, 1, 2, 1], PROP_ENTAILMENT, [[0, 1], [1, 2]]),
            # not entailed: the upper capacities hold whatever happens, but value 0 still needs a variable
            ([(0, 1), (1, 2)], [0, 1, 0, 0, 1, 2, 1], PROP_CONSISTENCY, [[0, 0], [1, 2]]),
            ([0, (0, 1)], [0, 1, 1, 1, 1], PROP_CONSISTENCY, [[0, 0], [1, 1]]),
            ([0, 2, (1, 2)], [0] + [1] * 6, PROP_CONSISTENCY, [[0, 0], [2, 2], [1, 1]]),
            (
                [0, (0, 4), (0, 4), (0, 4), (0, 4)],
                [0] + [1] * 10,
                PROP_CONSISTENCY,
                [[0, 0], [1, 4], [1, 4], [1, 4], [1, 4]],
            ),
            (
                [(3, 6), (3, 4), (2, 5), (2, 4), (3, 4), (1, 6)],
                [1] + [1] * 12,
                PROP_CONSISTENCY,
                [[6, 6], [3, 4], [5, 5], [2, 2], [3, 4], [1, 1]],
            ),
            (
                [(3, 4), (2, 4), (3, 4), (2, 5), (3, 6), (1, 6)],
                [1] + [0] * 6 + [1] * 6,
                PROP_CONSISTENCY,
                [[3, 4], [2, 2], [3, 4], [5, 5], [6, 6], [1, 1]],
            ),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_gcc, domains, parameters, consistency_result, expected_domains)

    @pytest.mark.parametrize(
        "n,parameters",
        [
            # every value may be taken by all 3 variables and none is required: nothing to enforce
            (3, [0, 0, 0, 0, 3, 3, 3]),
            # upper capacities beyond the number of variables are just as free
            (2, [0, 0, 0, 7, 7]),
        ],
    )
    def test_a_vacuous_gcc_is_not_posted(self, n: int, parameters: list[int]) -> None:
        """
        A gcc that no assignment can violate is not posted.

        MiniZinc emits many: global_cardinality_low_up leaves the values outside its cover free.
        """
        assert is_vacuous_gcc(n, parameters, [(0, n - 1)] * n)
        problem = Problem([(0, n - 1)] * n)
        problem.add_propagator(ALG_GCC, range(n), parameters)
        assert problem.propagator_nb == 0

    @pytest.mark.parametrize(
        "n,parameters",
        [
            (3, [0, 0, 0, 0, 2, 2, 2]),  # an upper capacity below the number of variables still binds
            (3, [0, 1, 0, 0, 3, 3, 3]),  # a value required at least once still binds
        ],
    )
    def test_a_binding_gcc_is_posted(self, n: int, parameters: list[int]) -> None:
        assert not is_vacuous_gcc(n, parameters, [(0, n - 1)] * n)
        problem = Problem([(0, n - 1)] * n)
        problem.add_propagator(ALG_GCC, range(n), parameters)
        assert problem.propagator_nb == 1

    @pytest.mark.parametrize(
        "domains,parameters",
        [
            ([(-1, 1), (-1, 0), (0, 1)], [0, 0, 0]),  # stopped the process with a segmentation fault
            ([(0, 1), (-1, 1)], [0, 0, 0, 1, 1]),  # below the first value
            ([(0, 2), (0, 1)], [0, 0, 0, 1, 1]),  # above the last value
        ],
    )
    def test_a_domain_outside_the_values_is_an_error(
        self, domains: list[tuple[int, int]], parameters: list[int]
    ) -> None:
        """
        The propagator has no cells for a value outside its parameters: it would read and write outside its state block.
        """
        problem = Problem(domains)
        with pytest.raises(ValueError, match="inside its values"):
            problem.add_propagator(ALG_GCC, range(len(domains)), parameters)

    def test_a_vacuous_gcc_accepts_a_domain_outside_the_values(self) -> None:
        problem = Problem([(-1, 3)] * 2)
        problem.add_propagator(ALG_GCC, range(2), [0, 0, 0, 2, 2])
        assert problem.propagator_nb == 0

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    @pytest.mark.parametrize("parameters,solution_nb", [([0, 0, 0, 1, 1], 2), ([0, 1, 0, 1, 1], 0)])
    def test_no_variable(
        self, solver_class: type[BacktrackSolver | LcgSolver], parameters: list[int], solution_nb: int
    ) -> None:
        # with no variable, a value that must be taken is a contradiction, and the other capacities always hold
        problem = Problem([(0, 1)])
        problem.add_propagator(ALG_GCC, [], parameters)
        assert sum(1 for _ in solver_class(problem).solve()) == solution_nb

    def test_a_binding_capacity_is_not_treated_as_vacuous(self) -> None:
        """
        An upper capacity below the number of variables binds: the constraint is posted and filters.
        """
        self.assert_compute_domains(
            compute_domains_gcc,
            [(0, 1), (0, 1), 0],  # at most 2 of the 3 variables per value, one already fixed to 0
            [0, 0, 0, 2, 2],
            PROP_CONSISTENCY,
            [[0, 1], [0, 1], [0, 0]],
        )

    # the block persists, so a reused block must filter as a new one: the partial sums are built on the cold call only,
    # and the permutations start from the previous call. assert_compute_domains always starts cold.
    @pytest.mark.parametrize("n,m", [(3, 3), (8, 6), (SORT_MAX_N, 12), (SORT_MAX_N + 1, 12)])
    def test_a_reused_state_block_filters_as_a_fresh_one(self, n: int, m: int) -> None:
        rng = np.random.default_rng(n * 100 + m)
        parameters = np.array([0] + [0] * m + [n] * m, dtype=np.int32)
        trailed_nb, hint_nb = get_state_gcc(n, parameters.tolist())
        reused = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
        for _ in range(8):  # the first call warms the block, the rest run against a stale one
            mins = rng.integers(0, m, size=n, dtype=np.int32)
            maxs = np.minimum(mins + rng.integers(0, m, size=n, dtype=np.int32), m - 1)
            domains = np.ascontiguousarray(np.stack([mins, maxs], axis=1), dtype=np.int32)
            fresh_domains = domains.copy()
            fresh_status = compute_domains_gcc(
                fresh_domains, parameters, np.zeros(trailed_nb + hint_nb, dtype=np.int32)
            )
            reused_status = compute_domains_gcc(domains, parameters, reused)
            assert reused_status == fresh_status
            assert np.array_equal(domains, fresh_domains)

    def test_soundness_against_brute_force(self) -> None:
        # capacities of 0 included: they used to hang the Hall-interval pointers, and to leave a bound the next call
        # would move
        rng = random.Random(20260918)
        for _ in range(1000):
            n = rng.randint(1, 4)
            m = rng.randint(1, 3)
            first_value = rng.randint(0, 1)
            lows = [rng.randint(0, 2) for _ in range(m)]
            ups = [low + rng.randint(0, 2) for low in lows]

            def is_solution(
                p: tuple[int, ...],
                m: int = m,
                first_value: int = first_value,
                lows: list[int] = lows,
                ups: list[int] = ups,
            ) -> bool:
                return all(lows[j] <= p.count(first_value + j) <= ups[j] for j in range(m))

            self.assert_sound_against_brute_force(
                compute_domains_gcc,
                random_bounds(rng, n, first_value, first_value + m - 1),
                [first_value] + lows + ups,
                is_solution,
            )

    @pytest.mark.parametrize(
        "root,parameters",
        [
            # an alldifferent: the upper capacities alone
            ([(0, 2), (0, 2), (0, 2)], [0, 0, 0, 0, 1, 1, 1]),
            # lower capacities that force the values 0 and 2
            ([(0, 2), (0, 2), (0, 2)], [0, 1, 0, 1, 1, 2, 1]),
            # a capacity of 0
            ([(0, 2), (0, 2), (0, 2)], [0, 0, 1, 0, 2, 1, 0]),
            # two values for four variables
            ([(1, 2), (1, 2), (1, 2), (1, 2)], [1, 1, 2, 2, 2]),
        ],
    )
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]], parameters: list[int]) -> None:
        m = (len(parameters) - 1) >> 1
        first_value = parameters[0]

        def is_solution(point: tuple[int, ...]) -> bool:
            return all(parameters[1 + j] <= point.count(first_value + j) <= parameters[1 + m + j] for j in range(m))

        self.assert_explanations_against_brute_force(compute_domains_gcc, root, parameters, is_solution)

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # the upper capacities: x0 and x1 fill the values 0 and 1, so x2 >= 2
            (
                [(0, 1), (0, 1), (0, 3)],
                [0, 0, 0, 0, 0, 1, 1, 1, 1],
                (2, DOMAIN_MIN, 2),
                [(2, DOMAIN_MIN, 0), (0, DOMAIN_MIN, 0), (0, DOMAIN_MAX, 1), (1, DOMAIN_MIN, 0), (1, DOMAIN_MAX, 1)],
            ),
            # the mirror: x0 and x1 fill the values 2 and 3, so x2 <= 1
            (
                [(2, 3), (2, 3), (0, 3)],
                [0, 0, 0, 0, 0, 1, 1, 1, 1],
                (2, DOMAIN_MAX, 1),
                [(2, DOMAIN_MAX, 3), (0, DOMAIN_MIN, 2), (0, DOMAIN_MAX, 3), (1, DOMAIN_MIN, 2), (1, DOMAIN_MAX, 3)],
            ),
            # the mirror: the value 0 needs 2 variables, and x2 cannot take it, so x0 <= 0
            ([(0, 3), (0, 1), (2, 3)], [0, 2, 0, 0, 0, 3, 3, 3, 3], (0, DOMAIN_MAX, 0), [(2, DOMAIN_MIN, 1)]),
            # a capacity of 0: x0 >= 1 needs only the bound of x0
            ([(0, 3), (1, 3), (1, 3)], [0, 0, 0, 0, 0, 0, 1, 1, 1], (0, DOMAIN_MIN, 1), [(0, DOMAIN_MIN, 0)]),
            # the lower capacities: the value 3 needs 2 variables, and x2 cannot take it, so x0 >= 3
            ([(0, 3), (2, 3), (0, 1)], [0, 0, 0, 0, 2, 3, 3, 3, 3], (0, DOMAIN_MIN, 3), [(2, DOMAIN_MAX, 2)]),
            # a failure: the naive explanation, all the bounds
            (
                [(0, 1), (0, 1), (0, 1)],
                [0, 0, 0, 1, 1],
                (-1, DOMAIN_MIN, 0),
                [
                    (0, DOMAIN_MIN, 0),
                    (0, DOMAIN_MAX, 1),
                    (1, DOMAIN_MIN, 0),
                    (1, DOMAIN_MAX, 1),
                    (2, DOMAIN_MIN, 0),
                    (2, DOMAIN_MAX, 1),
                ],
            ),
        ],
    )
    def test_explain(
        self,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        self.assert_explain(compute_domains_gcc, domains, parameters, literal, expected_rows)
