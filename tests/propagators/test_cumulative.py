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
from collections.abc import Sequence

import pytest

from nucs.constants import PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.problems.problem import Problem
from nucs.propagators.cumulative_propagator import (
    compute_domains_cumulative,
    is_vacuous_cumulative,
    is_vacuous_cumulative_var,
)
from nucs.propagators.propagators import ALG_CUMULATIVE, ALG_CUMULATIVE_VAR
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from tests.propagators.propagator_test import PropagatorTest


class TestCumulative(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # capacity 2, two unit-height tasks with slack: no compulsory part, no pruning
            ([(0, 10), (0, 10)], [2, 2, 1, 1, 2], PROP_CONSISTENCY, [[0, 10], [0, 10]]),
            # a fixed task occupies [2, 5) at height 1 on a capacity-1 resource: the second task is pushed past it
            ([(2, 2), (1, 10)], [3, 2, 1, 1, 1], PROP_CONSISTENCY, [[2, 2], [5, 10]]),
            # a fixed task of height 2 fills [0, 4) of a capacity of 3, so a task of height 2 cannot overlap it: it
            # starts at 4
            ([(0, 0), (0, 10)], [4, 2, 2, 2, 3], PROP_CONSISTENCY, [[0, 0], [4, 10]]),
            # overload: two fixed unit tasks both run during [1, 3) on a capacity-1 resource
            ([(0, 0), (1, 1)], [3, 3, 1, 1, 1], PROP_INCONSISTENCY, None),
            # overload with heights: two fixed height-2 tasks overlap on a capacity-3 resource (2 + 2 > 3)
            ([(0, 0), (0, 0)], [2, 2, 2, 2, 3], PROP_INCONSISTENCY, None),
            # a single task whose demand exceeds the capacity can never run
            ([(0, 5)], [2, 3, 2], PROP_INCONSISTENCY, None),
            # all starts fixed and the profile fits: entailed
            ([(0, 0), (3, 3)], [3, 3, 1, 1, 1], PROP_ENTAILMENT, [[0, 0], [3, 3]]),
            # two height-1 tasks may overlap under capacity 2: fixed and consistent, entailed
            ([(0, 0), (0, 0)], [2, 2, 1, 1, 2], PROP_ENTAILMENT, [[0, 0], [0, 0]]),
            # one call fixes task 2 at 6 and task 3 at 5, where they overlap: not entailed, and the next call fails
            ([(2, 3), (2, 2), (4, 6), (2, 5)], [2, 1, 2, 2, 3, 1, 3, 1, 3], PROP_INCONSISTENCY, None),
            # energetic reasoning: no task has a compulsory part, but over [3, 6) the short task uses 1 of the 3 units,
            # so the long task starts at 4, not 3 (timetabling alone prunes nothing)
            ([(3, 8), (3, 4)], [3, 1, 1, 1, 1], PROP_CONSISTENCY, [[4, 8], [3, 4]]),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(
            compute_domains_cumulative, domains, parameters, consistency_result, expected_domains
        )

    def test_soundness_against_brute_force(self) -> None:
        # four tasks with a narrow start: a call often fixes the last ones, and must not say that they fit
        rng = random.Random(20260622)
        for _ in range(3000):
            n = rng.randint(2, 4)
            durations = [rng.randint(0, 3) for _ in range(n)]
            heights = [rng.randint(0, 3) for _ in range(n)]
            capacity = rng.randint(1, 4)
            bounds = [(lo, lo + rng.randint(0, 3)) for lo in rng.choices(range(5), k=n)]
            parameters = [*durations, *heights, capacity]

            def is_solution(starts: tuple[int, ...], n: int = n, parameters: list[int] = parameters) -> bool:
                return fits(starts, parameters[:n], parameters[n : 2 * n], parameters[2 * n])

            self.assert_sound_against_brute_force(compute_domains_cumulative, bounds, parameters, is_solution)

    @pytest.mark.parametrize(
        "n,parameters",
        [
            (3, [2, 2, 2, 1, 1, 1, 5]),  # demands sum to 3, capacity 5: never exceeded
            (3, [1, 2, 3, 2, 2, 2, 6]),  # demands sum exactly to the capacity
            (3, [0, 0, 0, 9, 9, 9, 0]),  # no task ever occupies an instant, and the capacity is non-negative
        ],
    )
    def test_a_vacuous_cumulative_is_not_posted(self, n: int, parameters: list[int]) -> None:
        """
        A capacity that covers the sum of all the demands cannot be exceeded, so the constraint is not posted.
        """
        assert is_vacuous_cumulative(n, parameters, [(0, 4)] * n)
        problem = Problem([(0, 4)] * n)
        problem.add_propagator(ALG_CUMULATIVE, range(n), parameters)
        assert problem.propagator_nb == 0

    @pytest.mark.parametrize(
        "n,parameters",
        [
            (3, [2, 2, 2, 3, 3, 3, 5]),  # demands sum to 9 above a capacity of 5: the constraint binds
            (3, [0, 0, 0, 9, 9, 9, -1]),  # zero durations, but a negative capacity is violated by a usage of 0
        ],
    )
    def test_a_binding_cumulative_is_posted(self, n: int, parameters: list[int]) -> None:
        assert not is_vacuous_cumulative(n, parameters, [(0, 4)] * n)
        problem = Problem([(0, 4)] * n)
        problem.add_propagator(ALG_CUMULATIVE, range(n), parameters)
        assert problem.propagator_nb == 1

    def test_a_vacuous_cumulative_var_is_not_posted(self) -> None:
        parameters = [1, 1, 5]  # demands sum to 2, capacity 5
        assert is_vacuous_cumulative_var(4, parameters, [(0, 3), (0, 3), (0, 2), (0, 2)])
        problem = Problem([(0, 3), (0, 3), (0, 2), (0, 2)])
        problem.add_propagator(ALG_CUMULATIVE_VAR, range(4), parameters)
        assert problem.propagator_nb == 0

    def test_a_binding_cumulative_var_is_posted(self) -> None:
        parameters = [3, 3, 5]  # demands sum to 6 above a capacity of 5
        assert not is_vacuous_cumulative_var(4, parameters, [(0, 3), (0, 3), (0, 2), (0, 2)])
        problem = Problem([(0, 3), (0, 3), (0, 2), (0, 2)])
        problem.add_propagator(ALG_CUMULATIVE_VAR, range(4), parameters)
        assert problem.propagator_nb == 1

    @pytest.mark.parametrize(
        "alg,n,parameters,domains",
        [
            (ALG_CUMULATIVE, 3, [2, 2, 2, 1, 1, 1, 5], [(0, 4)] * 3),
            (ALG_CUMULATIVE, 3, [0, 0, 0, 9, 9, 9, 0], [(0, 3)] * 3),
            (ALG_CUMULATIVE_VAR, 4, [1, 1, 5], [(0, 3), (0, 3), (0, 2), (0, 2)]),
        ],
    )
    def test_dropping_a_vacuous_propagator_preserves_the_solutions(
        self, alg: int, n: int, parameters: list[int], domains: list[tuple[int, int]]
    ) -> None:
        """
        A vacuous propagator that is not posted leaves the same solutions as one that runs.

        This ruled out a guard for disjunctive: it is strict, and a zero-duration task cannot fall inside another.
        """
        dropped = Problem(list(domains))
        dropped.add_propagator(alg, range(n), parameters)
        assert dropped.propagator_nb == 0
        posted = Problem(list(domains))  # bypass the check so the propagator really runs
        posted.propagators.append((list(range(n)), alg, list(parameters)))
        posted.propagator_nb += 1
        assert sorted(tuple(s) for s in BacktrackSolver(dropped, log_level="ERROR").find_all()) == sorted(
            tuple(s) for s in BacktrackSolver(posted, log_level="ERROR").find_all()
        )


def fits(starts: Sequence[int], durations: Sequence[int], heights: Sequence[int], capacity: int) -> bool:
    """
    Tells whether the tasks never use more than the capacity. The use is the largest at the start of a task.
    """
    tasks = list(zip(starts, durations, heights, strict=True))
    return all(sum(h for s, d, h in tasks if s <= t < s + d) <= capacity for t in starts)
