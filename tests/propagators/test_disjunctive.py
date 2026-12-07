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
import random

import numpy as np
import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.propagators.disjunctive_propagator import EXPLAIN_TASK_CAP, compute_domains_disjunctive, explain_disjunctive
from nucs.propagators.explanations import explain_naive
from tests.propagators.propagator_test import PropagatorTest, random_bounds


class TestDisjunctive(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # plenty of room: no pruning
            ([(0, 10), (0, 10)], [2, 2], PROP_CONSISTENCY, [[0, 10], [0, 10]]),
            # edge finding: task 0 has a compulsory part forcing task 1 to start no earlier than 3
            ([(0, 2), (0, 5)], [3, 3], PROP_CONSISTENCY, [[0, 2], [3, 5]]),
            # overload: three length-2 tasks cannot all fit before time 5
            ([(0, 3), (0, 3), (0, 3)], [2, 2, 2], PROP_INCONSISTENCY, None),
            # all start times fixed and non-overlapping: entailed
            ([(0, 0), (2, 2)], [2, 2], PROP_ENTAILMENT, [[0, 0], [2, 2]]),
            # not-first/not-last: task 0 is forced after the fixed task 1 (start 2), then task 2 cannot be
            # anything but last, so its start is raised to 4 -- a prune edge finding needs a second pass for
            ([(0, 2), (1, 1), (2, 4)], [2, 1, 1], PROP_ENTAILMENT, [[2, 2], [1, 1], [4, 4]]),
            # detectable precedence 0 << 2 (task 2 cannot precede task 0), so task 0 must complete before
            # task 2's latest start 2, lowering task 0's latest start to 1 -- a prune neither edge finding nor
            # not-first/not-last makes (even at fixpoint)
            ([(0, 2), (6, 6), (1, 2)], [1, 3, 3], PROP_CONSISTENCY, [[0, 1], [6, 6], [1, 2]]),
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
            compute_domains_disjunctive, domains, parameters, consistency_result, expected_domains
        )

    @pytest.mark.parametrize(
        "root,parameters",
        [
            # three tasks: overload, edge finding, detectable precedences
            ([(0, 3), (0, 3), (0, 3)], [2, 1, 2]),
            # a long task among short ones: not-first and not-last
            ([(0, 3), (0, 3), (0, 3)], [1, 2, 1]),
            # four unit tasks in four slots: chains of the rules in one call
            ([(0, 1), (0, 2), (0, 2), (0, 3)], [1, 1, 1, 1]),
        ],
    )
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]], parameters: list[int]) -> None:
        def is_solution(point: tuple[int, ...]) -> bool:
            return all(
                point[i] + parameters[i] <= point[j] or point[j] + parameters[j] <= point[i]
                for i in range(len(point))
                for j in range(i + 1, len(point))
            )

        self.assert_explanations_against_brute_force(compute_domains_disjunctive, root, parameters, is_solution)

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # task 0 is fixed at 0 with duration 2, thus task 1 starts at 2; its upper bound is not needed
            (
                [(0, 0), (0, 5)],
                [2, 2],
                (1, DOMAIN_MIN, 2),
                [(0, DOMAIN_MIN, 0), (0, DOMAIN_MAX, 0), (1, DOMAIN_MIN, 0)],
            ),
            # edge finding: tasks 0 and 2 (in [2, 5]) and task 1 (from 2) need 4 > 3, thus task 1 is last and starts
            # at 2 + 3; no precedence and no not-first gives it
            (
                [(2, 2), (2, 8), (3, 4), (5, 8)],
                [2, 1, 1, 1],
                (1, DOMAIN_MIN, 5),
                [(0, DOMAIN_MIN, 2), (0, DOMAIN_MAX, 3), (1, DOMAIN_MIN, 2), (2, DOMAIN_MIN, 2), (2, DOMAIN_MAX, 4)],
            ),
            # detectable precedences: tasks 1 and 3 start by 4, before task 2 can complete, thus they are before it
            (
                [(3, 7), (0, 4), (6, 8), (1, 2)],
                [4, 2, 3, 2],
                (2, DOMAIN_MIN, 8),
                [
                    (0, DOMAIN_MIN, 0),
                    (0, DOMAIN_MAX, 7),
                    (1, DOMAIN_MIN, 0),
                    (1, DOMAIN_MAX, 4),
                    (2, DOMAIN_MIN, 5),
                    (3, DOMAIN_MIN, 0),
                    (3, DOMAIN_MAX, 2),
                ],
            ),
            # not-last, the not-first of the mirrored box: tasks 0 and 1 and task 2 do not fit in [0, 10] if task 2 is
            # last, thus it completes by the latest start of one of them
            (
                [(2, 6), (0, 2), (0, 6)],
                [4, 3, 2],
                (2, DOMAIN_MAX, 4),
                [(0, DOMAIN_MIN, 0), (0, DOMAIN_MAX, 6), (1, DOMAIN_MIN, 0), (1, DOMAIN_MAX, 6), (2, DOMAIN_MAX, 6)],
            ),
            # three tasks of duration 2 in [0, 4] overload the resource; the task far away is not needed
            (
                [(0, 2), (0, 2), (0, 2), (10, 20)],
                [2, 2, 2, 1],
                (-1, DOMAIN_MIN, 0),
                [
                    (0, DOMAIN_MIN, 0),
                    (0, DOMAIN_MAX, 2),
                    (1, DOMAIN_MIN, 0),
                    (1, DOMAIN_MAX, 2),
                    (2, DOMAIN_MIN, 0),
                    (2, DOMAIN_MAX, 2),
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
        self.assert_explain(compute_domains_disjunctive, domains, parameters, literal, expected_rows)

    def test_explain_falls_back_to_naive_above_the_task_cap(self) -> None:
        # above EXPLAIN_TASK_CAP tasks the explanation is the naive one, although the bounds of task 0 give [s_1 >= 2]
        n = EXPLAIN_TASK_CAP + 1
        box = np.array([(0, 0)] + [(0, 1000)] * (n - 1), dtype=np.int32)
        parameters = np.array([2] * n, dtype=np.int32)
        out = np.zeros((2 * n, 3), dtype=np.int32)
        naive_out = np.zeros((2 * n, 3), dtype=np.int32)
        row_nb = explain_disjunctive(box, parameters, 1, DOMAIN_MIN, 2, out)
        naive_nb = explain_naive(box, parameters, 1, DOMAIN_MIN, 2, naive_out)
        assert row_nb == naive_nb and np.array_equal(out[:row_nb], naive_out[:naive_nb])

    def test_soundness_against_brute_force(self) -> None:
        # edge finding is incomplete, so staying consistent on an infeasible instance is allowed
        rng = random.Random(20260618)
        for _ in range(3000):
            n = rng.randint(2, 4)
            durations = [rng.randint(1, 3) for _ in range(n)]

            def is_solution(starts: tuple[int, ...], n: int = n, durations: list[int] = durations) -> bool:
                return all(
                    starts[i] + durations[i] <= starts[j] or starts[j] + durations[j] <= starts[i]
                    for i in range(n)
                    for j in range(i + 1, n)
                )

            self.assert_sound_against_brute_force(
                compute_domains_disjunctive, random_bounds(rng, n, 0, 7), durations, is_solution
            )
