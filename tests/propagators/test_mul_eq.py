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

import itertools

import numpy as np
import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.propagators.mul_eq_propagator import compute_domains_mul_eq
from tests.propagators.propagator_test import PropagatorTest


class TestMulEq(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            # z tightened to the product hull; x, y already bound-consistent
            ([(2, 3), (4, 5), (0, 100)], [], PROP_CONSISTENCY, [[2, 3], [4, 5], [8, 15]]),
            # x and y both forced from z (2 * 3 = 6) -> entailment
            ([(0, 10), (3, 3), (6, 6)], [], PROP_ENTAILMENT, [[2, 2], [3, 3], [6, 6]]),
            # negative factor: z hull is negative, x and y stay tight
            ([(-3, -2), (4, 5), (-100, 100)], [], PROP_CONSISTENCY, [[-3, -2], [4, 5], [-15, -8]]),
            # 2 * 3 != 7 -> inconsistency
            ([(2, 2), (3, 3), (7, 7)], [], PROP_INCONSISTENCY, None),
            # y straddles 0: x is not tightened, but z and y are
            ([(2, 4), (-1, 2), (-100, 100)], [], PROP_CONSISTENCY, [[2, 4], [-1, 2], [-4, 8]]),
            # x fixed to 0 forces z to 0 and entails the constraint for any y
            ([(0, 0), (5, 9), (-100, 100)], [], PROP_ENTAILMENT, [[0, 0], [5, 9], [0, 0]]),
            # division rounds inward: z in [7, 11], y = 3 -> x in [3, 3] (ceil(7/3)=3, floor(11/3)=3),
            # then z is re-tightened to 3 * 3 = 9 and the constraint is entailed
            ([(0, 10), (3, 3), (7, 11)], [], PROP_ENTAILMENT, [[3, 3], [3, 3], [9, 9]]),
            # x = 1 / -2 has no integer value: the empty quotient fails instead of dividing by a crossed x
            ([(-1, 0), (-2, -2), (1, 1)], [], PROP_INCONSISTENCY, None),
            ([(-2, -2), (-1, 0), (1, 1)], [], PROP_INCONSISTENCY, None),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_mul_eq, domains, parameters, consistency_result, expected_domains)

    def test_soundness_against_brute_force(self) -> None:
        # over every small domain triple spanning 0, iterated to its fixpoint as the engine iterates a non-idempotent
        # propagator: it never raises, never fails when a solution exists, and never prunes a value of one
        for x0, x1, y0, y1, z0, z1 in itertools.product(range(-3, 4), repeat=6):
            if x0 > x1 or y0 > y1 or z0 > z1:
                continue
            bounds = [(x0, x1), (y0, y1), (z0, z1)]
            solutions = [(x, y, x * y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1) if z0 <= x * y <= z1]
            domains = np.array(bounds, dtype=np.int32)
            for _ in range(50):
                before = domains.copy()
                status = compute_domains_mul_eq(domains, np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32))
                if status != PROP_CONSISTENCY or np.array_equal(before, domains):
                    break
            if status == PROP_INCONSISTENCY:
                assert not solutions, f"declared inconsistent but {solutions[0]} satisfies {bounds}"
                continue
            for solution in solutions:
                for v, value in enumerate(solution):
                    assert domains[v, 0] <= value <= domains[v, 1], f"pruned {solution} from {bounds}"

    def test_idempotent(self) -> None:
        # a call reaches its own fixpoint, which is what registering it idempotent claims: over every domain triple
        # within [-3, 3], a second call narrows nothing -- a one-pass mul_eq fails this on 496 of them
        empty = np.empty(0, dtype=np.int32)
        for x0, x1, y0, y1, z0, z1 in itertools.product(range(-3, 4), repeat=6):
            if x0 > x1 or y0 > y1 or z0 > z1:
                continue
            domains = np.array([(x0, x1), (y0, y1), (z0, z1)], dtype=np.int32)
            if compute_domains_mul_eq(domains, empty, np.zeros(1, dtype=np.int32)) == PROP_INCONSISTENCY:
                continue
            fixpoint = domains.copy()
            status = compute_domains_mul_eq(domains, empty, np.zeros(1, dtype=np.int32))
            assert status != PROP_INCONSISTENCY and np.array_equal(domains, fixpoint), (x0, x1, y0, y1, z0, z1)

    @pytest.mark.parametrize(
        "root", [[(-1, 2), (-1, 2), (-2, 3)], [(1, 3), (0, 2), (0, 6)], [(-2, 0), (1, 3), (-6, 1)]]
    )
    def test_explanations_against_brute_force(self, root: list[tuple[int, int]]) -> None:
        # 0 inside, and outside, the factors, so that the divisions run, and do not run
        self.assert_explanations_against_brute_force(
            compute_domains_mul_eq, root, [], lambda point: point[0] * point[1] == point[2]
        )

    @pytest.mark.parametrize(
        "domains,parameters,literal,expected_rows",
        [
            # z >= 6: x >= 2 and y >= 3
            ([(2, 5), (3, 7), (0, 100)], [], (2, DOMAIN_MIN, 6), [(0, DOMAIN_MIN, 2), (1, DOMAIN_MIN, 3)]),
            # x <= 3: y >= 4 and z <= 12, since x >= 4 gives z >= 16
            ([(0, 9), (4, 9), (0, 12)], [], (0, DOMAIN_MAX, 3), [(1, DOMAIN_MIN, 4), (2, DOMAIN_MAX, 12)]),
            # z <= -2: x <= -1 and y >= 2
            ([(-3, -1), (2, 4), (-100, 100)], [], (2, DOMAIN_MAX, -2), [(0, DOMAIN_MAX, -1), (1, DOMAIN_MIN, 2)]),
            # a failure: y > 0 and x * y >= 10 give x >= 4; each of the four bounds is needed
            (
                [(2, 3), (2, 3), (10, 20)],
                [],
                (-1, DOMAIN_MIN, 0),
                [(0, DOMAIN_MAX, 3), (1, DOMAIN_MIN, 2), (1, DOMAIN_MAX, 3), (2, DOMAIN_MIN, 10)],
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
        self.assert_explain(compute_domains_mul_eq, domains, parameters, literal, expected_rows)
