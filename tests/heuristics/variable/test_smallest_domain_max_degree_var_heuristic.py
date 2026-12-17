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

import pytest

from nucs.heuristics.variable.smallest_domain_max_degree_var_heuristic import smallest_domain_max_degree_var_heuristic
from tests.heuristics.variable.var_heuristic_test import call_var_heuristic


class TestSmallestDomainMaxDegreeVarHeuristic:
    @pytest.mark.parametrize(
        "domains,propagators,entailed,decision_variables,expected",
        [
            # the smallest domain wins, whatever the degrees
            ([(0, 3), (0, 1), (0, 3)], [[0, 2], [0, 2], [1]], None, None, 1),
            # x0 and x2 tie on the size: x2 has the larger degree
            ([(0, 1), (0, 5), (0, 1)], [[0, 1], [1, 2], [2]], None, None, 2),
            # a later variable with a smaller domain wins over an earlier one with a larger degree
            ([(0, 2), (0, 1)], [[0], [0], [0, 1]], None, None, 1),
            # an entailed propagator does not count: x0 and x2 then have degree 1, x0 is first
            ([(0, 1), (0, 5), (0, 1)], [[0, 1], [1, 2], [2]], [0, 0, 1], None, 0),
            # a tie on the size and on the degree goes to the first variable in decision order
            ([(0, 1), (0, 1)], [[0, 1]], None, None, 0),
            ([(0, 1), (0, 1)], [[0, 1]], None, [1, 0], 1),
            # a bound variable is never chosen
            ([(4, 4), (0, 3)], [[0, 1], [0]], None, None, 1),
            # all the variables are bound
            ([(3, 3), (7, 7)], [[0, 1]], None, None, -1),
        ],
    )
    def test_selects_the_smallest_domain_then_the_largest_degree(
        self,
        domains: list[tuple[int, int]],
        propagators: list[list[int]],
        entailed: list[int] | None,
        decision_variables: list[int] | None,
        expected: int,
    ) -> None:
        chosen = call_var_heuristic(
            smallest_domain_max_degree_var_heuristic, domains, decision_variables, propagators, entailed
        )
        assert chosen == expected

    def test_against_a_lexicographic_reference(self) -> None:
        # the heuristic computes the degree only for a variable whose domain is as small as the best so far: compare
        # it with the plain definition on random networks of dummy propagators, which watch all their variables
        rng = random.Random(20261217)
        for _ in range(300):
            n = rng.randint(1, 6)
            domains = [(lo, lo + rng.choice([0, 0, 1, 1, 2, 3])) for lo in (rng.randint(-2, 2) for _ in range(n))]
            propagators = [rng.sample(range(n), rng.randint(1, n)) for _ in range(rng.randint(0, 6))]
            entailed = [rng.randint(0, 1) for _ in propagators]
            order = rng.sample(range(n), n)
            keys = {
                v: (
                    domains[v][1] - domains[v][0],
                    -sum(1 for p, e in zip(propagators, entailed) if v in p and not e),
                    order.index(v),
                )
                for v in order
                if domains[v][0] < domains[v][1]
            }
            expected = min(keys, key=lambda v: keys[v]) if keys else -1
            chosen = call_var_heuristic(smallest_domain_max_degree_var_heuristic, domains, order, propagators, entailed)
            assert chosen == expected, f"{domains} {propagators} {entailed} {order}"
