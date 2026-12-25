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
from collections.abc import Callable

import numpy as np
import pytest

from nucs.constants import PROP_ENTAILMENT, PROP_FLAG_GUARDED, PROP_INCONSISTENCY
from nucs.propagators.add_c_eq_propagator import compute_domains_add_c_eq
from nucs.propagators.eq_c_imp_propagator import compute_domains_eq_c_imp
from nucs.propagators.eq_c_reif_propagator import compute_domains_eq_c_reif
from nucs.propagators.eq_imp_propagator import compute_domains_eq_imp
from nucs.propagators.eq_propagator import compute_domains_eq
from nucs.propagators.eq_reif_propagator import compute_domains_eq_reif
from nucs.propagators.explanations import INT32_MAX, INT32_MIN
from nucs.propagators.leq_c_imp_propagator import compute_domains_leq_c_imp
from nucs.propagators.leq_c_propagator import compute_domains_leq_c
from nucs.propagators.leq_c_reif_propagator import compute_domains_leq_c_reif
from nucs.propagators.neq_c_imp_propagator import compute_domains_neq_c_imp
from nucs.propagators.neq_c_reif_propagator import compute_domains_neq_c_reif
from nucs.propagators.neq_imp_propagator import compute_domains_neq_imp
from nucs.propagators.neq_propagator import compute_domains_neq
from nucs.propagators.neq_reif_propagator import compute_domains_neq_reif
from nucs.propagators.propagators import ALGORITHM_FLAGS, COMPUTE_DOMAINS_FCTS
from tests.propagators.propagator_test import PropagatorTest

# how the boolean b, when there is one, links to the comparison
LINKS: dict[str, Callable[[int, bool], bool]] = {
    "plain": lambda b, holds: holds,
    "reif": lambda b, holds: (b == 1) == holds,
    "imp": lambda b, holds: b == 0 or holds,
}
# the comparison of x with y, where y is a constant in the propagators that have one
EQ: Callable[[int, int, int], bool] = lambda x, y, c: x == y
NEQ: Callable[[int, int, int], bool] = lambda x, y, c: x != y
LEQ_C: Callable[[int, int, int], bool] = lambda x, y, c: x <= y + c
ADD_C_EQ: Callable[[int, int, int], bool] = lambda x, y, c: x + c == y

# (compute_domains, link, comparison, what the parameter is: nothing, the operand y, or c)
COMPARISONS: list[tuple[Callable, str, Callable[[int, int, int], bool], str]] = [
    (compute_domains_eq, "plain", EQ, ""),
    (compute_domains_eq_reif, "reif", EQ, ""),
    (compute_domains_eq_imp, "imp", EQ, ""),
    (compute_domains_eq_c_reif, "reif", EQ, "y"),
    (compute_domains_eq_c_imp, "imp", EQ, "y"),
    (compute_domains_neq, "plain", NEQ, ""),
    (compute_domains_neq_reif, "reif", NEQ, ""),
    (compute_domains_neq_imp, "imp", NEQ, ""),
    (compute_domains_neq_c_reif, "reif", NEQ, "y"),
    (compute_domains_neq_c_imp, "imp", NEQ, "y"),
    (compute_domains_leq_c, "plain", LEQ_C, "c"),
    (compute_domains_leq_c_reif, "reif", LEQ_C, "c"),
    (compute_domains_leq_c_imp, "imp", LEQ_C, "c"),
    (compute_domains_add_c_eq, "plain", ADD_C_EQ, "c"),
]
COMPARISON_IDS = [comparison[0].__name__.removeprefix("compute_domains_") for comparison in COMPARISONS]
# the propagators that write guards
GUARDED = [
    comparison
    for comparison in COMPARISONS
    if ALGORITHM_FLAGS[COMPUTE_DOMAINS_FCTS.index(comparison[0])] & PROP_FLAG_GUARDED
]
GUARDED_IDS = [comparison[0].__name__.removeprefix("compute_domains_") for comparison in GUARDED]


def _is_solution(link: str, comparison: Callable, parameter: str, value: int | None) -> Callable:
    """
    Returns the predicate of a propagator over the points of its box.
    """

    def is_solution(point: tuple[int, ...]) -> bool:
        b, operands = (1, point) if link == "plain" else (point[0], point[1:])
        x, y = (operands[0], value) if parameter == "y" else operands
        return LINKS[link](b, comparison(int(x), y, value))

    return is_solution


def _boxes(link: str, parameter: str, intervals: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """
    Returns all the boxes of a propagator whose operands have their domains in a list of intervals.
    """
    booleans: list[list[tuple[int, int]]] = [] if link == "plain" else [[(0, 0), (1, 1), (0, 1)]]
    operands = [intervals] * (1 if parameter == "y" else 2)
    return [list(box) for box in itertools.product(*booleans, *operands)]


class TestComparisons(PropagatorTest):
    @pytest.mark.parametrize("compute_domains_fct,link,comparison,parameter", COMPARISONS, ids=COMPARISON_IDS)
    def test_soundness_at_the_int32_limits(
        self, compute_domains_fct: Callable, link: str, comparison: Callable, parameter: str
    ) -> None:
        # a new bound that passes a limit becomes a bound at the other limit: a wrong status, and no error
        # 4 values at each limit: the explanations of leq_c_reif can overflow only when a bound moves by 2 or more
        limits = [(a + lo, a + hi) for a in (INT32_MIN, INT32_MAX - 3) for lo in range(4) for hi in range(lo, 4)]
        values: dict[str, list] = {
            "": [None],
            "y": [INT32_MIN, INT32_MIN + 1, INT32_MAX - 1, INT32_MAX],
            "c": [INT32_MIN, -2, -1, 0, 1, 2, INT32_MAX],
        }
        for value in values[parameter]:
            is_solution = _is_solution(link, comparison, parameter, value)
            for box in _boxes(link, parameter, limits):
                self.assert_sound_against_brute_force(
                    compute_domains_fct, box, [] if value is None else [value], is_solution
                )

    @pytest.mark.parametrize("compute_domains_fct,link,comparison,parameter", GUARDED, ids=GUARDED_IDS)
    def test_guards_are_sound(
        self, compute_domains_fct: Callable, link: str, comparison: Callable, parameter: str
    ) -> None:
        # 4 values for x and y: a common value, its neighbor, and one value on each side
        operands = [(0, 3)] if parameter == "y" else [(0, 3), (0, 3)]
        root = operands if link == "plain" else [(0, 1), *operands]
        values: dict[str, list[list[int]]] = {"": [[]], "y": [[-1], [0], [1], [3]], "c": [[-4], [-1], [0], [2]]}
        for parameters in values[parameter]:
            self.assert_guards_are_sound(compute_domains_fct, root, parameters)

    @pytest.mark.parametrize("compute_domains_fct,link,comparison,parameter", COMPARISONS, ids=COMPARISON_IDS)
    def test_entailment_is_reported(
        self, compute_domains_fct: Callable, link: str, comparison: Callable, parameter: str
    ) -> None:
        # a call claims the entailment as soon as each point left is a solution: the engine then makes no other call
        intervals = [(lo, hi) for lo in range(4) for hi in range(lo, 4)]
        for value in [None] if parameter == "" else [-1, 0, 2]:
            is_solution = _is_solution(link, comparison, parameter, value)
            for box in _boxes(link, parameter, intervals):
                domains = np.array(box, dtype=np.int32)
                parameters = np.array([] if value is None else [value], dtype=np.int32)
                # the cells of the guards, two for each variable
                status = compute_domains_fct(domains, parameters, np.empty(2 * len(domains), dtype=np.int32))
                if status != PROP_INCONSISTENCY:
                    points = itertools.product(*[range(lo, hi + 1) for lo, hi in domains.tolist()])
                    entailed = all(is_solution(point) for point in points)
                    assert (status == PROP_ENTAILMENT) == entailed, f"{box} {value} -> {domains.tolist()}"
