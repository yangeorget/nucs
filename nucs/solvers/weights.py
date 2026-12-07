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
"""
The propagator weights: how often each propagator failed, which the dom/wdeg variable heuristic reads. The variable
activities of LcgSolver (design/proposals/lcg.md, 3.6) use the same layout and the same functions.

One float64 array holds a weight per propagator, then the increment that the next failure adds, then the factor by
which each failure multiplies that increment:

    [ weight of propagator 0 | ... | weight of propagator P - 1 | increment | growth ]

A failure adds the increment to one weight, then grows the increment (weights_bump). A conflict of LcgSolver adds the
increment to the activity of each variable of its analysis (weights_add), then grows the increment once
(weights_grow).

The weights are global and monotone. Nothing trails them, and neither a backtrack nor a restart resets them: what the
search learns about the constraints stays valid in every part of the tree (Choco and Gecode do the same).

A growth above 1 gives the decay of Gecode's AFC without a pass over all the weights at each failure: to make the old
failures count less is the same as to make the new ones count more. When the increment gets too large, all the
cells are divided by the same factor, which keeps every ratio.
"""

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

# the cells after the weights, as indices from the end of the array, so that they do not depend on the number of
# propagators
WEIGHTS_INCREMENT = -2  # the increment that the next failure adds
WEIGHTS_GROWTH = -1  # the factor by which each failure multiplies the increment
WEIGHTS_RESCALE_LIMIT = 1e100  # the increment above which the weights and the increment are rescaled
WEIGHTS_RESCALE_FACTOR = 1e-100


def weights_init(propagator_nb: int, decay: float = 1.0, decay_name: str = "weight decay") -> NDArray:
    """
    Allocates the propagator weights: each propagator starts at 1, as each failure adds 1 at first.

    :param propagator_nb: the number of propagators
    :type propagator_nb: int
    :param decay: in (0, 1], how much the weight of a failure keeps after each later failure;
                  1 counts all the failures the same (dom/wdeg), less than 1 prefers the recent ones (AFC)
    :type decay: float
    :param decay_name: the name of the decay for the error message, defaults to "weight decay"
    :type decay_name: str

    :return: the weights, followed by the increment and its growth
    :rtype: NDArray
    """
    if not 0.0 < decay <= 1.0:
        raise ValueError(f"The {decay_name} must be in (0, 1], not {decay}")
    weights = np.ones(propagator_nb + 2, dtype=np.float64)
    weights[WEIGHTS_GROWTH] = 1.0 / decay
    return weights


# always inlined: bc_algorithm is compiled without the reference-counting runtime and calls it (see bc_algorithm)
@njit(cache=True, inline="always")
def weights_bump(propagator_weights: NDArray, propagator: int) -> None:
    """
    Records a failure of a propagator.

    :param propagator_weights: the weights, followed by the increment and its growth
    :type propagator_weights: NDArray
    :param propagator: the propagator that failed
    :type propagator: int
    """
    weights_add(propagator_weights, propagator)
    weights_grow(propagator_weights)


@njit(cache=True, inline="always")
def weights_add(weights: NDArray, idx: int) -> None:
    """
    Adds the increment to one weight.

    The weight stays below the limit of the rescale: with a growth g above 1, a weight is at most the sum of the past
    increments and its start value, that is at most g / (g - 1) times the increment plus 1; with a growth of 1, it is a
    count.

    :param weights: the weights, followed by the increment and its growth
    :type weights: NDArray
    :param idx: the index of the weight
    :type idx: int
    """
    weights[idx] += weights[WEIGHTS_INCREMENT]


@njit(cache=True, inline="always")
def weights_grow(weights: NDArray) -> None:
    """
    Multiplies the increment by its growth, and rescales all the cells when the increment passes the limit.

    :param weights: the weights, followed by the increment and its growth
    :type weights: NDArray
    """
    increment = weights[WEIGHTS_INCREMENT] * weights[WEIGHTS_GROWTH]
    if increment > WEIGHTS_RESCALE_LIMIT:
        for idx in range(len(weights) + WEIGHTS_INCREMENT):  # the weights, the cells before the increment
            weights[idx] *= WEIGHTS_RESCALE_FACTOR
        increment *= WEIGHTS_RESCALE_FACTOR
    weights[WEIGHTS_INCREMENT] = increment
