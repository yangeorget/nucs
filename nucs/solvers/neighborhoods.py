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
The neighborhoods of a Large Neighborhood Search (LNS): the variables that each descent after a restart fixes to their
values in the best solution.

A neighborhood is a setting of BacktrackSolver. It acts only during an optimization, after its first solution: at each
return to the root (a restart, or a solution in OPTIM_RESET), the solver applies the objective bound, then fixes the
drawn variables until the next return to the root.

An LNS is incomplete: an exhausted neighborhood proves nothing, and the solver restarts. Only a descent with no fixing,
or a root that the bound empties, proves the optimum.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.solvers.state import tighten_at

PERCENTAGE_MAX = 100


@dataclass(frozen=True)
class RandomNeighborhood:
    """
    The neighborhood of the MiniZinc annotation relax_and_reconstruct(x, p): at each return to the root after a
    solution, each variable of x is fixed to its value in the best solution with a probability of p percent.

    Each search starts the generator again from seed, so that the searches are deterministic.
    """

    variables: Sequence[int]
    fix_percentage: int  # from 0 to 100
    seed: int = 0
    variable_array: NDArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """
        Checks the percentage, and makes the array of the variables.
        """
        if not 0 <= self.fix_percentage <= PERCENTAGE_MAX:
            raise ValueError(f"The fix percentage must be from 0 to {PERCENTAGE_MAX}, not {self.fix_percentage}")
        if self.seed < 0:
            raise ValueError(f"The seed must not be negative, not {self.seed}")
        object.__setattr__(self, "variable_array", np.array(self.variables, dtype=np.int64))

    def generator(self) -> np.random.Generator:
        """
        Returns a new generator of the draws, for a new search.

        :return: the generator
        :rtype: np.random.Generator
        """
        return np.random.default_rng(self.seed)

    def draw(self, generator: np.random.Generator) -> NDArray:
        """
        Draws the positions, in variables, of the variables that the next neighborhood fixes.

        :param generator: the generator of the search
        :type generator: np.random.Generator

        :return: the positions
        :rtype: NDArray
        """
        return np.flatnonzero(generator.random(len(self.variable_array)) * PERCENTAGE_MAX < self.fix_percentage)

    def __str__(self) -> str:
        """
        Returns the neighborhood, as the solver logs it.

        :return: the description of the neighborhood
        :rtype: str
        """
        return f"a random neighborhood that fixes {self.fix_percentage}% of {len(self.variables)} variables"


@njit(cache=True)
def fix_at_root(
    state: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    variables: NDArray,
    values: NDArray,
) -> int:
    """
    Fixes variables to values at the root, with a mark of 0: the next return to the root undoes them.

    The events schedule nobody: at the root, all the propagators are in the queue. A value outside its domain is not
    written: the objective bound can exclude the best value of the objective, and an empty root would read as a proof.

    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param variables: the variables to fix
    :type variables: NDArray
    :param values: the value of each variable
    :type values: NDArray

    :return: the number of the variables that the fixings narrowed: 0 when the root is the same
    :rtype: int
    """
    narrowed_nb = 0
    utrail_sz = utrail_top[0]
    for idx in range(len(variables)):
        variable = variables[idx]
        value = values[idx]
        cell_idx = variable << 1
        if state[cell_idx + DOMAIN_MIN] <= value <= state[cell_idx + DOMAIN_MAX] and (
            state[cell_idx + DOMAIN_MIN] < state[cell_idx + DOMAIN_MAX]
        ):
            _, utrail_sz = tighten_at(state, utrail_log, utrail_indices, 0, utrail_sz, variable, value, value)
            narrowed_nb += 1
    utrail_top[0] = utrail_sz
    return narrowed_nb
