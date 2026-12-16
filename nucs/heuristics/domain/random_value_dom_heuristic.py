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

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DECISION_EQ, DOMAIN_MAX, DOMAIN_MIN

# the largest seed of seed_random: the generator of Numba takes a 32-bit unsigned seed, so that a larger or a negative
# one gives the draws of the seed equal to it modulo 2^32
RANDOM_SEED_MAX = (1 << 32) - 1


@njit(cache=True)
def random_value_dom_heuristic(
    domains: NDArray, variable: int, saved_values: NDArray, params: NDArray
) -> tuple[int, int]:
    """
    Chooses a value uniformly at random in the domain.

    This is FlatZinc's indomain_random. Domains are intervals here, so every value between the two bounds
    is in the domain and drawing uniformly between them needs no rejection.

    The draw is a decision, not a restriction: DECISION_EQ parks the values below and above the one it
    picks, so the enumeration stays exhaustive and only the order in which it is explored is random.

    :param domains: the domains
    :type domains: NDArray
    :param variable: the variable
    :type variable: int
    :param saved_values: the saved value of each variable, unused here
    :type saved_values: NDArray
    :param params: a two-dimensional parameter array, unused here
    :type params: NDArray

    :return: the kind of the decision and the value the domain is split at
    :rtype: Tuple[int, int]
    """
    return DECISION_EQ, random.randint(domains[variable, DOMAIN_MIN], domains[variable, DOMAIN_MAX])


@njit(cache=True)
def seed_random(seed: int) -> None:
    """
    Sets the seed of the random generator that random_value_dom_heuristic uses.

    Numba gives jitted code its own generator, which random.seed in plain Python does not set: only a call in jitted
    code does. With NUMBA_DISABLE_JIT=1, this function is plain Python and sets the generator of Python, which the
    heuristic then uses.

    :param seed: the seed, from 0 to RANDOM_SEED_MAX
    :type seed: int
    """
    random.seed(seed)
