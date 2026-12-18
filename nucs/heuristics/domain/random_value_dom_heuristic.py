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

# Numba takes a 32-bit unsigned seed: a larger or a negative seed acts as the seed modulo 2^32
RANDOM_SEED_MAX = (1 << 32) - 1


@njit(cache=True)
def random_value_dom_heuristic(
    domains: NDArray, variable: int, saved_values: NDArray, params: NDArray
) -> tuple[int, int]:
    """
    Chooses a value at random in the domain, uniformly: the indomain_random of FlatZinc.

    A domain is an interval, so the draw needs no rejection. The draw is a decision: DECISION_EQ parks the values below
    and above it, so the enumeration stays complete; only the order is random.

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
    Sets the seed of the generator of random_value_dom_heuristic.

    Jitted code has its own generator, which only a call in jitted code can seed. With NUMBA_DISABLE_JIT=1, this sets
    the generator of Python, which the heuristic then uses.

    :param seed: the seed, from 0 to RANDOM_SEED_MAX
    :type seed: int
    """
    random.seed(seed)
