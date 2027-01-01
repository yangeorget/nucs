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
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.heuristics.heuristics import (
    DOM_HEURISTIC_MIN_VALUE,
    DOM_HEURISTIC_PARAMS_COLUMN_NBS,
    PARAMS_COLUMN_PER_VALUE,
    VAR_HEURISTIC_FIRST_NOT_INSTANTIATED,
    VAR_HEURISTIC_PARAMS_COLUMN_NBS,
    get_dom_heuristic_name,
    get_var_heuristic_name,
)
from nucs.numpy_helper import flatten_arrays


@dataclass(frozen=True)
class Search:
    """
    One search: the decision variables, the variable heuristic that chooses the next one, and the domain heuristic that
    splits it (each with optional parameters). A :class:`BacktrackSolver` runs a list of searches in order; each search
    stays active until all its decision variables are bound. A search is frozen: use :func:`dataclasses.replace` to
    change one.
    """

    decision_variables: Iterable[int] | None = None
    var_heuristic: int = VAR_HEURISTIC_FIRST_NOT_INSTANTIATED
    var_heuristic_params: list[list[int]] = field(default_factory=lambda: [[]])
    dom_heuristic: int = DOM_HEURISTIC_MIN_VALUE
    dom_heuristic_params: list[list[int]] = field(default_factory=lambda: [[]])


# one search on all the variables with the default heuristics; frozen, so one object serves all the solvers
SEARCHES_DEFAULT: tuple[Search, ...] = (Search(),)


@dataclass(frozen=True)
class FlatSearches:
    """
    A list of searches as the compiled search reads it: the lists of all the searches, concatenated, with the CSR
    offsets of each search.
    """

    decision_variables: NDArray
    decision_variables_offsets: NDArray
    var_heuristics: list[int]
    var_heuristic_params: NDArray
    var_heuristic_params_offsets: NDArray
    var_heuristic_params_shapes: NDArray
    dom_heuristics: list[int]
    dom_heuristic_params: NDArray
    dom_heuristic_params_offsets: NDArray
    dom_heuristic_params_shapes: NDArray
    # -1 for a variable that no search branches on; last-conflict can take only the decision of the search that owns the
    # conflict variable
    variable_searches: NDArray

    def decision_variables_per_search(self) -> list[list[int]]:
        """
        Returns the decision variables of each search, as they were before the flattening.

        :return: the decision variables of each search
        :rtype: List[List[int]]
        """
        return [self.decision_variables[a:b].tolist() for a, b in pairwise(self.decision_variables_offsets)]

    def check_params(self, domains: NDArray) -> None:
        """
        Checks that the parameters of each heuristic have all the cells that it reads. The compiled code does not check
        an index: it would read other memory, and the choices would be arbitrary.

        :param domains: the initial domains
        :type domains: NDArray

        :raises ValueError: if a heuristic can read outside its parameters
        """
        for search_idx, (start, end) in enumerate(pairwise(self.decision_variables_offsets)):
            variables = self.decision_variables[start:end]
            var_heuristic, dom_heuristic = self.var_heuristics[search_idx], self.dom_heuristics[search_idx]
            check_params_shape(
                f"variable heuristic {get_var_heuristic_name(var_heuristic)} of search {search_idx + 1}",
                VAR_HEURISTIC_PARAMS_COLUMN_NBS[var_heuristic],
                self.var_heuristic_params_shapes[search_idx],
                variables,
                domains,
            )
            check_params_shape(
                f"domain heuristic {get_dom_heuristic_name(dom_heuristic)} of search {search_idx + 1}",
                DOM_HEURISTIC_PARAMS_COLUMN_NBS[dom_heuristic],
                self.dom_heuristic_params_shapes[search_idx],
                variables,
                domains,
            )

    def no_decision_message(self, domains: NDArray) -> str:
        """
        Returns the message for a node where a variable is unbound and no search chooses one.

        :param domains: the domains at this node
        :type domains: NDArray

        :return: the message, with the unbound variables and what to do
        :rtype: str
        """
        unbound = np.flatnonzero(domains[:, DOMAIN_MIN] < domains[:, DOMAIN_MAX])
        in_no_search = unbound[self.variable_searches[unbound] < 0].tolist()
        reason = (
            f"variables {format_variables(in_no_search)} are in no search"
            if in_no_search
            else "the variable heuristics of their searches return -1"
        )
        return (
            f"No search chooses one of the unbound variables {format_variables(unbound.tolist())}: {reason}. A backtrack "
            "would lose solutions. Add a last search that chooses them, for example Search()"
        )

    def searches_as_printable(self) -> list[str]:
        """
        Returns, for each search, its decision variables and its heuristics by name, as the solver logs them.

        :return: one description per search
        :rtype: List[str]
        """
        return [
            f"search {search_idx + 1} on variables {format_variables(variables)}, "
            f"variable heuristic {get_var_heuristic_name(self.var_heuristics[search_idx])}"
            f"{format_params_shape(self.var_heuristic_params_shapes[search_idx])} "
            f"and domain heuristic {get_dom_heuristic_name(self.dom_heuristics[search_idx])}"
            f"{format_params_shape(self.dom_heuristic_params_shapes[search_idx])}"
            for search_idx, variables in enumerate(self.decision_variables_per_search())
        ]

    def __str__(self) -> str:
        """
        Returns the descriptions of the searches, in the order of the sequential search.

        :return: the description of the searches
        :rtype: str
        """
        return "; ".join(self.searches_as_printable())


def format_variables(variables: list[int]) -> str:
    """
    Returns a list of variables with each run of consecutive variables written as first..last.

    :param variables: the variables, in the order of the search
    :type variables: List[int]

    :return: the variables, for example "0..33, 40, 38"
    :rtype: str
    """
    runs: list[list[int]] = []
    for variable in variables:
        if runs and variable == runs[-1][1] + 1:
            runs[-1][1] = variable
        else:
            runs.append([variable, variable])
    return ", ".join(str(first) if first == last else f"{first}..{last}" for first, last in runs) or "none"


def format_params_shape(shape: NDArray) -> str:
    """
    Returns the shape of the parameters of a heuristic, or nothing when the heuristic has no parameters.

    :param shape: the (rows, columns) shape of the parameters
    :type shape: NDArray

    :return: the shape, for example " with 34x17 parameters"
    :rtype: str
    """
    return f" with {'x'.join(str(dim) for dim in shape)} parameters" if shape.prod() > 0 else ""


def check_params_shape(
    heuristic: str, column_nb: int | None, shape: NDArray, variables: NDArray, domains: NDArray
) -> None:
    """
    Checks that the parameters of one heuristic have all the cells that it reads.

    :param heuristic: the description of the heuristic, for the message
    :type heuristic: str
    :param column_nb: the number of columns that the heuristic reads, PARAMS_COLUMN_PER_VALUE, or None for no check
    :type column_nb: Optional[int]
    :param shape: the shape of the parameters
    :type shape: NDArray
    :param variables: the decision variables of the search
    :type variables: NDArray
    :param domains: the initial domains
    :type domains: NDArray

    :raises ValueError: if the heuristic can read outside its parameters
    """
    if column_nb is None:
        return
    if column_nb == PARAMS_COLUMN_PER_VALUE:
        # a bound variable needs no choice, so no cost
        variables = variables[domains[variables, DOMAIN_MIN] < domains[variables, DOMAIN_MAX]]
    if not len(variables):
        return
    if column_nb == PARAMS_COLUMN_PER_VALUE:
        if domains[variables, DOMAIN_MIN].min() < 0:
            raise ValueError(f"The {heuristic} needs a parameter for each value: a domain cannot have negative values")
        column_nb = int(domains[variables, DOMAIN_MAX].max()) + 1
    row_nb = int(variables.max()) + 1
    if shape[0] < row_nb or shape[1] < column_nb:
        raise ValueError(
            f"The {heuristic} needs at least {row_nb}x{column_nb} parameters, but it has {shape[0]}x{shape[1]}"
        )


def flatten_searches(searches: Sequence[Search], domain_nb: int) -> FlatSearches:
    """
    Flattens the searches into the arrays that the compiled search reads.

    A search with no decision variables branches on all the variables.

    :param searches: the searches, in the order of the sequential search
    :type searches: Sequence[Search]
    :param domain_nb: the number of variables of the problem
    :type domain_nb: int

    :return: the flattened searches
    :rtype: FlatSearches

    :raises ValueError: if there is no search
    """
    if len(searches) == 0:
        raise ValueError("searches must contain at least one search. Omit searches to use the default search.")
    decision_variables_per_search = [
        np.array(
            range(domain_nb) if search.decision_variables is None else list(search.decision_variables),
            dtype=np.uint32,
        )
        for search in searches
    ]
    var_params = [np.array(search.var_heuristic_params, dtype=np.int64) for search in searches]
    dom_params = [np.array(search.dom_heuristic_params, dtype=np.int64) for search in searches]
    decision_variables, decision_variables_offsets = flatten_arrays(decision_variables_per_search)
    var_heuristic_params, var_heuristic_params_offsets = flatten_arrays(var_params)
    dom_heuristic_params, dom_heuristic_params_offsets = flatten_arrays(dom_params)
    variable_searches = np.full(domain_nb, -1, dtype=np.int32)
    for search_idx in reversed(range(len(searches))):  # the first search that lists the variable wins
        variable_searches[decision_variables_per_search[search_idx]] = search_idx
    return FlatSearches(
        decision_variables=decision_variables,
        decision_variables_offsets=decision_variables_offsets,
        var_heuristics=[search.var_heuristic for search in searches],
        var_heuristic_params=var_heuristic_params,
        var_heuristic_params_offsets=var_heuristic_params_offsets,
        var_heuristic_params_shapes=np.array([params.shape for params in var_params], dtype=np.int64),
        dom_heuristics=[search.dom_heuristic for search in searches],
        dom_heuristic_params=dom_heuristic_params,
        dom_heuristic_params_offsets=dom_heuristic_params_offsets,
        dom_heuristic_params_shapes=np.array([params.shape for params in dom_params], dtype=np.int64),
        variable_searches=variable_searches,
    )
