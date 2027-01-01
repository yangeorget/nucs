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
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray
from rich import print

from nucs.constants import EVENT_MASK_NB, EVENT_NB, PROP_FLAG_GUARDED, PROP_FLAG_LOCAL_GUARDS
from nucs.numba_helper import addresses_from_functions, function_at
from nucs.propagators.propagators import (
    ALG_DUMMY,
    ALGORITHM_FLAGS,
    GET_COMPLEXITY_FCTS,
    GET_TRIGGERS_FCTS,
    IS_VACUOUS_FCTS,
    SIGN_GET_TRIGGERS,
    TYPE_GET_TRIGGERS,
    get_algorithm_names,
    get_state_sz,
)

logger = logging.getLogger(__name__)

# The number of priority buckets. A priority is a bucket index; a larger value goes to the last bucket. A bucket is
# FIFO.
BUCKET_NB = 8
# The bits that compute_priority removes from the complexity per bucket: 1 gives powers of 2, 2 gives powers of 4.
BUCKET_FACTOR = 2


PROBLEM_INCONSISTENT = 0
PROBLEM_UNBOUND = 1  # the filtering is complete, but the problem is not solved
PROBLEM_BOUND = 2

# The columns of offsets.
OFFSETS_VARIABLE = 0
OFFSETS_PARAM = 1
OFFSETS_STATE = 2  # absolute in state
OFFSETS_STATE_HINT = 3  # where the untrailed hint suffix of the state block starts
OFFSETS_WIDTH = 4

# The columns of propagator_infos, one row per propagator. All the cells are uint8.
INFO_ALGORITHM = 0
INFO_PRIORITY = 1  # the bucket of the propagator in the queue
INFO_COPIES = 2  # 1 when the propagator has a variable more than once
INFO_WIDTH = 3


class Problem:
    """
    A problem is defined by:
    - a list of domains,
    - a list of propagators.
    A variable is a domain index.
    """

    def __init__(self, domains: Iterable[tuple[int, int]]):
        """
        Initializes the problem.

        :param domains: the domains
        :type domains: Union[Iterable[Tuple[int, int]]]
        """
        self.unbound_variable_nb = 0
        self.domains = [(domain, domain) if isinstance(domain, int) else domain for domain in domains]
        self.domain_nb = len(self.domains)
        self.propagators: list[tuple[list[int], int, list[int]]] = []
        self.redundant_propagators: list[int] = []  # the indices of the propagators of the redundant constraints
        self.propagator_nb = 0

    def add_variable(self, domain: int | tuple[int, int]) -> int:
        """
        Adds an extra variable to the problem.

        :param domain: the domain of the variable
        :type domain: Union[int, Tuple[int, int]]

        :return: the extra variable
        :rtype: int
        """
        var = len(self.domains)
        self.domains.append((domain, domain) if isinstance(domain, int) else domain)
        self.domain_nb = var + 1
        return var

    def add_variables(self, domains: Sequence[int | tuple[int, int]]) -> int:
        """
        Adds extra variables to the problem.

        :param domains: the domains of the variables
        :type domains: Sequence[Union[int, Tuple[int, int]]]

        :return: the first added variable
        :rtype: int
        """
        var = len(self.domains)
        self.domains.extend([(domain, domain) if isinstance(domain, int) else domain for domain in domains])
        self.domain_nb = len(self.domains)
        return var

    def add_propagator(
        self,
        algorithm: int,
        variables: Iterable[int],
        parameters: Iterable[int] | None = None,
        redundant: bool = False,
    ) -> None:
        """
        Adds an extra propagator.

        :param algorithm: the algorithm id
        :type algorithm: int
        :param variables: the variables on which the propagator applies
        :type variables: Iterable[int]
        :param parameters: the parameters of the propagator
        :type parameters: Optional[Iterable[int]]
        :param redundant: whether the constraint follows from the other constraints and only adds pruning; its propagator
                          then waits in the last bucket of the queue, where it does not repeat the work of the others
        :type redundant: bool
        """
        parameters = [] if parameters is None else list(parameters)
        variables = list(variables)
        # The parameters alone can make a constraint vacuous: the propagator is not posted at all.
        if IS_VACUOUS_FCTS[algorithm](len(variables), parameters, [self.domains[variable] for variable in variables]):
            logger.debug(f"Not posting a vacuous propagator {algorithm}")
            return
        if redundant:
            self.redundant_propagators.append(self.propagator_nb)
        self.propagators.append((variables, algorithm, parameters))
        self.propagator_nb += 1

    def init(self) -> None:
        """
        Completes the initialization of the problem.
        """
        logger.debug("Initializing problem")
        # counted from zero: a count from an earlier solver would make the search find no solution
        self.unbound_variable_nb = sum(1 for domain_min, domain_max in self.domains if domain_min != domain_max)
        # the domains that a search resets to; the domains of the solver are a view of state that the search overwrites
        self.initial_domains = np.array(self.domains, dtype=np.int32).reshape(-1, 2)  # (0, 2) with no variable
        self.init_propagator_infos()
        # next to propagator_infos, so that the flags cover each algorithm that the problem can name, also one
        # registered after import
        self.algorithm_flags = np.array(ALGORITHM_FLAGS, dtype=np.uint8)
        self.init_propagator_arrays()
        self.init_triggers()
        logger.debug("Problem initialized")
        logger.info(f"Problem has {self.domain_nb} variables, {self.unbound_variable_nb} of them unbound")
        algorithm_names = get_algorithm_names()
        algorithm_counts = Counter(algorithm_names[algorithm] for algorithm in self.propagator_infos[:, INFO_ALGORITHM])
        logger.info(
            f"Problem has {self.propagator_nb} propagators: "
            + ", ".join(f"{count} {name}" for name, count in sorted(algorithm_counts.items()))
        )

    def init_propagator_infos(self) -> None:
        """
        Initializes propagator_infos, one row of INFO_WIDTH uint8 cells per propagator.

        - INFO_ALGORITHM: the ALG_* id of the propagator.
        - INFO_PRIORITY: the bucket of the propagator in the queue (compute_priority, from its complexity): a costlier
          propagator runs after the cheaper ones, and the propagator of a redundant constraint is in the last bucket.
        - INFO_COPIES: 1 when the propagator has a variable more than once (count_eq in magic_sequence). It can narrow
          the copies to different bounds and not fail, so the consistency algorithm gives it a write-back that
          intersects the copies (update_domains_of_copies).

        One array, because the consistency algorithm reads the three cells at each call. Not columns of offsets: they
        are not offsets, and offsets has a closing row with no propagator.
        """
        logger.debug("Initializing propagator infos")
        self.propagator_infos = np.zeros((self.propagator_nb, INFO_WIDTH), dtype=np.uint8)
        # one write per column: a write of one cell from Python costs about 100 ns
        self.propagator_infos[:, INFO_ALGORITHM] = [algorithm for _, algorithm, _ in self.propagators]
        self.propagator_infos[:, INFO_PRIORITY] = [
            compute_priority(GET_COMPLEXITY_FCTS[algorithm](len(variables), parameters))
            for variables, algorithm, parameters in self.propagators
        ]
        self.propagator_infos[self.redundant_propagators, INFO_PRIORITY] = BUCKET_NB - 1
        self.propagator_infos[:, INFO_COPIES] = [
            len(set(variables)) < len(variables) for variables, _, _ in self.propagators
        ]

    def init_propagator_arrays(self) -> None:
        """
        Initializes the offsets and the propagator variables and parameters.

        Propagator p owns the slice offsets[p, col]:offsets[p + 1, col] of each global array; a closing row holds the
        totals.

        OFFSETS_STATE holds absolute indices in the state array, from 2 * domain_nb + propagator_nb, so that
        bc_algorithm slices the state directly. OFFSETS_STATE_HINT is where the untrailed hint suffix of each block
        starts: the trailed prefix is [offsets[p, OFFSETS_STATE], offsets[p, OFFSETS_STATE_HINT]). It is a column, so
        that the call loads one row and SIGN_CONSISTENCY_ALG keeps its arguments.
        """
        logger.debug("Initializing offsets")
        self.offsets = np.zeros((self.propagator_nb + 1, OFFSETS_WIDTH), dtype=np.uint32)
        state_base = 2 * self.domain_nb + self.propagator_nb
        self.offsets[0, OFFSETS_STATE] = self.offsets[0, OFFSETS_STATE_HINT] = state_base
        self.state_trailed_width = 0
        for propagator_idx, propagator in enumerate(self.propagators):
            self.offsets[propagator_idx + 1, OFFSETS_VARIABLE] = self.offsets[propagator_idx, OFFSETS_VARIABLE] + len(
                propagator[0]
            )
            self.offsets[propagator_idx + 1, OFFSETS_PARAM] = self.offsets[propagator_idx, OFFSETS_PARAM] + len(
                propagator[2]
            )
            trailed_nb, hint_nb = get_state_sz(propagator[1], len(propagator[0]), propagator[2])
            self.state_trailed_width += trailed_nb
            state_start = self.offsets[propagator_idx, OFFSETS_STATE]
            self.offsets[propagator_idx, OFFSETS_STATE_HINT] = state_start + trailed_nb
            self.offsets[propagator_idx + 1, OFFSETS_STATE] = state_start + trailed_nb + hint_nb
        self.state_width = int(self.offsets[-1, OFFSETS_STATE] - state_base)
        # the last row has no propagator; keep its hint start equal to its state start
        self.offsets[-1, OFFSETS_STATE_HINT] = self.offsets[-1, OFFSETS_STATE]
        logger.debug("Initializing props")
        self.propagator_variables = np.empty(self.offsets[-1, OFFSETS_VARIABLE], dtype=np.uint32)
        self.propagator_parameters = np.empty(self.offsets[-1, OFFSETS_PARAM], dtype=np.int32)
        for propagator_idx, propagator in enumerate(self.propagators):
            var_start, var_end = (
                self.offsets[propagator_idx, OFFSETS_VARIABLE],
                self.offsets[propagator_idx + 1, OFFSETS_VARIABLE],
            )
            param_start, param_end = (
                self.offsets[propagator_idx, OFFSETS_PARAM],
                self.offsets[propagator_idx + 1, OFFSETS_PARAM],
            )
            self.propagator_variables[var_start:var_end] = propagator[0]
            self.propagator_parameters[param_start:param_end] = propagator[2]

    def init_triggers(self) -> None:
        """
        Initializes the triggers: the propagators to schedule for each (variable, event).

        A dense array would be huge and mostly empty, so the map is CSR: triggers is the flat list, and triggers_offsets
        gives the slice of each (variable, event).

        The second part of triggers holds, for each entry of the first part, the index in the state of the guard that
        the propagator has for the variable, 0 for none (see nucs.propagators.guards). The index of a local guard is
        negative, and a third part then holds the index of the cell that tells if the guard is valid. This part exists
        only when a propagator has local guards. The parts are in the same array, so that SIGN_CONSISTENCY_ALG keeps its
        arguments.

        It needs propagator_infos, algorithm_flags, the offsets and the propagator variables and parameters.
        """
        logger.debug("Initializing triggers")
        # only the algorithms of the problem, so that the init cost depends on the problem
        get_triggers_addrs = addresses_from_functions(
            GET_TRIGGERS_FCTS, SIGN_GET_TRIGGERS, np.unique(self.propagator_infos[:, INFO_ALGORITHM]), ALG_DUMMY
        )
        propagator_arrays = (
            self.offsets,
            self.propagator_variables,
            self.propagator_parameters,
            self.propagator_infos,
            self.algorithm_flags,
            get_triggers_addrs,
        )
        counts = np.zeros(self.domain_nb << EVENT_NB, dtype=np.int32)
        walk_triggers(np.empty(0, dtype=np.int32), 0, counts, *propagator_arrays)
        self.triggers_offsets = np.zeros(len(counts) + 1, dtype=np.int32)
        np.cumsum(counts, out=self.triggers_offsets[1:])
        entry_nb = int(self.triggers_offsets[-1])
        local_guards = np.any(self.algorithm_flags[self.propagator_infos[:, INFO_ALGORITHM]] & PROP_FLAG_LOCAL_GUARDS)
        self.triggers = np.empty((3 if local_guards else 2) * entry_nb, dtype=np.int32)
        walk_triggers(self.triggers, entry_nb, self.triggers_offsets[:-1].copy(), *propagator_arrays)

    def solution_as_printable(self, solution: NDArray) -> Any:
        """
        Returns a printable representation of a solution.

        :param solution: the solution
        :type solution: NDArray

        :return: a printable representation of the solution
        :rtype: Any
        """
        return solution.tolist()

    def print_solution(self, solution: NDArray | None) -> None:
        """
        Prints a solution.

        :param solution: the solution, or None if there is no solution
        :type solution: Optional[NDArray]
        """
        print("No solution" if solution is None else self.solution_as_printable(solution))


@njit(cache=True)
def compute_priority(complexity: int) -> int:
    """
    Returns the priority bucket of a propagator of a given complexity.

    ceil(floor(log2(complexity)) / BUCKET_FACTOR), clamped to [0, BUCKET_NB - 1]; a complexity of 1 or less goes to
    bucket 0.

    :param complexity: the time complexity of the propagator
    :type complexity: int

    :return: the bucket index
    :rtype: int
    """
    if complexity <= 1:
        return 0
    bucket = 0
    while complexity > 1:
        complexity >>= BUCKET_FACTOR
        bucket += 1
    return min(bucket, BUCKET_NB - 1)


@njit(cache=True)
def walk_triggers(
    triggers: NDArray,
    entry_nb: int,
    cursors: NDArray,
    offsets: NDArray,
    propagator_variables: NDArray,
    propagator_parameters: NDArray,
    propagator_infos: NDArray,
    algorithm_flags: NDArray,
    get_triggers_addrs: NDArray,
) -> None:
    """
    Walks over the propagators, and moves the cursor of each (variable, event) that they trigger on by one. When
    triggers is not empty, writes the propagator at the cursor first, and the cells of its guard at the same place of the
    other parts (see init_triggers).

    The CSR triggers need two walks: with the cursors at zero and no triggers, the cursors end as the size of each slice;
    with the cursors at the start of each slice, the walk fills triggers.

    :param triggers: the flat triggers array to fill, empty to count only
    :type triggers: NDArray
    :param entry_nb: the number of entries of triggers, the size of each of its parts; 0 to count only
    :type entry_nb: int
    :param cursors: the cursor of each (variable, event), indexed variable * EVENT_MASK_NB + event
    :type cursors: NDArray
    :param offsets: the CSR offsets delimiting each propagator's variables and parameters
    :type offsets: NDArray
    :param propagator_variables: the propagator variables
    :type propagator_variables: NDArray
    :param propagator_parameters: the propagator parameters
    :type propagator_parameters: NDArray
    :param propagator_infos: the algorithm, the priority and the copies flag of each propagator
    :type propagator_infos: NDArray
    :param algorithm_flags: the PROP_FLAG_* of each algorithm
    :type algorithm_flags: NDArray
    :param get_triggers_addrs: the addresses of the get_triggers functions
    :type get_triggers_addrs: NDArray
    """
    for propagator in range(len(propagator_infos)):
        algorithm = propagator_infos[propagator, INFO_ALGORITHM]
        trigger_fct = function_at(get_triggers_addrs, algorithm, TYPE_GET_TRIGGERS)
        parameters = propagator_parameters[offsets[propagator, OFFSETS_PARAM] : offsets[propagator + 1, OFFSETS_PARAM]]
        var_start = offsets[propagator, OFFSETS_VARIABLE]
        var_end = offsets[propagator + 1, OFFSETS_VARIABLE]
        var_nb = var_end - var_start
        copies = propagator_infos[propagator, INFO_COPIES]
        guarded = algorithm_flags[algorithm] & PROP_FLAG_GUARDED != 0
        local_guards = algorithm_flags[algorithm] & PROP_FLAG_LOCAL_GUARDS != 0
        guards_end = int(offsets[propagator + 1, OFFSETS_STATE])
        for var_idx in range(var_nb):
            variable = propagator_variables[var_start + var_idx]
            trigger = variable_trigger(
                trigger_fct, var_nb, var_idx, parameters, propagator_variables, var_start, copies
            )
            # no guard for a variable with copies: its change is a change of the domains of all of them
            has_guard = guarded and not (copies and has_copy(propagator_variables, var_start, var_nb, var_idx))
            for event_mask in range(1, EVENT_MASK_NB):
                if trigger & event_mask:
                    slot = (variable << EVENT_NB) | event_mask
                    if entry_nb > 0:
                        entry = cursors[slot]
                        guard = guards_end - 2 * (int(var_nb) - var_idx) if has_guard else 0
                        triggers[entry] = propagator
                        triggers[entry_nb + entry] = -guard if local_guards else guard
                        if local_guards:
                            triggers[2 * entry_nb + entry] = offsets[propagator, OFFSETS_STATE_HINT] - 1
                    cursors[slot] += 1


@njit(cache=True, inline="always")
def has_copy(propagator_variables: NDArray, var_start: int, var_nb: int, var_idx: int) -> bool:
    """
    Tells if a propagator has a variable more than once.

    :param propagator_variables: the variables by propagators
    :type propagator_variables: NDArray
    :param var_start: where the variables of the propagator start in propagator_variables
    :type var_start: int
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param var_idx: the index of the variable among the variables of the propagator
    :type var_idx: int

    :return: true iff another index has the same variable
    :rtype: bool
    """
    for other in range(var_nb):
        if other != var_idx and propagator_variables[var_start + other] == propagator_variables[var_start + var_idx]:
            return True
    return False


@njit(cache=True, inline="always")
def variable_trigger(
    trigger_fct: Callable,
    var_nb: int,
    var_idx: int,
    parameters: NDArray,
    propagator_variables: NDArray,
    var_start: int,
    copies: int,
) -> int:
    """
    Returns the events of the variable at an index of a propagator that call the propagator again.

    A propagator is at most once in the slice of a (variable, event). When it has a variable twice (INFO_COPIES), the
    copies can have different watchers (linear_leq_c on [x, y, x] with [0, 1, 1] watches nothing on the first copy): the
    first copy gets the union, and the other copies get no event.

    :param trigger_fct: the get_triggers function of the propagator
    :type trigger_fct: Callable
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param var_idx: the index of the variable among the variables of the propagator
    :type var_idx: int
    :param parameters: the parameters of the propagator
    :type parameters: NDArray
    :param propagator_variables: the variables by propagators
    :type propagator_variables: NDArray
    :param var_start: where the variables of the propagator start in propagator_variables
    :type var_start: int
    :param copies: whether the propagator has a variable more than once, its INFO_COPIES cell
    :type copies: int

    :return: the events, as a mask
    :rtype: int
    """
    trigger = trigger_fct(var_nb, var_idx, parameters)
    if copies:
        variable = propagator_variables[var_start + var_idx]
        for other in range(var_nb):
            if other != var_idx and propagator_variables[var_start + other] == variable:
                if other < var_idx:
                    return 0  # the first copy has the events of all the copies
                trigger |= trigger_fct(var_nb, other, parameters)
    return trigger
