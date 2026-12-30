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
import logging
import time
from abc import abstractmethod
from collections.abc import Callable, Iterator, Sequence

import numpy as np
from numpy.typing import NDArray

from nucs.constants import (
    BB_BOUND,
    BB_VALUE,
    BB_VARIABLE,
    BB_WIDTH,
    DOMAIN_MAX,
    DOMAIN_MIN,
    LOG_LEVEL_INFO,
    SAVED_VALUE_NONE,
)
from nucs.heuristics.heuristics import (
    DOM_HEURISTIC_FCTS,
    SIGN_DOM_HEURISTIC,
    SIGN_VAR_HEURISTIC,
    VAR_HEURISTIC_FCTS,
    VAR_HEURISTIC_IGNORES_BOUND,
)
from nucs.numba_helper import (
    addresses_from_functions,
)
from nucs.problems.problem import INFO_ALGORITHM, INFO_PRIORITY, OFFSETS_VARIABLE, Problem
from nucs.propagators.propagators import (
    ALG_DUMMY,
    COMPUTE_DOMAINS_FCTS,
    SIGN_COMPUTE_DOMAINS,
    get_algorithm_names,
    get_algorithm_nb,
)
from nucs.solvers.buckets import buckets_create, buckets_init
from nucs.solvers.choicepoints import CHOICEPOINT_WIDTH, choicepoint_init, tighten_objective
from nucs.solvers.interrupter import INTERRUPTION_EXTERNAL, Interrupter
from nucs.solvers.live_lists import live_lists_create
from nucs.solvers.neighborhoods import RandomNeighborhood, fix_at_root
from nucs.solvers.restart_policies import RESTART_POLICY_NEVER, RestartPolicy
from nucs.solvers.searches import SEARCHES_DEFAULT, Search, flatten_searches
from nucs.solvers.solver import OPTIM_RESET, Solver, format_timeout
from nucs.solvers.state import TIGHTENING_UTRAIL_ENTRY_NB
from nucs.solvers.weights import weights_init
from nucs.statistics import (
    STATS_IDX_SOLVER_ELAPSED_TIME,
    STATS_IDX_SOLVER_RESTART_NB,
    statistics_as_dictionary,
    statistics_init,
)

logger = logging.getLogger(__name__)

# Why a search loop returned. The undo trail and the choice point stack cannot grow inside @njit: when one is full, the
# search stops, the solver grows it and the search resumes with no loss.
SOLVER_RUNNING = 0  # no reason to return: the steps of a loop give it, never a loop
SOLVER_SOLUTION = 1  # the domains are a solution, which the caller copies: a loop cannot make an array
SOLVER_NO_SOLUTION = 2  # no solution is left
SOLVER_UTRAIL_FULL = 3  # the undo trail is full
SOLVER_CHOICEPOINTS_FULL = 4  # the choice point stack is full
SOLVER_INTERRUPTED = 5  # interrupt() stopped the search
SOLVER_RESTART = 6  # the descent reached its failure limit
SOLVER_NO_DECISION = 7  # a variable is unbound and no search chooses one: a mistake in the searches

# The cells of search_control: the state of the restarts, of last-conflict and of the live lists. This is solver state:
# it is not trailed.
SEARCH_CONTROL_RESTART_LIMIT = 0  # -1 for no restart
SEARCH_CONTROL_FAILURE_NB = 1  # the failures since the last start from the root
SEARCH_CONTROL_LAST_CONFLICT = 2
SEARCH_CONTROL_CONFLICT_VARIABLE = 3  # -1 when none
SEARCH_CONTROL_DECISION_VARIABLE = 4  # -1 after a refutation
SEARCH_CONTROL_LEVEL = 5  # the lowest choice point since the last choice
SEARCH_CONTROL_LIVE_LIST_NB = 6  # the rows of the live lists in use
# the live lists serve the searches before this one: the first whose heuristic reads the bound variables, or the end
SEARCH_CONTROL_LIVE_SEARCH_NB = 7
SEARCH_CONTROL_WIDTH = 8

# The undo trail entries that a step needs in addition to one per cell of the state. The barrier trails each cell at
# most once per choice point, but the tightenings around the fixpoint write at a new mark, so all their writes are
# trailed. A step applies at most two tightenings (a decision, or an alternative and then the objective bound), each of
# at most TIGHTENING_UTRAIL_ENTRY_NB entries.
STEP_TIGHTENING_NB = 2


class TreeSearchSolver(Solver):
    """
    The base class of the solvers that explore a search tree: BacktrackSolver and LcgSolver.

    It holds the parts that the two solvers share: the state, the trails, the choice points, the searches, the restarts,
    the optimization modes, the failure weights and the time accounting. A subclass gives only the compiled search loop
    (_run_search_loop).
    """

    def __init__(
        self,
        problem: Problem,
        searches: Sequence[Search] = SEARCHES_DEFAULT,
        log_level: str = LOG_LEVEL_INFO,
        weight_decay: float = 1.0,
        restart_policy: RestartPolicy = RESTART_POLICY_NEVER,
        last_conflict: bool = False,
        activity_decay: float = 1.0,
        neighborhood: RandomNeighborhood | None = None,
    ):
        """
        Initializes the solver.

        :param problem: the problem to be solved
        :type problem: Problem
        :param searches: an ordered sequence of searches defining a sequential search, each with its decision
                         variables, its variable and domain heuristics and their parameters; defaults to
                         SEARCHES_DEFAULT, one search that branches on every variable with the default heuristics of
                         Search. A search must choose each variable that the propagation does not bind: the solver
                         raises a ValueError at the first node where this is not true.
        :type searches: Sequence[Search]
        :param log_level: the log level,
                          defaults to INFO
        :type log_level: str
        :param weight_decay: in (0, 1], how much the failure weight of a propagator keeps of a failure after each
                             later failure; 1 counts all the failures the same (dom/wdeg), less than 1 prefers the
                             recent ones (AFC), defaults to 1
        :type weight_decay: float
        :param restart_policy: after how many failures each descent restarts from the root
                               (nucs.solvers.restart_policies), defaults to no restart. When enumerating, the restarts
                               stop at the first solution, so that no solution is found twice.
        :type restart_policy: RestartPolicy
        :param last_conflict: whether the search branches first on the variable of the last refuted decision, as long
                              as it is unbound (last-conflict reasoning), defaults to False
        :type last_conflict: bool
        :param activity_decay: in (0, 1], how much the activity of a variable keeps of a conflict after each later
                               conflict; only LcgSolver has conflicts that raise the activities, defaults to 1
        :type activity_decay: float
        :param neighborhood: the neighborhood of a Large Neighborhood Search (nucs.solvers.neighborhoods), which fixes
                             variables to their values in the best solution at each return to the root of an
                             optimization, defaults to None, a complete search. It needs restarts, and makes the search
                             incomplete.
        :type neighborhood: Optional[RandomNeighborhood]
        """
        super().__init__(problem, log_level)
        self.flat_searches = flatten_searches(searches, problem.domain_nb)
        self.flat_searches.check_params(problem.initial_domains)
        for description in self.flat_searches.searches_as_printable():
            logger.info(f"{type(self).__name__} uses {description}")
        logger.info(f"{type(self).__name__} uses {restart_policy}")
        if neighborhood is not None:
            logger.info(f"{type(self).__name__} uses {neighborhood}")
            if restart_policy == RESTART_POLICY_NEVER:
                logger.warning("A neighborhood without restarts acts only when a descent exhausts it")
        # the values are those of the best solution of the current optimization
        self.neighborhood = neighborhood
        self.neighborhood_values = np.zeros(0 if neighborhood is None else len(neighborhood.variables), dtype=np.int64)
        self.neighborhood_generator = None if neighborhood is None else neighborhood.generator()
        logger.info(f"{type(self).__name__} uses last-conflict: {'yes' if last_conflict else 'no'}")
        logger.info(f"{type(self).__name__} uses a weight decay of {weight_decay}")
        self.triggered_propagators = buckets_create(problem.propagator_nb)
        self.domain_buffer = allocate_domain_buffer(problem.offsets)
        (
            self.state,
            self.domains,
            self.entailed,
            self.utrail_headroom,
            self.utrail_log,
            self.utrail_top,
            self.utrail_indices,
            self.choicepoints,
            self.choicepoint_top,
        ) = allocate_search_arrays(problem)
        logger.info(f"The stack of choice points starts at {len(self.choicepoints)} rows and grows when it runs out")
        logger.info(f"The undo trail starts at {len(self.utrail_log)} entries and grows when it runs out")
        # the branch-and-bound bound, as BB_VARIABLE, BB_BOUND and BB_VALUE: the variable optimized, the side of
        # its domain to tighten, and the best value found so far. It is solver state, not choice-point state --
        # the bound holds for the whole remaining search, so backtrack re-applies it to each choice point it
        # resumes rather than it being written into them all when it is found, and nothing about it is trailed.
        # A return to the root applies it there too, with a mark of 0.
        # BB_VARIABLE stays -1 until the first solution of an optimization, which is how backtrack and
        # _tighten_objective_at_root know there is no bound to apply. In OPTIM_RESET, the root already holds the
        # bound, so backtrack finds it applied and changes nothing.
        self.bb = np.full(BB_WIDTH, -1, dtype=np.int32)
        # written by interrupt() and by the deadline of a search
        self.interrupter = Interrupter()
        self.restart_policy = restart_policy
        # each search draws the restart limit; _reset_to_root resets the other cells
        self.search_control = np.full(SEARCH_CONTROL_WIDTH, -1, dtype=np.int64)
        self.search_control[SEARCH_CONTROL_LAST_CONFLICT] = last_conflict
        self.search_control[SEARCH_CONTROL_LIVE_SEARCH_NB] = next(
            (idx for idx, h in enumerate(self.flat_searches.var_heuristics) if not VAR_HEURISTIC_IGNORES_BOUND[h]),
            len(self.flat_searches.var_heuristics),
        )
        self.decision_variables, self.live_lists = live_lists_create(
            self.flat_searches.decision_variables, self.flat_searches.decision_variables_offsets, problem.domain_nb
        )
        logger.debug("Initializing choice points")
        self._reset_to_root()
        logger.debug("Choice points initialized")
        logger.debug("Initializing statistics")
        self.statistics = statistics_init(get_algorithm_nb())
        logger.debug("Statistics initialized")
        # global, not trailed and not reset: what a solve learns serves the next one
        self.propagator_weights = weights_init(problem.propagator_nb, weight_decay)
        # global, not trailed and not reset; only the conflict analysis of LcgSolver changes it
        self.variable_activity = weights_init(problem.domain_nb, activity_decay, "activity decay")
        # the values of the last solution, for DOM_HEURISTIC_SAVED_VALUE; LcgSolver also saves a value when a backjump
        # or a restart unbinds the variable
        self.saved_values = np.full(problem.domain_nb, SAVED_VALUE_NONE, dtype=np.int64)
        # only the algorithms of the problem, so that the init cost depends on the problem; a placeholder without the
        # JIT
        self.compute_domains_addrs = addresses_from_functions(
            COMPUTE_DOMAINS_FCTS,
            SIGN_COMPUTE_DOMAINS,
            np.unique(self.problem.propagator_infos[:, INFO_ALGORITHM]),
            ALG_DUMMY,
        )
        self.var_heuristic_addrs = addresses_from_functions(
            [VAR_HEURISTIC_FCTS[h] for h in self.flat_searches.var_heuristics], SIGN_VAR_HEURISTIC
        )
        self.dom_heuristic_addrs = addresses_from_functions(
            [DOM_HEURISTIC_FCTS[h] for h in self.flat_searches.dom_heuristics], SIGN_DOM_HEURISTIC
        )
        logger.debug(f"{type(self).__name__} initialized")

    def solve(self, timeout: float | None = None) -> Iterator[NDArray]:
        logger.info(f"Solving and iterating over the solutions, {format_timeout(timeout)}")
        for solution in self._iterate_solutions(self._backtrack_after_solution, timeout):
            logger.debug("Found a solution")
            yield solution

    def _backtrack_after_solution(self, _solution: NDArray) -> bool:
        """
        Moves the enumeration on from a solution, and stops the restarts: a restart would find the same solutions again.

        :param _solution: the solution just found, unused here
        :type _solution: NDArray

        :return: whether the search can continue
        :rtype: bool
        """
        self.search_control[SEARCH_CONTROL_RESTART_LIMIT] = -1
        # after a refutation, a failure does not name a conflict variable
        self.search_control[SEARCH_CONTROL_DECISION_VARIABLE] = -1
        return self._backtrack()

    def optimize(self, variable: int, bound: int, mode: str, timeout: float | None = None) -> Iterator[NDArray]:
        logger.info(
            f"Optimizing and iterating over the solutions: {'minimizing' if bound == DOMAIN_MIN else 'maximizing'} "
            f"variable {variable} in {mode} mode, {format_timeout(timeout)}"
        )
        tightened_bound = DOMAIN_MAX if bound == DOMAIN_MIN else DOMAIN_MIN
        for solution in self._iterate_solutions(
            lambda found: self._advance_after_optimum(variable, found[variable], tightened_bound, mode),
            timeout,
        ):
            logger.info(f"Found a local optimum: {solution[variable]}")
            yield solution

    def _iterate_solutions(self, advance: Callable[[NDArray], bool], timeout: float | None) -> Iterator[NDArray]:
        """
        Iterates over the solutions; the caller gives how the search moves on from each one.

        An enumeration backtracks; an optimization tightens the objective and prunes the choice points or restarts from
        the root. The clock stops at each solution and starts again when the consumer gives control back, so the work of
        the consumer is not counted as solver time.

        :param advance: called with each solution once the consumer is done with it, returning whether the
                        search can continue
        :type advance: Callable[[NDArray], bool]
        :param timeout: the search budget in seconds, or None for an unbounded search
        :type timeout: Optional[float]

        :return: an iterator over the solutions
        :rtype: Iterator[NDArray]
        """
        self.interrupted = False
        disarm = self.interrupter.arm_deadline(timeout)
        try:
            t0 = time.perf_counter_ns()
            # no objective bound before the first solution; the solver can be used again after an optimization
            self.bb[BB_VARIABLE] = -1
            # each search draws its limits again, and each restart takes the next one
            self.restart_limits = self.restart_policy.limits()
            self.search_control[SEARCH_CONTROL_RESTART_LIMIT] = next(self.restart_limits)
            if self.neighborhood is not None:
                self.neighborhood_generator = self.neighborhood.generator()
            self._start_search()
            # a previous search can leave the root tightened or empty; the propagator weights stay
            self._reset_to_root()
            while (solution := self._next_solution()) is not None:
                self.statistics[STATS_IDX_SOLVER_ELAPSED_TIME] += time.perf_counter_ns() - t0
                yield solution
                t0 = time.perf_counter_ns()
                # no budget check here: the timer stops the next call of the search loop
                if not advance(solution):
                    break
            self.statistics[STATS_IDX_SOLVER_ELAPSED_TIME] += time.perf_counter_ns() - t0
        finally:
            # also when the consumer stops the iteration, so that the timer cannot stop a later search
            disarm()

    def _next_solution(self) -> NDArray | None:
        """
        Searches for the next solution, growing whichever caller-allocated array runs out and resuming.

        :return: the next solution if it exists or None
        :rtype: Optional[NDArray]

        :raises ValueError: if the search comes to a node with an unbound variable that no search chooses
        """
        while True:
            # the compiled search reads the cell at its first node
            self.interrupter.check_deadline()
            status = self._run_search_loop()
            if status == SOLVER_SOLUTION:
                solution = self.domains[:, DOMAIN_MIN].copy()  # a copy, which the search does not overwrite
                self.saved_values[:] = solution
                if self.neighborhood is not None:
                    self.neighborhood_values[:] = solution[self.neighborhood.variable_array]
                return solution
            if status == SOLVER_NO_SOLUTION:
                if self.neighborhood_fixed_nb == 0:
                    # a proof: the descent searched all the space under the objective bound
                    return None
                # an exhausted neighborhood proves nothing
                if not self._restart():
                    return None
                continue
            if status == SOLVER_UTRAIL_FULL:
                self.utrail_log = double_rows(self.utrail_log)
                logger.info(f"The undo trail grew to {len(self.utrail_log)} entries")
            elif status == SOLVER_CHOICEPOINTS_FULL:
                self._grow_choicepoints()
            elif status == SOLVER_RESTART:
                if not self._restart():
                    return None
            elif status == SOLVER_INTERRUPTED:
                # a cut search proves nothing
                self.interrupted = True
                if self.interrupter.cells[INTERRUPTION_EXTERNAL]:
                    logger.info("Interrupted, stopping the search")
                else:
                    logger.info("Timeout reached, stopping the search")
                return None
            elif status == SOLVER_NO_DECISION:
                raise ValueError(self.flat_searches.no_decision_message(self.domains))
            else:
                raise AssertionError(f"Unknown solver status {status}")

    def _restart(self) -> bool:
        """
        Restarts from the root: draws the failure limit of the next descent, resets to the root, applies the objective
        bound and fixes a new neighborhood.

        :return: false when the root cannot hold a better solution, which proves the best solution so far optimal
        :rtype: bool
        """
        logger.debug("Restarting")
        self.statistics[STATS_IDX_SOLVER_RESTART_NB] += 1
        self.search_control[SEARCH_CONTROL_RESTART_LIMIT] = next(self.restart_limits)
        self._reset_to_root()
        if not self._tighten_objective_at_root():
            # a proof: the root cannot hold a better solution
            return False
        self._fix_neighborhood()
        return True

    def _fix_neighborhood(self) -> None:
        """
        Draws a new neighborhood and fixes its variables (_apply_neighborhood), when the solver has a neighborhood and
        the optimization has a best solution.
        """
        if self.neighborhood is None or self.bb[BB_VARIABLE] < 0:
            return
        assert self.neighborhood_generator is not None
        positions = self.neighborhood.draw(self.neighborhood_generator)
        self._apply_neighborhood(self.neighborhood.variable_array[positions], self.neighborhood_values[positions])

    def _apply_neighborhood(self, variables: NDArray, values: NDArray) -> None:
        """
        Fixes the variables of a neighborhood at the root, which makes the search incomplete: a descent that exhausts
        the neighborhood proves nothing. A subclass that must not change the root fixes them in another way.

        :param variables: the variables to fix
        :type variables: NDArray
        :param values: the value of each variable in the best solution
        :type values: NDArray
        """
        self.neighborhood_fixed_nb = fix_at_root(
            self.state, self.utrail_log, self.utrail_top, self.utrail_indices, variables, values
        )
        logger.debug(f"The neighborhood fixes {self.neighborhood_fixed_nb} variables")
        if self.neighborhood_fixed_nb > 0:
            self._record_root()

    def _grow_choicepoints(self) -> None:
        """
        Doubles the stack of the choice points. A subclass that has an array with one cell per choice point grows it
        here.
        """
        self.choicepoints = double_rows(self.choicepoints)
        logger.info(f"The stack of choice points grew to a maximal height of {len(self.choicepoints)}")

    def _reset_to_root(self) -> None:
        """
        Resets the search to the root: the initial domains, no choice point, all the propagators in the queue, and the
        search control of the descent.

        The propagator weights stay.
        """
        self.search_control[SEARCH_CONTROL_FAILURE_NB] = 0
        self.search_control[SEARCH_CONTROL_CONFLICT_VARIABLE] = -1
        self.search_control[SEARCH_CONTROL_DECISION_VARIABLE] = -1
        # the live lists of the last descent leave out variables that are unbound again
        self.search_control[SEARCH_CONTROL_LEVEL] = 0
        self.search_control[SEARCH_CONTROL_LIVE_LIST_NB] = 0
        self.neighborhood_fixed_nb = 0
        choicepoint_init(
            self.state,
            self.entailed,
            self.utrail_top,
            self.utrail_indices,
            self.choicepoints,
            self.choicepoint_top,
            self.problem.initial_domains,
            self.problem.unbound_variable_nb,
            self.problem.offsets,
        )
        # the search can stop at a failure with propagators in the queue
        buckets_init(self.triggered_propagators, self.problem.propagator_infos[:, INFO_PRIORITY])
        self._record_root()

    def _tighten_objective_at_root(self) -> bool:
        """
        Applies the bound of the best solution so far at the root, when the objective is armed.

        The bound is written with a mark of 0, so only the next reset undoes it. Its events schedule nobody: all the
        propagators are in the queue.

        :return: false when the root cannot hold a better solution, which proves the best solution so far optimal
        :rtype: bool
        """
        variable = self.bb[BB_VARIABLE]
        if variable < 0:
            return True
        if (
            tighten_objective(
                self.state,
                self.utrail_log,
                self.utrail_top,
                self.utrail_indices,
                0,
                variable,
                self.bb[BB_VALUE],
                self.bb[BB_BOUND],
            )
            < 0
        ):
            return False
        self._record_root()
        return True

    def _start_search(self) -> None:
        """
        A hook that the solver calls at the start of each search, before it sets the root.

        A subclass forgets here what is valid only in one search. The default does nothing.
        """

    def _record_root(self) -> None:
        """
        A hook that the solver calls each time it sets the root, before any propagation.

        A subclass that keeps its own record of the bound changes builds it again here. The default does nothing.
        """

    @abstractmethod
    def _backtrack(self) -> bool:
        """
        Moves the search on from a solution, so that the next search loop does not find it again.

        :return: false when no solution is left; when true, the next search loop can also find that none is left
        :rtype: bool
        """
        ...

    @abstractmethod
    def _run_search_loop(self) -> int:
        """
        Runs the compiled search loop of the solver until it returns, by forwarding the solver state to it.

        :return: why the loop returned
        :rtype: int
        """
        ...

    def interrupt(self) -> None:
        """
        Stops the search at its next node, as if its budget ran out: the iteration ends and :attr:`interrupted` is set.
        All the later searches also stop.

        Safe from another thread or a signal handler: it only writes a cell that the compiled search reads, and the
        search loop releases the GIL.
        """
        self.interrupter.interrupt()

    def _advance_after_optimum(self, variable: int, value: int, bound: int, mode: str) -> bool:
        """
        Prepares the solver for the next better solution: resets to the initial domains (OPTIM_RESET) or prunes the
        choice points, then sets the objective bound again.

        :param variable: the variable being optimized
        :type variable: int
        :param value: the value of the variable in the local optimum just found
        :type value: int
        :param bound: the side of the variable's domain to tighten (DOMAIN_MAX when minimizing, DOMAIN_MIN when maximizing)
        :type bound: int
        :param mode: the optimization mode
        :type mode: str

        :return: whether the search can continue
        :rtype: bool
        """
        # OPTIM_RESET applies the bound at the root; OPTIM_PRUNE lets backtrack apply it to each choice point that the
        # search resumes
        self.bb[BB_VARIABLE] = variable
        self.bb[BB_BOUND] = bound
        self.bb[BB_VALUE] = value
        if mode == OPTIM_RESET:
            logger.debug("Resetting solver")
            self._reset_to_root()
            if not self._tighten_objective_at_root():
                return False
            self._fix_neighborhood()
            return True
        logger.debug("Pruning choice points")
        # after a refutation, a failure does not name a conflict variable
        self.search_control[SEARCH_CONTROL_DECISION_VARIABLE] = -1
        if self._backtrack():
            return True
        # no choice point is left: a proof, or the end of a neighborhood
        return self.neighborhood_fixed_nb > 0 and self._restart()

    def get_statistics_as_dictionary(self) -> dict[str, int]:
        """
        Returns the statistics as a dictionary.

        :return: a dictionary mapping statistic labels to values
        :rtype: Dict[str, int]
        """
        return statistics_as_dictionary(self.statistics, get_algorithm_names())


def allocate_search_arrays(
    problem: Problem,
) -> tuple[NDArray, NDArray, NDArray, int, NDArray, NDArray, NDArray, NDArray, NDArray]:
    """
    Lays out the backtrackable state of a problem and allocates the undo trail and the stack of choice points.

    :param problem: the problem, already initialized
    :type problem: Problem

    :return: the arrays of the search, in this order: all the backtrackable state; the domains, a (domain_nb, 2) view
             of its head; the entailment flags, a view of its middle; the undo trail entries that any one step of the
             search can need; the undo log of (cell index, old value) pairs; the undo trail size, as a one-cell array;
             the index of the last undo trail entry of each cell, -1 for none; the stack of choice points; the height of
             the stack, as a one-cell array
    :rtype: Tuple[NDArray, NDArray, NDArray, int, NDArray, NDArray, NDArray, NDArray, NDArray]
    """
    # all the backtrackable state in one flat int32 array, so that one undo log and one undo loop
    # restore every kind of it:
    #     [ 2 * domain_nb domain bounds | propagator_nb entailment flags | propagator state | the unbound count ]
    # domains is a (domain_nb, 2) view of its head and entailed a view of the middle -- the same
    # memory, addressed the way each reader wants it -- so the flat index of (variable, bound) is
    # (variable << 1) | bound, and that of propagator p is 2 * domain_nb + p. Restoring a domain
    # bound and reactivating an entailed propagator are then the same instruction. Propagator state
    # (problem.state_width cells, addressed per propagator by offsets[:, OFFSETS_STATE], see
    # Problem.init_propagator_arrays) sits between the entailment flags and the unbound count so that
    # unbound_index() -- len(state) - 1 -- stays independent of it; every state block in this stage
    # defaults its root value to 0 (np.zeros below), which is what every propagator using one expects.
    domain_nb = problem.domain_nb
    propagator_nb = problem.propagator_nb
    propagator_entailment_offset = 2 * domain_nb
    propagator_state_offset = propagator_entailment_offset + propagator_nb
    unbound_count_offset = propagator_state_offset + problem.state_width
    state = np.zeros(unbound_count_offset + 1, dtype=np.int32)
    domains = state[:propagator_entailment_offset].reshape(domain_nb, 2)
    entailed = state[propagator_entailment_offset:propagator_state_offset]
    # The barrier trails each trailable cell at most once per choice point, so a fixpoint needs at most this many
    # entries; the tightenings around it are counted on top. This is not len(state): the hint cells are never trailed,
    # and a wide alldifferent would waste memory for them.
    trailable_nb = propagator_state_offset + problem.state_trailed_width + 1
    utrail_headroom = trailable_nb + STEP_TIGHTENING_NB * TIGHTENING_UTRAIL_ENTRY_NB
    # A fixed floor that covers the 27 benchmark models with no growth, and a size from the model for the wide models.
    # The undo trail of these models runs at 2 to 12 times the headroom; the stack depth grows with domain_nb.
    utrail_log = np.empty((max(1 << 16, 16 * utrail_headroom), 2), dtype=np.int32)
    utrail_top = np.zeros((1,), dtype=np.int32)
    utrail_indices = np.full(len(state), -1, dtype=np.int32)
    choicepoints = np.zeros((stack_height(domain_nb), CHOICEPOINT_WIDTH), dtype=np.int32)
    choicepoint_top = np.ones((1,), dtype=np.uint32)
    return (
        state,
        domains,
        entailed,
        utrail_headroom,
        utrail_log,
        utrail_top,
        utrail_indices,
        choicepoints,
        choicepoint_top,
    )


def stack_height(domain_nb: int) -> int:
    """
    Returns the number of rows that the stack of choice points starts with (see allocate_search_arrays).

    :param domain_nb: the number of variables of the problem
    :type domain_nb: int

    :return: the number of rows of the stack of choice points
    :rtype: int
    """
    return max(1 << 13, 4 * domain_nb)


def double_rows(array: NDArray) -> NDArray:
    """
    Returns a copy of an array with twice its rows.

    The new rows are not initialized: the search writes each row before it reads it.

    :param array: the array, which keeps its type and the shape of its rows
    :type array: NDArray

    :return: the larger array
    :rtype: NDArray
    """
    grown = np.empty((2 * len(array), *array.shape[1:]), dtype=array.dtype)
    grown[: len(array)] = array
    return grown


def allocate_domain_buffer(offsets: NDArray) -> NDArray:
    """
    Allocates a scratch buffer for prop_domains, so that a propagator call does not allocate.

    Its size is the largest propagator arity, which can exceed domain_nb when a propagator has a variable twice.

    :param offsets: the CSR offsets delimiting each propagator's slice of propagator_variables
    :type offsets: NDArray

    :return: a scratch buffer sized to the maximal propagator arity
    :rtype: NDArray
    """
    max_arity = int(np.diff(offsets[:, OFFSETS_VARIABLE]).max(initial=0))
    return np.empty((max_arity, 2), dtype=np.int32)
