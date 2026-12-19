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
The solver of lazy clause generation (design/proposals/lcg.md) and its compiled search loop.
"""

import logging
from collections.abc import Sequence

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import BB_BOUND, BB_VALUE, BB_VARIABLE, DOMAIN_MAX, DOMAIN_MIN, EVENT_MASK_NONE, LOG_LEVEL_INFO
from nucs.numba_helper import DomainHeuristicFunctions, VariableHeuristicFunctions, addresses_from_functions
from nucs.problems.problem import INFO_ALGORITHM, PROBLEM_BOUND, PROBLEM_INCONSISTENT, PROBLEM_UNBOUND, Problem
from nucs.propagators.propagators import (
    ALG_DUMMY,
    EXPLAIN_FCTS,
    SIGN_EXPLAIN,
    get_algorithm_names,
    get_algorithm_nb,
)
from nucs.solvers.choicepoints import (
    CHOICEPOINT_ITRAIL_MARK,
    CHOICEPOINT_UTRAIL_MARK,
    strictly_better,
    tighten_objective,
)
from nucs.solvers.lcg.clause_store import (
    KEPT_CLAUSE_LBD,
    REDUCTION_FIRST,
    REDUCTION_INCREMENT,
    STORE_CLAUSE_NB,
    STORE_LIT_NB,
    STORE_REDUCTION_CONFLICT_NB,
    STORE_UNIT_NB,
    allocate_clause_store,
    apply_units,
    assert_literal,
    attach_clause,
    reduce_clause_store,
    store_clause,
    store_has_room,
    store_unit,
)
from nucs.solvers.lcg.conflict_analysis import (
    CLAUSE_LOG_ASSERTION_LEVEL,
    CLAUSE_LOG_LEVEL,
    CLAUSE_LOG_LIT_NB,
    CLAUSE_LOG_SOLUTION_NB,
    CLAUSE_LOG_START,
    CLAUSE_LOG_TOP_CLAUSE_NB,
    CLAUSE_LOG_TOP_LIT_NB,
    CONFLICT_CLAUSE,
    CONFLICT_DATA,
    CONFLICT_DECISIONS,
    CONFLICT_KIND,
    CONFLICT_LITERAL,
    CONFLICT_NONE,
    CONFLICT_POS,
    CONFLICT_PROPAGATOR,
    CONFLICT_WIDTH,
    allocate_analysis,
    allocate_clause_log,
    analyze_conflict,
    clause_log_add,
    set_conflict,
)
from nucs.solvers.lcg.decisions import (
    ASSUMPTION_VALUE,
    ASSUMPTION_VARIABLE,
    ASSUMPTION_WIDTH,
    ASSUMPTIONS_DECIDED,
    ASSUMPTIONS_FALSE,
    ASSUMPTIONS_ROOM,
    PENDING_LIT_VAR_SIDE,
    decide,
    decide_assumptions,
    decision_literal,
    take_pending_lit,
)
from nucs.solvers.lcg.explanations import (
    EXPLANATION_NOT_TRUE,
    EXPLANATIONS_VALID,
    check_explanations,
)
from nucs.solvers.lcg.implication_trail import (
    ITRAIL_VALID,
    ITRAIL_VAR_SIDE,
    REASON_DECISION,
    REASON_ROOT,
    allocate_itrail,
    itrail_check,
    itrail_pop,
    itrail_push_events,
    itrail_root,
)
from nucs.solvers.lcg.lcg_algorithm import (
    PROBLEM_ITRAIL_FULL,
    lcg_algorithm,
)
from nucs.solvers.lcg.literals import LIT_VALUE, LIT_VAR_SIDE, lit_negate
from nucs.solvers.neighborhoods import RandomNeighborhood
from nucs.solvers.propagation_steps import update_propagators
from nucs.solvers.restart_policies import RESTART_POLICY_NEVER, RestartPolicy
from nucs.solvers.search_steps import record_decision, record_failure, select_variable, stop_status
from nucs.solvers.searches import SEARCHES_DEFAULT, Search
from nucs.solvers.state import utrail_undo
from nucs.solvers.tree_search_solver import (
    SOLVER_RESTART,
    SOLVER_RUNNING,
    TreeSearchSolver,
    double_rows,
    get_solution,
)
from nucs.statistics import (
    STATS_IDX_SOLUTION_NB,
    STATS_IDX_SOLVER_BACKTRACK_NB,
    STATS_LCG_IDX_BACKJUMP_LEVEL_NB,
    STATS_LCG_IDX_CONFLICT_NB,
    STATS_LCG_IDX_DELETED_CLAUSE_NB,
    STATS_LCG_IDX_LEARNED_LBD_SUM,
    STATS_LCG_IDX_LEARNED_LIT_NB,
    STATS_LCG_IDX_REDUCTION_NB,
    lcg_statistics_as_dictionary,
    lcg_statistics_init,
)

logger = logging.getLogger(__name__)

# Why the search loop of LcgSolver returned, in addition to the SOLVER_* statuses. LcgSolver handles these itself.
SOLVER_ITRAIL_FULL = 5
SOLVER_ITRAIL_INVALID = 6  # debug mode: the implication trail does not agree with the state
SOLVER_EXPLANATION_INVALID = 7  # debug mode: an explanation is not proven correct
SOLVER_CLAUSES_FULL = 8  # the clause store, or the clause log, is full
SOLVER_NO_UIP = 9  # a nogood of the decisions has no UIP, see LEARN_NO_UIP
SOLVER_REDUCE_CLAUSES = 10  # the conflicts reached the limit of the next reduction

# What learn_and_backjump returns.
LEARN_DONE = 0
LEARN_NO_SOLUTION = 1  # the clause is empty or false at level 0: no solution is left
LEARN_ROOM = 2  # the store or the log is full: the conflict stays pending
LEARN_EXPLANATION_INVALID = 3  # debug mode: an explanation is wrong
LEARN_NO_UIP = 4  # a level has two decisions, which the search never does
LEARN_NEIGHBORHOOD_DONE = 5  # the conflict is at the level of the assumptions and has no UIP there

# The LBD of the clause of a conflict with no UIP at the level of the assumptions: its literals are on that level and
# below
NEIGHBORHOOD_CLAUSE_LBD = 2

NO_UIP_MESSAGE = "A nogood of the decisions has no UIP: a level of the implication trail has two decisions"

# the var_decay of MiniSat (design/proposals/lcg.md 7.0, step 19)
ACTIVITY_DECAY_DEFAULT = 0.95


class LcgSolver(TreeSearchSolver):
    """
    A solver that learns clauses from its failures (lazy clause generation).

    Its propagation is always bound consistency: the conflict analysis needs a reason for each bound change, and a
    custom consistency algorithm gives none.

    It records each bound change on the implication trail, and each decision is one literal on its own choice point. At
    each conflict, it learns a clause by the 1UIP analysis, adds it to the store, and jumps back to the assertion level
    of the clause, where the clause sets its literal. After a solution, the nogood of the solution is a conflict too. It
    finds the solutions and the optima of BacktrackSolver, with another tree and maybe another order. The debug mode
    keeps the learned clauses for the tests. See ARCHITECTURE.md ("The solve loop of LcgSolver") and
    design/proposals/lcg.md.

    With a neighborhood, the fixings are assumptions: decisions on one level before those of the heuristics, not facts
    of the root (see _apply_neighborhood). The learned clauses thus stay true in the next neighborhoods, and the empty
    clause still proves the optimum.
    """

    def __init__(
        self,
        problem: Problem,
        searches: Sequence[Search] = SEARCHES_DEFAULT,
        log_level: str = LOG_LEVEL_INFO,
        weight_decay: float = 1.0,
        restart_policy: RestartPolicy = RESTART_POLICY_NEVER,
        last_conflict: bool = False,
        activity_decay: float = ACTIVITY_DECAY_DEFAULT,
        debug: bool = False,
        neighborhood: RandomNeighborhood | None = None,
    ):
        """
        Initializes the solver.

        :param problem: the problem to be solved
        :type problem: Problem
        :param searches: an ordered sequence of searches defining a sequential search, as for BacktrackSolver
        :type searches: Sequence[Search]
        :param log_level: the log level,
                          defaults to INFO
        :type log_level: str
        :param weight_decay: in (0, 1], how much the failure weight of a propagator keeps of a failure after each
                             later failure, as for BacktrackSolver, defaults to 1
        :type weight_decay: float
        :param restart_policy: after how many failures each descent restarts from the root, as for BacktrackSolver,
                               defaults to no restart
        :type restart_policy: RestartPolicy
        :param last_conflict: whether the search branches first on the variable of the last refuted decision, as for
                              BacktrackSolver, defaults to False
        :type last_conflict: bool
        :param activity_decay: in (0, 1], how much the activity of a variable keeps of a conflict after each later
                               conflict (VAR_HEURISTIC_ACTIVITY reads the activities), defaults to
                               ACTIVITY_DECAY_DEFAULT
        :type activity_decay: float
        :param debug: whether the search replays the implication trail from the root at each node and compares the
                      result with the state, checks the explanation of each change that a propagator makes and of
                      each failure, and keeps the learned clauses; an AssertionError tells the first row that does not
                      agree, or the first explanation that is not proven correct. This is slow: it is for the tests.
                      Defaults to False
        :type debug: bool
        :param neighborhood: the neighborhood of a Large Neighborhood Search, as for BacktrackSolver, defaults to None.
                             Its fixings are assumptions, so an exhausted neighborhood restarts, and the empty clause
                             still proves the optimum.
        :type neighborhood: Optional[RandomNeighborhood]
        """
        # before TreeSearchSolver.__init__, which calls _record_root
        self.itrail, self.itrail_top, self.itrail_last = allocate_itrail(problem.domain_nb)
        # the fixings of the current neighborhood, and the level that holds them, 0 when there is none
        self.assumptions = np.zeros((0, ASSUMPTION_WIDTH), dtype=np.int32)
        self.assumption_level = np.zeros(1, dtype=np.int64)
        # the second literal of an interior EQ (see nucs.solvers.lcg.decisions)
        self.pending_lit = np.full(2, -1, dtype=np.int32)
        # and the first row whose watches the clause propagation did not visit
        (
            self.clause_lits,
            self.clause_start,
            self.clause_lbd,
            self.clause_used,
            self.bound_head,
            self.nodes,
            self.bound_start,
            self.watches,
            self.unit_lits,
            self.store_top,
            self.clause_head,
        ) = allocate_clause_store(problem.domain_nb)
        # it grows at each reduction
        self.reduction_interval = REDUCTION_FIRST
        # 1 when a unit clause is false at the root
        self.root_failed = np.zeros(1, dtype=np.int32)
        # a conflict waits only while the store grows
        self.pending_conflict = np.full(CONFLICT_WIDTH, CONFLICT_NONE, dtype=np.int64)
        # debug mode: the row of the first explanation that is not proven correct, and its verdict
        self.explanation_report = np.full(2, -1, dtype=np.int64)
        self.debug = debug
        super().__init__(
            problem, searches, log_level, weight_decay, restart_policy, last_conflict, activity_decay, neighborhood
        )
        logger.info(f"{type(self).__name__} uses an activity decay of {activity_decay}")
        # as compute_domains_addrs: only the algorithms of the problem, a placeholder without the JIT
        self.explain_addrs = addresses_from_functions(
            EXPLAIN_FCTS, SIGN_EXPLAIN, np.unique(self.problem.propagator_infos[:, INFO_ALGORITHM]), ALG_DUMMY
        )
        self.explanation, self.explanation_lits, self.marks, self.marked, self.learned = allocate_analysis(
            problem.domain_nb, len(self.domain_buffer)
        )
        # the stamps count the distinct levels of a clause (its LBD); they grow with the choice point stack
        self.lcg_statistics = lcg_statistics_init(get_algorithm_nb())
        self.level_stamps = np.zeros(len(self.choicepoints), dtype=np.int64)
        # only the debug mode logs the clauses
        self.clause_log, self.clause_log_info, self.clause_log_top = allocate_clause_log(problem.domain_nb, debug)
        logger.info(f"The implication trail starts at {len(self.itrail)} rows and grows when it runs out")
        logger.info(
            f"LcgSolver checks the implication trail and the explanations at each node: {'yes' if debug else 'no'}"
        )

    def _grow_clause_store(self) -> None:
        """
        Doubles each array of the clause store that is full, and in debug mode each array of the log.
        """
        if self.debug:
            # a clause has at most one literal for each bound
            if self.clause_log_top[CLAUSE_LOG_TOP_CLAUSE_NB] == len(self.clause_log_info):
                self.clause_log_info = double_rows(self.clause_log_info)
            if self.clause_log_top[CLAUSE_LOG_TOP_LIT_NB] + len(self.learned) > len(self.clause_log):
                self.clause_log = double_rows(self.clause_log)
        clause_nb = int(self.store_top[STORE_CLAUSE_NB])
        if self.store_top[STORE_LIT_NB] + len(self.learned) > len(self.clause_lits):
            self.clause_lits = double_rows(self.clause_lits)
            # there are never more nodes than literals
            self.nodes = double_rows(self.nodes)
        if clause_nb + 2 > len(self.clause_start):
            self.clause_start = double_rows(self.clause_start)
            self.clause_lbd = double_rows(self.clause_lbd)
            self.clause_used = double_rows(self.clause_used)
        if (clause_nb + 1) << 1 > len(self.watches):
            self.watches = double_rows(self.watches)
        if self.store_top[STORE_UNIT_NB] + 1 > len(self.unit_lits):
            self.unit_lits = double_rows(self.unit_lits)
        logger.info(f"The store of the learned clauses grew, at {clause_nb} clauses")

    def _reduce_clause_store(self) -> None:
        """
        Deletes half of the deletable clauses (see reduce_clause_store), and sets the limit of the next reduction: the
        interval grows by REDUCTION_INCREMENT conflicts each time, as in Glucose.
        """
        deleted_nb = reduce_clause_store(
            self.clause_lits,
            self.clause_start,
            self.clause_lbd,
            self.clause_used,
            self.bound_head,
            self.nodes,
            self.bound_start,
            self.watches,
            self.store_top,
            self.itrail,
            int(self.itrail_top[0]),
        )
        self.lcg_statistics[STATS_LCG_IDX_REDUCTION_NB] += 1
        self.lcg_statistics[STATS_LCG_IDX_DELETED_CLAUSE_NB] += deleted_nb
        self.reduction_interval += REDUCTION_INCREMENT
        self.store_top[STORE_REDUCTION_CONFLICT_NB] = (
            self.lcg_statistics[STATS_LCG_IDX_CONFLICT_NB] + self.reduction_interval
        )
        logger.debug(f"The reduction deleted {deleted_nb} clauses, {self.store_top[STORE_CLAUSE_NB]} are left")

    def _grow_choicepoints(self) -> None:
        """
        Doubles the stack of the choice points, and the level stamps with it.

        The new stamps are zero, so no cell holds a stamp that a later analysis gives.
        """
        super()._grow_choicepoints()
        self.level_stamps = np.zeros(len(self.choicepoints), dtype=np.int64)

    def get_statistics_as_dictionary(self) -> dict[str, int]:
        """
        Returns the statistics as a dictionary: those of TreeSearchSolver, then those of the learning.

        :return: a dictionary mapping statistic labels to values
        :rtype: Dict[str, int]
        """
        return super().get_statistics_as_dictionary() | lcg_statistics_as_dictionary(
            self.lcg_statistics, get_algorithm_names()
        )

    def learned_clauses(self) -> list[tuple[list[tuple[int, int]], int, int, int]]:
        """
        Returns the learned clauses, in the order of the failures. Only the debug mode keeps them.

        :return: for each clause, its literals as (var_side, value) pairs with the asserting literal first, the level of
                 the conflict, the assertion level (-1 when the clause does not assert a literal), and the number of
                 solutions that the search had found when it learned the clause
        :rtype: List[Tuple[List[Tuple[int, int]], int, int, int]]
        """
        clauses = []
        for info in self.clause_log_info[: self.clause_log_top[CLAUSE_LOG_TOP_CLAUSE_NB]].tolist():
            start = info[CLAUSE_LOG_START]
            literals = self.clause_log[start : start + info[CLAUSE_LOG_LIT_NB]].tolist()
            clauses.append(
                (
                    [(var_side, value) for var_side, value in literals],
                    info[CLAUSE_LOG_LEVEL],
                    info[CLAUSE_LOG_ASSERTION_LEVEL],
                    info[CLAUSE_LOG_SOLUTION_NB],
                )
            )
        return clauses

    def _start_search(self) -> None:
        """
        Empties the clause store, and the debug log, before a new search.

        A clause is valid only in the search that learned it: it can remove the solutions found before it, or those not
        better than the best one.
        """
        self.store_top.fill(0)
        self.reduction_interval = REDUCTION_FIRST
        self.store_top[STORE_REDUCTION_CONFLICT_NB] = (
            self.lcg_statistics[STATS_LCG_IDX_CONFLICT_NB] + self.reduction_interval
        )
        self.bound_head.fill(-1)
        self.bound_start.fill(0)
        self.clause_log_top.fill(0)
        self.pending_conflict[CONFLICT_KIND] = CONFLICT_NONE

    def _reset_to_root(self) -> None:
        """
        Resets the search to the root, as TreeSearchSolver does, with no assumption: the next neighborhood sets them.
        """
        self.assumptions = self.assumptions[:0]
        super()._reset_to_root()

    def _apply_neighborhood(self, variables: NDArray, values: NDArray) -> None:
        """
        Makes the fixings of a neighborhood the assumptions of the next descents.

        At level 0, before the decisions of the heuristics, the search loop fixes each variable of the assumptions that
        is not bound, all on one choice point (decide_assumptions). A fixing at the root would be a fact of level 0,
        and a clause learned from it would remove solutions of the next neighborhoods; a clause has instead the
        negation of each fixing that it uses. When an assumption is false, or a conflict at their level has no UIP,
        the neighborhood holds no better solution, and the search restarts. As fix_at_root does, a value out of the
        domain at the root is skipped.

        :param variables: the variables to fix
        :type variables: NDArray
        :param values: the value of each variable in the best solution
        :type values: NDArray
        """
        inside = (self.domains[variables, DOMAIN_MIN] <= values) & (values <= self.domains[variables, DOMAIN_MAX])
        assumptions = np.empty((int(inside.sum()), ASSUMPTION_WIDTH), dtype=np.int32)
        assumptions[:, ASSUMPTION_VARIABLE] = variables[inside]
        assumptions[:, ASSUMPTION_VALUE] = values[inside]
        self.assumptions = assumptions
        logger.debug(f"The neighborhood fixes {len(assumptions)} variables by assumptions")

    def _record_root(self) -> None:
        """
        Builds the implication trail again for the new root, with no pending literal, and applies the unit clauses there
        (design/proposals/lcg.md, 4.7).
        """
        self.pending_lit[PENDING_LIT_VAR_SIDE] = -1
        self.assumption_level[0] = 0
        # a pending conflict is about the implication trail that the root replaces
        self.pending_conflict[CONFLICT_KIND] = CONFLICT_NONE
        itrail_root(self.state, self.problem.initial_domains, self.itrail, self.itrail_top, self.itrail_last)
        self.clause_head[0] = 0
        unit_nb = int(self.store_top[STORE_UNIT_NB])
        while self.itrail_top[0] + unit_nb > len(self.itrail):
            self.itrail = double_rows(self.itrail)
        self.root_failed[0] = not apply_units(
            self.state,
            self.utrail_log,
            self.utrail_top,
            self.utrail_indices,
            0,
            self.unit_lits,
            unit_nb,
            self.itrail,
            self.itrail_top,
            self.itrail_last,
            0,
            self.triggered_propagators,
            self.entailed,
            self.problem.triggers,
            self.problem.triggers_offsets,
            self.problem.propagator_infos,
        )

    def _backtrack(self) -> bool:
        """
        Moves the search on from a solution: the search analyzes the nogood of the solution and jumps back
        (design/proposals/lcg.md, 4.7).

        With an armed objective, the nogood is the literal that its bound forbids; else it is the decisions on the path.

        :return: true iff the search can continue
        :rtype: bool
        """
        if self.bb[BB_VARIABLE] >= 0:
            var_side, value = objective_nogood(self.bb)
            set_conflict(self.pending_conflict, CONFLICT_LITERAL, var_side, value, self.itrail_top[0])
        else:
            set_conflict(self.pending_conflict, CONFLICT_DECISIONS, -1, 0, self.itrail_top[0])
        while True:
            status = learn_and_backjump(
                self.statistics,
                self.lcg_statistics,
                self.state,
                self.utrail_log,
                self.utrail_top,
                self.utrail_indices,
                self.choicepoints,
                self.choicepoint_top,
                self.entailed,
                self.triggered_propagators,
                self.problem.triggers,
                self.problem.triggers_offsets,
                self.problem.propagator_infos,
                self.problem.offsets,
                self.problem.propagator_variables,
                self.problem.propagator_parameters,
                self.problem.initial_domains,
                self.explain_addrs,
                self.bb,
                self.itrail,
                self.itrail_top,
                self.itrail_last,
                self.pending_lit,
                self.clause_lits,
                self.clause_start,
                self.clause_lbd,
                self.clause_used,
                self.bound_head,
                self.nodes,
                self.bound_start,
                self.watches,
                self.unit_lits,
                self.store_top,
                self.clause_head,
                self.domain_buffer,
                self.explanation,
                self.explanation_lits,
                self.marks,
                self.marked,
                self.learned,
                self.level_stamps,
                self.variable_activity,
                self.saved_values,
                self.debug,
                self.clause_log,
                self.clause_log_info,
                self.clause_log_top,
                self.explanation_report,
                self.pending_conflict,
                int(self.assumption_level[0]),
            )
            if status == LEARN_ROOM:
                self._grow_clause_store()
            elif status == LEARN_EXPLANATION_INVALID:
                raise AssertionError(f"The explanation of row {self.explanation_report[0]} is not true")
            elif status == LEARN_NO_UIP:
                raise AssertionError(NO_UIP_MESSAGE)
            elif status == LEARN_NEIGHBORHOOD_DONE:
                return self._restart()
            else:
                return status == LEARN_DONE

    def _run_search_loop(self) -> tuple[int, NDArray | None]:
        """
        Runs the compiled search loop until it returns.

        It grows the implication trail and the clause store (and the log in debug mode), reduces the store when the loop
        asks, and calls the loop again.

        :return: why the loop returned, and the solution when it found one
        :rtype: Tuple[int, Optional[NDArray]]
        """
        while True:
            status, solution = run_search_loop(
                self.statistics,
                self.lcg_statistics,
                self.problem.propagator_infos,
                self.problem.offsets,
                self.problem.propagator_variables,
                self.problem.propagator_parameters,
                self.problem.triggers,
                self.problem.triggers_offsets,
                self.state,
                self.domains,
                self.entailed,
                self.utrail_log,
                self.utrail_top,
                self.utrail_indices,
                self.choicepoints,
                self.choicepoint_top,
                self.triggered_propagators,
                self.flat_searches.decision_variables,
                self.flat_searches.decision_variables_offsets,
                self.var_heuristic_fcts,
                self.flat_searches.var_heuristic_params,
                self.flat_searches.var_heuristic_params_offsets,
                self.flat_searches.var_heuristic_params_shapes,
                self.dom_heuristic_fcts,
                self.flat_searches.dom_heuristic_params,
                self.flat_searches.dom_heuristic_params_offsets,
                self.flat_searches.dom_heuristic_params_shapes,
                self.compute_domains_addrs,
                self.domain_buffer,
                self.problem.algorithm_flags,
                self.bb,
                self.utrail_headroom,
                self.interrupter.cells,
                self.propagator_weights,
                self.variable_activity,
                self.saved_values,
                self.search_control,
                self.flat_searches.variable_searches,
                self.itrail,
                self.itrail_top,
                self.itrail_last,
                self.pending_lit,
                self.problem.initial_domains,
                self.debug,
                self.explain_addrs,
                self.explanation_report,
                self.explanation,
                self.explanation_lits,
                self.marks,
                self.marked,
                self.learned,
                self.level_stamps,
                self.clause_log,
                self.clause_log_info,
                self.clause_log_top,
                self.clause_lits,
                self.clause_start,
                self.clause_lbd,
                self.clause_used,
                self.bound_head,
                self.nodes,
                self.bound_start,
                self.watches,
                self.unit_lits,
                self.store_top,
                self.clause_head,
                self.root_failed,
                self.pending_conflict,
                self.assumptions,
                self.assumption_level,
            )
            if status == SOLVER_ITRAIL_FULL:
                self.itrail = double_rows(self.itrail)
                logger.info(f"The implication trail grew to {len(self.itrail)} rows")
            elif status == SOLVER_CLAUSES_FULL:
                self._grow_clause_store()
            elif status == SOLVER_REDUCE_CLAUSES:
                self._reduce_clause_store()
            elif status == SOLVER_NO_UIP:
                raise AssertionError(NO_UIP_MESSAGE)
            elif status == SOLVER_ITRAIL_INVALID:
                row = itrail_check(
                    self.state,
                    self.problem.initial_domains,
                    self.itrail,
                    self.itrail_top,
                    self.itrail_last,
                    self.choicepoints,
                    self.choicepoint_top[0],
                )
                raise AssertionError(
                    f"The implication trail does not agree with the state at row {row} of {self.itrail_top[0]}"
                )
            elif status == SOLVER_EXPLANATION_INVALID:
                row, verdict = (int(cell) for cell in self.explanation_report)
                what = (
                    f"the failure of propagator {self.pending_conflict[CONFLICT_DATA]}"
                    if row == self.itrail_top[0]
                    else f"row {row} of {self.itrail_top[0]}"
                )
                raise AssertionError(
                    f"The explanation of {what} has the verdict {verdict}"
                    " (EXPLANATION_* in nucs/solvers/lcg/explanations.py)"
                )
            else:
                return status, solution


@njit(cache=True, nogil=True)
def run_search_loop(
    statistics: NDArray,
    lcg_statistics: NDArray,
    propagator_infos: NDArray,
    offsets: NDArray,
    propagator_variables: NDArray,
    propagator_parameters: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    state: NDArray,
    domains: NDArray,
    entailed: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
    triggered_propagators: NDArray,
    decision_variables: NDArray,
    decision_variables_offsets: NDArray,
    var_heuristic_fcts: VariableHeuristicFunctions,
    var_heuristic_params: NDArray,
    var_heuristic_params_offsets: NDArray,
    var_heuristic_params_shapes: NDArray,
    dom_heuristic_fcts: DomainHeuristicFunctions,
    dom_heuristic_params: NDArray,
    dom_heuristic_params_offsets: NDArray,
    dom_heuristic_params_shapes: NDArray,
    compute_domains_addrs: NDArray,
    domain_buffer: NDArray,
    algorithm_flags: NDArray,
    bb: NDArray,
    utrail_headroom: int,
    interruption: NDArray,
    propagator_weights: NDArray,
    variable_activity: NDArray,
    saved_values: NDArray,
    search_control: NDArray,
    variable_searches: NDArray,
    itrail: NDArray,
    itrail_top: NDArray,
    itrail_last: NDArray,
    pending_lit: NDArray,
    initial_domains: NDArray,
    debug: bool,
    explain_addrs: NDArray,
    explanation_report: NDArray,
    explanation: NDArray,
    explanation_lits: NDArray,
    marks: NDArray,
    marked: NDArray,
    learned: NDArray,
    level_stamps: NDArray,
    clause_log: NDArray,
    clause_log_info: NDArray,
    clause_log_top: NDArray,
    clause_lits: NDArray,
    clause_start: NDArray,
    clause_lbd: NDArray,
    clause_used: NDArray,
    bound_head: NDArray,
    nodes: NDArray,
    bound_start: NDArray,
    watches: NDArray,
    unit_lits: NDArray,
    store_top: NDArray,
    clause_head: NDArray,
    root_failed: NDArray,
    pending_conflict: NDArray,
    assumptions: NDArray,
    assumption_level: NDArray,
) -> tuple[int, NDArray | None]:
    """
    The search loop of LcgSolver: searches for one solution, as the run_search_loop of BacktrackSolver.

    A copy of that loop with these changes (design/proposals/lcg.md, 7.0), and a debug mode:

    - it calls lcg_algorithm, which records the changes on the implication trail and propagates the clauses;
    - each decision is one literal on one choice point (decide); the second literal of an interior EQ waits in
      pending_lit and comes first at the next node if it is still open;
    - a decision writes the trail size on its choice point (CHOICEPOINT_ITRAIL_MARK) and adds a REASON_DECISION row;
    - a conflict (a failure, or a dead end with no variable to branch on) becomes the pending conflict, and
      learn_and_backjump learns a clause, jumps back and asserts it. The empty clause ends the search; a clause with no
      room in the store stays pending, and the loop returns for the store to grow;
    - at level 0, the assumptions of a neighborhood come before the other decisions, all on one choice point, and do
      not count as choices; a false assumption, or a conflict with no UIP at their level, ends the neighborhood with
      SOLVER_RESTART.

    STATS_IDX_SOLVER_CHOICE_NB counts the decision literals, so an interior EQ can count two choices.

    It returns early when an array that it cannot grow is full: the caller grows it and calls again with no loss. The
    queue must hold the propagators to run: the callers call buckets_init first, and learn_and_backjump schedules the
    propagators of what it asserts between calls.

    :param statistics: a Numpy array of statistics
    :type statistics: NDArray
    :param lcg_statistics: the statistics array of the learning, see STATS_LCG_*
    :type lcg_statistics: NDArray
    :param propagator_infos: the algorithm, the queue bucket and the copies flag of each propagator, in the INFO_*
                             columns
    :type propagator_infos: NDArray
    :param offsets: the CSR offsets delimiting each propagator's slice of propagator_variables
                    and propagator_parameters
    :type offsets: NDArray
    :param propagator_variables: the variables by propagators
    :type propagator_variables: NDArray
    :param propagator_parameters: the parameters by propagators
    :type propagator_parameters: NDArray
    :param triggers: a Numpy array of event masks indexed by variables and propagators
    :type triggers: NDArray
    :param triggers_offsets: the CSR offsets delimiting each (variable, event) slice of triggers
    :type triggers_offsets: NDArray
    :param state: all the backtrackable state: the domain bounds followed by the unbound-variable count
    :type state: NDArray
    :param domains: the current domains, a (domain_nb, 2) view of the head of state
    :type domains: NDArray
    :param entailed: whether each propagator is entailed, a view of state
    :type entailed: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param choicepoints: the per-choice-point metadata
    :type choicepoints: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    :param triggered_propagators: the Numpy array of triggered propagators
    :type triggered_propagators: NDArray
    :param decision_variables: the concatenation of the per-search decision variable arrays
    :type decision_variables: NDArray
    :param decision_variables_offsets: the CSR offsets delimiting each search's slice of decision_variables
    :type decision_variables_offsets: NDArray
    :param var_heuristic_fcts: the typed list of variable heuristic functions, one per search
    :type var_heuristic_fcts: VariableHeuristicFunctions
    :param var_heuristic_params: the flattened concatenation of the per-search variable heuristic parameter arrays
    :type var_heuristic_params: NDArray
    :param var_heuristic_params_offsets: the CSR offsets delimiting each search's slice of var_heuristic_params
    :type var_heuristic_params_offsets: NDArray
    :param var_heuristic_params_shapes: the 2d shape of each search's variable heuristic parameter array
    :type var_heuristic_params_shapes: NDArray
    :param dom_heuristic_fcts: the typed list of domain heuristic functions, one per search
    :type dom_heuristic_fcts: DomainHeuristicFunctions
    :param dom_heuristic_params: the flattened concatenation of the per-search domain heuristic parameter arrays
    :type dom_heuristic_params: NDArray
    :param dom_heuristic_params_offsets: the CSR offsets delimiting each search's slice of dom_heuristic_params
    :type dom_heuristic_params_offsets: NDArray
    :param dom_heuristic_params_shapes: the 2d shape of each search's domain heuristic parameter array
    :type dom_heuristic_params_shapes: NDArray
    :param compute_domains_addrs: the compiled compute_domains address of each algorithm, resolved once at solver init
    :type compute_domains_addrs: NDArray
    :param domain_buffer: a scratch buffer for prop_domains,
                          sized to max propagator arity, allocated once at solver init
    :type domain_buffer: NDArray
    :param algorithm_flags: the PROP_FLAG_* properties of each algorithm, packed into one word and indexed by
                          algorithm rather than by propagator
    :type algorithm_flags: NDArray
    :param bb: the branch-and-bound bound as a Numpy array of variable, bound and value,
               whose variable is -1 when not optimizing
    :type bb: NDArray
    :param utrail_headroom: the undo trail entries any one node of the search can need
    :type utrail_headroom: int
    :param interruption: the two flags of an Interrupter, one of them set once the search is asked to stop
    :type interruption: NDArray
    :param propagator_weights: the failure weight of each propagator, followed by the increment and its growth
                               (see nucs.solvers.weights)
    :type propagator_weights: NDArray
    :param variable_activity: the activity of each variable, followed by the increment and its growth (see
                              nucs.solvers.weights); only the conflict analysis of LcgSolver raises it
    :type variable_activity: NDArray
    :param saved_values: the saved value of each variable, SAVED_VALUE_NONE when there is none
    :type saved_values: NDArray
    :param search_control: the state of the restarts and of last-conflict, see SEARCH_CONTROL_*
    :type search_control: NDArray
    :param variable_searches: the search that owns each variable, -1 for a variable no search branches on
    :type variable_searches: NDArray
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_top: the number of rows in use, as a one-cell array
    :type itrail_top: NDArray
    :param itrail_last: the last row of each bound, -1 when the bound has its root value
    :type itrail_last: NDArray
    :param pending_lit: the second literal of an interior EQ, see PENDING_LIT_*
    :type pending_lit: NDArray
    :param initial_domains: the domains of the problem before any propagation, for the debug check
    :type initial_domains: NDArray
    :param debug: whether to replay the implication trail and compare it with the state at each node, and to check
                  the explanation of each row that the propagation writes and of each failure
    :type debug: bool
    :param explain_addrs: the compiled explain address of each algorithm, for the debug mode
    :type explain_addrs: NDArray
    :param explanation_report: a two-cell array that gets, in debug mode, the row of the first explanation that is
                               not proven correct (the number of rows in use for a failure) and its verdict
    :type explanation_report: NDArray
    :param explanation: a scratch buffer of the conflict analysis, for the explanations
    :type explanation: NDArray
    :param explanation_lits: a scratch buffer of the conflict analysis, for the literals of the explanations
    :type explanation_lits: NDArray
    :param marks: the marks of the conflict analysis, see MARK_*
    :type marks: NDArray
    :param marked: a scratch buffer of the conflict analysis, for the stack of the marked bounds
    :type marked: NDArray
    :param learned: a buffer that gets the clause that the conflict analysis learns
    :type learned: NDArray
    :param level_stamps: one cell for each choice point, for the LBD of the learned clauses
    :type level_stamps: NDArray
    :param clause_log: the literals of the learned clauses that the debug mode logs
    :type clause_log: NDArray
    :param clause_log_info: one row for each logged clause, see CLAUSE_LOG_*
    :type clause_log_info: NDArray
    :param clause_log_top: the number of clauses and the number of literals in the log, see CLAUSE_LOG_TOP_*
    :type clause_log_top: NDArray
    :param clause_lits: the literals of the learned clauses, see nucs.solvers.lcg.clause_store
    :type clause_lits: NDArray
    :param clause_start: the first literal of each learned clause
    :type clause_start: NDArray
    :param clause_lbd: the LBD of each learned clause
    :type clause_lbd: NDArray
    :param clause_used: 1 for each clause that set a literal or failed since the last reduction, else 0
    :type clause_used: NDArray
    :param bound_head: the first node of each bound, -1 when the bound has none
    :type bound_head: NDArray
    :param nodes: the nodes of the watched values, in the NODE_* columns
    :type nodes: NDArray
    :param bound_start: the first node of each bound among the nodes of the last rebuild
    :type bound_start: NDArray
    :param watches: the next watch of each watch of the learned clauses, -1 at the end of the list of a node
    :type watches: NDArray
    :param unit_lits: the learned clauses with one literal
    :type unit_lits: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes of the store, and the
                      conflicts of the next reduction, see STORE_*
    :type store_top: NDArray
    :param clause_head: the first row of the implication trail whose watches the clause propagation has not visited
                        yet, as a one-cell array
    :type clause_head: NDArray
    :param root_failed: 1 when a unit clause is false at the root, as a one-cell array
    :type root_failed: NDArray
    :param pending_conflict: the conflict to analyze, see CONFLICT_*: lcg_algorithm writes the conflict of a failure.
                             A conflict waits across a return while the store grows; it also stays after a return
                             of a debug check, which stops the search, and _record_root clears it
    :type pending_conflict: NDArray
    :param assumptions: the fixings of the neighborhood, in the ASSUMPTION_* columns, decided at level 0 before the
                        decisions of the heuristics; empty with no neighborhood
    :type assumptions: NDArray
    :param assumption_level: the level of the assumptions, 0 when no level holds them, as a one-cell array
    :type assumption_level: NDArray

    :return: why the loop returned, and the solution when it found one
    :rtype: Tuple[int, Optional[NDArray]]
    """
    max_choicepoint = len(choicepoints) - 2  # a decision pushes one choice point and marks a second
    if root_failed[0]:
        return SOLVER_RUNNING, None
    while True:
        # the store had no room for the clause of this conflict, and it has grown since
        if pending_conflict[CONFLICT_KIND] != CONFLICT_NONE:
            status = learn_and_backjump(
                statistics,
                lcg_statistics,
                state,
                utrail_log,
                utrail_top,
                utrail_indices,
                choicepoints,
                choicepoint_top,
                entailed,
                triggered_propagators,
                triggers,
                triggers_offsets,
                propagator_infos,
                offsets,
                propagator_variables,
                propagator_parameters,
                initial_domains,
                explain_addrs,
                bb,
                itrail,
                itrail_top,
                itrail_last,
                pending_lit,
                clause_lits,
                clause_start,
                clause_lbd,
                clause_used,
                bound_head,
                nodes,
                bound_start,
                watches,
                unit_lits,
                store_top,
                clause_head,
                domain_buffer,
                explanation,
                explanation_lits,
                marks,
                marked,
                learned,
                level_stamps,
                variable_activity,
                saved_values,
                debug,
                clause_log,
                clause_log_info,
                clause_log_top,
                explanation_report,
                pending_conflict,
                assumption_level[0],
            )
            if status == LEARN_ROOM:
                return SOLVER_CLAUSES_FULL, None
            if status == LEARN_NEIGHBORHOOD_DONE:
                return restart_status(state, itrail, itrail_top, choicepoints, choicepoint_top, saved_values)
            if status == LEARN_NO_SOLUTION:
                return SOLVER_RUNNING, None
            if status == LEARN_EXPLANATION_INVALID:
                return SOLVER_EXPLANATION_INVALID, None
            if status == LEARN_NO_UIP:
                return SOLVER_NO_UIP, None
        # between two conflicts, no pending conflict names a clause, so the reduction can renumber them
        if lcg_statistics[STATS_LCG_IDX_CONFLICT_NB] >= store_top[STORE_REDUCTION_CONFLICT_NB]:
            return SOLVER_REDUCE_CLAUSES, None
        status = stop_status(
            interruption, search_control, utrail_log, utrail_top, utrail_headroom, choicepoint_top, max_choicepoint
        )
        if status != SOLVER_RUNNING:
            if status == SOLVER_RESTART:
                return restart_status(state, itrail, itrail_top, choicepoints, choicepoint_top, saved_values)
            return status, None
        # lcg_algorithm makes sure that the rows of each call and of the next step fit
        if debug and not is_itrail_valid(
            state, initial_domains, itrail, itrail_top, itrail_last, choicepoints, choicepoint_top
        ):
            return SOLVER_ITRAIL_INVALID, None
        first_row = itrail_top[0]
        problem_status = lcg_algorithm(
            statistics,
            propagator_weights,
            algorithm_flags,
            propagator_infos,
            offsets,
            propagator_variables,
            propagator_parameters,
            triggers,
            triggers_offsets,
            state,
            domains,
            entailed,
            utrail_log,
            utrail_top,
            utrail_indices,
            choicepoints,
            choicepoint_top,
            triggered_propagators,
            compute_domains_addrs,
            domain_buffer,
            itrail,
            itrail_top,
            itrail_last,
            pending_conflict,
            clause_lits,
            clause_start,
            clause_used,
            bound_head,
            nodes,
            bound_start,
            watches,
            store_top,
            clause_head,
        )
        # check the rows now: the next call checks only its own rows
        if debug:
            row, verdict = check_explanations(
                compute_domains_addrs,
                explain_addrs,
                propagator_infos,
                offsets,
                propagator_variables,
                propagator_parameters,
                initial_domains,
                itrail,
                itrail_top,
                itrail_last,
                first_row,
                pending_conflict[CONFLICT_DATA] if pending_conflict[CONFLICT_KIND] == CONFLICT_PROPAGATOR else -1,
                pending_conflict[CONFLICT_POS],
                domain_buffer,
                explanation,
                explanation_lits,
            )
            if row != EXPLANATIONS_VALID:
                explanation_report[0] = row
                explanation_report[1] = verdict
                return SOLVER_EXPLANATION_INVALID, None
        if problem_status == PROBLEM_ITRAIL_FULL:
            return SOLVER_ITRAIL_FULL, None
        if debug and not is_itrail_valid(
            state, initial_domains, itrail, itrail_top, itrail_last, choicepoints, choicepoint_top
        ):
            return SOLVER_ITRAIL_INVALID, None
        if problem_status == PROBLEM_BOUND:
            statistics[STATS_IDX_SOLUTION_NB] += 1
            return SOLVER_RUNNING, get_solution(domains)
        # -1 when there is no variable to branch on; var_side is the bound of the pending literal of an interior EQ, -1
        # when the heuristics choose
        search_idx = 0
        variable = -1
        var_side = -1
        value = 0
        if problem_status == PROBLEM_UNBOUND and choicepoint_top[0] == 0 and len(assumptions) > 0:
            assumption_level[0] = 0
            assumption_status = decide_assumptions(
                state,
                utrail_log,
                utrail_top,
                utrail_indices,
                choicepoints,
                choicepoint_top,
                itrail,
                itrail_top,
                itrail_last,
                triggered_propagators,
                entailed,
                triggers,
                triggers_offsets,
                propagator_infos,
                assumptions,
            )
            if assumption_status == ASSUMPTIONS_DECIDED:
                assumption_level[0] = choicepoint_top[0]
                continue
            if assumption_status == ASSUMPTIONS_FALSE:
                # the clauses refute the neighborhood at level 0
                return SOLVER_RESTART, None
            if assumption_status == ASSUMPTIONS_ROOM:
                return SOLVER_ITRAIL_FULL, None
        if problem_status == PROBLEM_UNBOUND:
            var_side, value = take_pending_lit(state, pending_lit)
            if var_side >= 0:
                variable = var_side >> 1
            else:
                search_idx, variable = select_variable(
                    domains,
                    entailed,
                    offsets,
                    propagator_variables,
                    triggers,
                    triggers_offsets,
                    propagator_weights,
                    variable_activity,
                    search_control,
                    variable_searches,
                    decision_variables,
                    decision_variables_offsets,
                    var_heuristic_fcts,
                    var_heuristic_params,
                    var_heuristic_params_offsets,
                    var_heuristic_params_shapes,
                )
        # the problem is inconsistent, or no search can take an unbound variable: a conflict
        if variable == -1:
            record_failure(search_control)
            # lcg_algorithm wrote the conflict
            if problem_status != PROBLEM_INCONSISTENT:
                set_conflict(pending_conflict, CONFLICT_DECISIONS, -1, 0, itrail_top[0])
            continue
        if var_side < 0:
            # decision_literal gives the literal to apply now, and puts the second literal of an interior EQ in
            # pending_lit
            kind, split_value = dom_heuristic_fcts[search_idx](
                domains,
                variable,
                saved_values,
                dom_heuristic_params[
                    dom_heuristic_params_offsets[search_idx] : dom_heuristic_params_offsets[search_idx + 1]
                ].reshape(dom_heuristic_params_shapes[search_idx, 0], dom_heuristic_params_shapes[search_idx, 1]),
            )
            var_side, value = decision_literal(
                domains[variable, DOMAIN_MIN], domains[variable, DOMAIN_MAX], variable, kind, split_value, pending_lit
            )
        level = choicepoint_top[0]
        events = decide(state, utrail_log, utrail_top, utrail_indices, choicepoints, choicepoint_top, var_side, value)
        choicepoint = choicepoint_top[0]
        # a backjump to this level restores to this row; the decision row is at the new choice point
        itrail_sz = itrail_top[0]
        choicepoints[level, CHOICEPOINT_ITRAIL_MARK] = itrail_sz
        itrail_top[0] = itrail_push_events(
            itrail, itrail_last, itrail_sz, state, variable, events, choicepoint, REASON_DECISION, -1, -1, -1
        )
        update_propagators(
            triggered_propagators, entailed, triggers, triggers_offsets, propagator_infos, variable, events, -1
        )
        record_decision(statistics, search_control, variable, choicepoint)


@njit(cache=True, inline="always")
def is_itrail_valid(
    state: NDArray,
    initial_domains: NDArray,
    itrail: NDArray,
    itrail_top: NDArray,
    itrail_last: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
) -> bool:
    """
    Returns whether the implication trail agrees with the state, at the current choice point: the debug check.

    :param state: all the backtrackable state
    :type state: NDArray
    :param initial_domains: the domains of the problem before any propagation
    :type initial_domains: NDArray
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_top: the number of rows in use, as a one-cell array
    :type itrail_top: NDArray
    :param itrail_last: the last row of each bound, -1 when the bound has its root value
    :type itrail_last: NDArray
    :param choicepoints: the per-choice-point metadata
    :type choicepoints: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray

    :return: true iff the implication trail agrees with the state
    :rtype: bool
    """
    return (
        itrail_check(state, initial_domains, itrail, itrail_top, itrail_last, choicepoints, choicepoint_top[0])
        == ITRAIL_VALID
    )


@njit(cache=True, inline="always")
def objective_nogood(bb: NDArray) -> tuple[int, int]:
    """
    Returns the literal that the objective bound forbids: [obj >= best] when minimizing, [obj <= best] when maximizing.

    :param bb: the branch-and-bound bound as a Numpy array of variable, bound and value
    :type bb: NDArray

    :return: the bound and the value of the literal
    :rtype: Tuple[int, int]
    """
    bound = bb[BB_BOUND]
    return lit_negate((bb[BB_VARIABLE] << 1) | bound, strictly_better(bb[BB_VALUE], bound))


@njit(cache=True, inline="always")
def backjump(
    statistics: NDArray,
    state: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
    itrail: NDArray,
    itrail_top: NDArray,
    itrail_last: NDArray,
    pending_lit: NDArray,
    clause_head: NDArray,
    saved_values: NDArray,
    level: int,
) -> None:
    """
    Goes back to the end of a level, before the decision of the next level (design/proposals/lcg.md, 4.6).

    The undo trail and the implication trail go back to the two marks of the choice point, and the head of the clause
    propagation comes down with them. The pending literal of an interior EQ is dropped.

    :param statistics: the statistics array
    :type statistics: NDArray
    :param state: all the backtrackable state
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param choicepoints: the per-choice-point metadata
    :type choicepoints: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_top: the number of rows in use, as a one-cell array
    :type itrail_top: NDArray
    :param itrail_last: the last row of each bound, -1 when the bound has its root value
    :type itrail_last: NDArray
    :param pending_lit: the second literal of an interior EQ, see PENDING_LIT_*
    :type pending_lit: NDArray
    :param clause_head: the first row of the implication trail whose watches the clause propagation has not visited
                        yet, as a one-cell array
    :type clause_head: NDArray
    :param saved_values: the saved value of each variable; the backjump saves the value of each variable that it
                         unbinds
    :type saved_values: NDArray
    :param level: the level to go back to, below the current one
    :type level: int
    """
    save_bound_values(state, itrail, itrail_top, choicepoints[level, CHOICEPOINT_ITRAIL_MARK], saved_values)
    pending_lit[PENDING_LIT_VAR_SIDE] = -1
    statistics[STATS_IDX_SOLVER_BACKTRACK_NB] += 1
    choicepoint_top[0] = level
    utrail_undo(state, utrail_log, utrail_indices, utrail_top, choicepoints[level, CHOICEPOINT_UTRAIL_MARK])
    itrail_pop(itrail, itrail_top, itrail_last, choicepoints[level, CHOICEPOINT_ITRAIL_MARK])
    clause_head[0] = min(clause_head[0], itrail_top[0])


@njit(cache=True, inline="always")
def save_bound_values(
    state: NDArray, itrail: NDArray, itrail_top: NDArray, itrail_mark: int, saved_values: NDArray
) -> None:
    """
    Saves the value of each bound variable that has a row above a mark, before a backjump or a restart unbinds it: phase
    saving (design/proposals/lcg.md, 6.2).

    A variable with no row above the mark keeps its domain and its saved value.

    :param state: all the backtrackable state
    :type state: NDArray
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_top: the number of rows in use, as a one-cell array
    :type itrail_top: NDArray
    :param itrail_mark: the first row that the backjump or the restart removes
    :type itrail_mark: int
    :param saved_values: the saved value of each variable
    :type saved_values: NDArray
    """
    for row in range(itrail_mark, itrail_top[0]):
        variable = itrail[row, ITRAIL_VAR_SIDE] >> 1
        value = state[(variable << 1) | DOMAIN_MIN]
        if value == state[(variable << 1) | DOMAIN_MAX]:
            saved_values[variable] = value


@njit(cache=True, inline="always")
def restart_status(
    state: NDArray,
    itrail: NDArray,
    itrail_top: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
    saved_values: NDArray,
) -> tuple[int, NDArray | None]:
    """
    Saves the values that a restart unbinds, and returns the status of a restart.

    The restart goes back to the root in Python, with no backjump, so the values are saved here.

    :param state: all the backtrackable state
    :type state: NDArray
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_top: the number of rows in use, as a one-cell array
    :type itrail_top: NDArray
    :param choicepoints: the per-choice-point metadata
    :type choicepoints: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    :param saved_values: the saved value of each variable
    :type saved_values: NDArray

    :return: SOLVER_RESTART and no solution
    :rtype: Tuple[int, Optional[NDArray]]
    """
    if choicepoint_top[0] > 0:
        save_bound_values(state, itrail, itrail_top, choicepoints[0, CHOICEPOINT_ITRAIL_MARK], saved_values)
    return SOLVER_RESTART, None


@njit(cache=True)
def learn_and_backjump(
    statistics: NDArray,
    lcg_statistics: NDArray,
    state: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
    entailed: NDArray,
    triggered_propagators: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_infos: NDArray,
    offsets: NDArray,
    propagator_variables: NDArray,
    propagator_parameters: NDArray,
    initial_domains: NDArray,
    explain_addrs: NDArray,
    bb: NDArray,
    itrail: NDArray,
    itrail_top: NDArray,
    itrail_last: NDArray,
    pending_lit: NDArray,
    clause_lits: NDArray,
    clause_start: NDArray,
    clause_lbd: NDArray,
    clause_used: NDArray,
    bound_head: NDArray,
    nodes: NDArray,
    bound_start: NDArray,
    watches: NDArray,
    unit_lits: NDArray,
    store_top: NDArray,
    clause_head: NDArray,
    domain_buffer: NDArray,
    explanation: NDArray,
    explanation_lits: NDArray,
    marks: NDArray,
    marked: NDArray,
    learned: NDArray,
    level_stamps: NDArray,
    variable_activity: NDArray,
    saved_values: NDArray,
    debug: bool,
    clause_log: NDArray,
    clause_log_info: NDArray,
    clause_log_top: NDArray,
    explanation_report: NDArray,
    pending_conflict: NDArray,
    assumption_level: int,
) -> int:
    """
    Learns a clause from the pending conflict, jumps back to its assertion level, and sets its asserting literal there
    (design/proposals/lcg.md, 4.5 to 4.7).

    A unit clause asserts at level 0 with REASON_ROOT; a longer clause gets its watches and asserts with REASON_CLAUSE.
    Then the objective bound is applied again, with REASON_ROOT. A clause or a bound that fails at the assertion level
    is a new conflict, which the loop analyzes.

    An analysis that meets a wrong explanation gives no clause: the debug mode stops; else the conflict becomes the
    nogood of the decisions, which is always valid.

    When the store or the log is full, the conflict stays pending, and the caller grows the store and calls again.

    :param statistics: a Numpy array of statistics
    :type statistics: NDArray
    :param lcg_statistics: the statistics array of the learning, see STATS_LCG_*
    :type lcg_statistics: NDArray
    :param state: all the backtrackable state: the domain bounds followed by the unbound-variable count
    :type state: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_indices: the index of the last undo trail entry per positionally guarded cell
    :type utrail_indices: NDArray
    :param choicepoints: the per-choice-point metadata
    :type choicepoints: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    :param entailed: whether each propagator is entailed, a view of state
    :type entailed: NDArray
    :param triggered_propagators: the Numpy array of triggered propagators
    :type triggered_propagators: NDArray
    :param triggers: a Numpy array of event masks indexed by variables and propagators
    :type triggers: NDArray
    :param triggers_offsets: the CSR offsets delimiting each (variable, event) slice of triggers
    :type triggers_offsets: NDArray
    :param propagator_infos: the algorithm, the queue bucket and the copies flag of each propagator, in the INFO_*
                             columns
    :type propagator_infos: NDArray
    :param offsets: the CSR offsets delimiting each propagator's slice of propagator_variables
                    and propagator_parameters
    :type offsets: NDArray
    :param propagator_variables: the variables by propagators
    :type propagator_variables: NDArray
    :param propagator_parameters: the parameters by propagators
    :type propagator_parameters: NDArray
    :param initial_domains: the domains of the problem before any propagation, for the debug check
    :type initial_domains: NDArray
    :param explain_addrs: the compiled explain address of each algorithm, for the debug mode
    :type explain_addrs: NDArray
    :param bb: the branch-and-bound bound as a Numpy array of variable, bound and value,
               whose variable is -1 when not optimizing
    :type bb: NDArray
    :param itrail: the implication trail
    :type itrail: NDArray
    :param itrail_top: the number of rows in use, as a one-cell array
    :type itrail_top: NDArray
    :param itrail_last: the last row of each bound, -1 when the bound has its root value
    :type itrail_last: NDArray
    :param pending_lit: the second literal of an interior EQ, see PENDING_LIT_*
    :type pending_lit: NDArray
    :param clause_lits: the literals of the learned clauses, see nucs.solvers.lcg.clause_store
    :type clause_lits: NDArray
    :param clause_start: the first literal of each learned clause
    :type clause_start: NDArray
    :param clause_lbd: the LBD of each learned clause
    :type clause_lbd: NDArray
    :param clause_used: 1 for each clause that set a literal or failed since the last reduction, else 0
    :type clause_used: NDArray
    :param bound_head: the first node of each bound, -1 when the bound has none
    :type bound_head: NDArray
    :param nodes: the nodes of the watched values, in the NODE_* columns
    :type nodes: NDArray
    :param bound_start: the first node of each bound among the nodes of the last rebuild
    :type bound_start: NDArray
    :param watches: the next watch of each watch of the learned clauses, -1 at the end of the list of a node
    :type watches: NDArray
    :param unit_lits: the learned clauses with one literal
    :type unit_lits: NDArray
    :param store_top: the numbers of clauses, of literals, of unit clauses and of nodes of the store, and the
                      conflicts of the next reduction, see STORE_*
    :type store_top: NDArray
    :param clause_head: the first row of the implication trail whose watches the clause propagation has not visited
                        yet, as a one-cell array
    :type clause_head: NDArray
    :param domain_buffer: a scratch buffer for prop_domains,
                          sized to max propagator arity, allocated once at solver init
    :type domain_buffer: NDArray
    :param explanation: a scratch buffer of the conflict analysis, for the explanations
    :type explanation: NDArray
    :param explanation_lits: a scratch buffer of the conflict analysis, for the literals of the explanations
    :type explanation_lits: NDArray
    :param marks: the marks of the conflict analysis, see MARK_*
    :type marks: NDArray
    :param marked: a scratch buffer of the conflict analysis, for the stack of the marked bounds
    :type marked: NDArray
    :param learned: a buffer that gets the clause that the conflict analysis learns
    :type learned: NDArray
    :param level_stamps: one cell for each choice point, for the LBD of the learned clauses
    :type level_stamps: NDArray
    :param variable_activity: the activity of each variable, followed by the increment and its growth; the analysis
                              raises the activity of the variables of each conflict that gives an asserting clause
    :type variable_activity: NDArray
    :param saved_values: the saved value of each variable, which the backjump updates
    :type saved_values: NDArray
    :param debug: whether to replay the implication trail and compare it with the state at each node, and to check
                  the explanation of each row that the propagation writes and of each failure
    :type debug: bool
    :param clause_log: the literals of the learned clauses that the debug mode logs
    :type clause_log: NDArray
    :param clause_log_info: one row for each logged clause, see CLAUSE_LOG_*
    :type clause_log_info: NDArray
    :param clause_log_top: the number of clauses and the number of literals in the log, see CLAUSE_LOG_TOP_*
    :type clause_log_top: NDArray
    :param explanation_report: a two-cell array that gets, in debug mode, the row of the first explanation that is
                               not proven correct (the number of rows in use for a failure) and its verdict
    :type explanation_report: NDArray
    :param pending_conflict: the conflict to analyze, in the CONFLICT_* cells; CONFLICT_NONE after the call, unless
                             the store had no room
    :type pending_conflict: NDArray
    :param assumption_level: the level of the assumptions of a neighborhood, 0 when no level holds them
    :type assumption_level: int

    :return: LEARN_DONE, LEARN_NO_SOLUTION when the clause is empty, LEARN_ROOM when the store or the log has no room,
             LEARN_NEIGHBORHOOD_DONE when the conflict ends the neighborhood (its clause, if any, is in the store), or
             LEARN_EXPLANATION_INVALID in debug mode
    :rtype: int
    """
    neighborhood_done = False
    while True:
        if not store_has_room(clause_lits, clause_start, watches, unit_lits, store_top, len(learned)) or (
            debug
            and (
                clause_log_top[CLAUSE_LOG_TOP_CLAUSE_NB] == len(clause_log_info)
                or clause_log_top[CLAUSE_LOG_TOP_LIT_NB] + len(learned) > len(clause_log)
            )
        ):
            return LEARN_ROOM
        lit_nb, level, assertion_level, lbd = analyze_conflict(
            lcg_statistics,
            explain_addrs,
            propagator_infos,
            offsets,
            propagator_variables,
            propagator_parameters,
            initial_domains,
            itrail,
            itrail_top,
            itrail_last,
            pending_conflict,
            clause_lits,
            clause_start,
            domain_buffer,
            explanation,
            explanation_lits,
            marks,
            marked,
            learned,
            level_stamps,
            variable_activity,
        )
        if lit_nb < 0 and debug:
            # an explanation literal was not true; level is its row
            explanation_report[0] = level
            explanation_report[1] = EXPLANATION_NOT_TRUE
            return LEARN_EXPLANATION_INVALID
        if lit_nb > 0 and assertion_level < 0 and level == assumption_level > 0:
            # The level of the assumptions has more than one decision, so a conflict there can have no UIP: the
            # assumptions and the clauses refute the neighborhood. The clause is the negation of the assumptions that
            # the conflict uses, with literals of lower levels. It asserts nothing: it goes to the store, and the
            # search restarts with a new neighborhood.
            neighborhood_done = True
            lbd = NEIGHBORHOOD_CLAUSE_LBD
        elif lit_nb < 0 or (lit_nb > 0 and assertion_level < 0):
            if 0 < assumption_level == choicepoint_top[0]:
                # no clause, but the neighborhood is refuted all the same
                pending_conflict[CONFLICT_KIND] = CONFLICT_NONE
                return LEARN_NEIGHBORHOOD_DONE
            if pending_conflict[CONFLICT_KIND] == CONFLICT_DECISIONS:
                return LEARN_NO_UIP  # each level has one decision, so their nogood always has a UIP
            set_conflict(pending_conflict, CONFLICT_DECISIONS, -1, 0, itrail_top[0])
            continue
        if debug:
            clause_log_add(
                clause_log,
                clause_log_info,
                clause_log_top,
                learned,
                lit_nb,
                level,
                assertion_level,
                statistics[STATS_IDX_SOLUTION_NB],
            )
        lcg_statistics[STATS_LCG_IDX_CONFLICT_NB] += 1
        lcg_statistics[STATS_LCG_IDX_LEARNED_LIT_NB] += lit_nb
        lcg_statistics[STATS_LCG_IDX_LEARNED_LBD_SUM] += lbd
        if neighborhood_done:
            # below the assumptions, where the watches of the clause find literals that are not false
            assertion_level = assumption_level - 1
        # Keep the clause of each nogood of the decisions. For a solution, the clause is the only record of it: without
        # it, the search finds the solution again. These clauses are rare.
        if pending_conflict[CONFLICT_KIND] == CONFLICT_DECISIONS:
            lbd = KEPT_CLAUSE_LBD
        pending_conflict[CONFLICT_KIND] = CONFLICT_NONE
        if lit_nb == 0:
            return LEARN_NO_SOLUTION  # no solution is left
        new_clause = -1
        if lit_nb == 1:
            store_unit(unit_lits, store_top, learned[0, LIT_VAR_SIDE], learned[0, LIT_VALUE])
        else:
            new_clause = store_clause(
                clause_lits, clause_start, clause_lbd, clause_used, store_top, learned, lit_nb, lbd
            )
        lcg_statistics[STATS_LCG_IDX_BACKJUMP_LEVEL_NB] += choicepoint_top[0] - assertion_level
        backjump(
            statistics,
            state,
            utrail_log,
            utrail_top,
            utrail_indices,
            choicepoints,
            choicepoint_top,
            itrail,
            itrail_top,
            itrail_last,
            pending_lit,
            clause_head,
            saved_values,
            assertion_level,
        )
        mark = choicepoints[assertion_level, CHOICEPOINT_UTRAIL_MARK]
        if new_clause < 0:
            holds, utrail_sz, itrail_sz = assert_literal(
                state,
                utrail_log,
                utrail_indices,
                mark,
                utrail_top[0],
                itrail,
                itrail_last,
                itrail_top[0],
                assertion_level,
                learned[0, LIT_VAR_SIDE],
                learned[0, LIT_VALUE],
                REASON_ROOT,
                -1,
                triggered_propagators,
                entailed,
                triggers,
                triggers_offsets,
                propagator_infos,
            )
            utrail_top[0] = utrail_sz
            itrail_top[0] = itrail_sz
            if not holds:
                return LEARN_NO_SOLUTION
        elif not attach_clause(
            new_clause,
            clause_lits,
            clause_start,
            bound_head,
            nodes,
            bound_start,
            watches,
            store_top,
            state,
            utrail_log,
            utrail_top,
            utrail_indices,
            mark,
            itrail,
            itrail_top,
            itrail_last,
            clause_head,
            assertion_level,
            triggered_propagators,
            entailed,
            triggers,
            triggers_offsets,
            propagator_infos,
        ):
            set_conflict(pending_conflict, CONFLICT_CLAUSE, new_clause, 0, itrail_top[0])
            continue
        optimized_variable = bb[BB_VARIABLE]
        if optimized_variable >= 0:
            events = tighten_objective(
                state,
                utrail_log,
                utrail_top,
                utrail_indices,
                mark,
                optimized_variable,
                bb[BB_VALUE],
                bb[BB_BOUND],
            )
            if events < 0:
                # the bound fails at this level
                var_side, value = objective_nogood(bb)
                set_conflict(pending_conflict, CONFLICT_LITERAL, var_side, value, itrail_top[0])
                continue
            if events != EVENT_MASK_NONE:
                itrail_top[0] = itrail_push_events(
                    itrail,
                    itrail_last,
                    itrail_top[0],
                    state,
                    optimized_variable,
                    events,
                    assertion_level,
                    REASON_ROOT,
                    -1,
                    -1,
                    -1,
                )
                update_propagators(
                    triggered_propagators,
                    entailed,
                    triggers,
                    triggers_offsets,
                    propagator_infos,
                    optimized_variable,
                    events,
                    -1,
                )
        return LEARN_NEIGHBORHOOD_DONE if neighborhood_done else LEARN_DONE
