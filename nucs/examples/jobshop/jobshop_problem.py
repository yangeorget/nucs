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

from nucs.heuristics.heuristics import DOM_HEURISTIC_MIN_VALUE, VAR_HEURISTIC_MIN_EARLIEST_START
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_ADD_C_EQ, ALG_DISJUNCTIVE, ALG_LINEAR_LEQ_C, ALG_MAX_EQ
from nucs.solvers.searches import Search


class JobShopProblem(Problem):
    """
    The Job-Shop Scheduling Problem.

    n jobs, m machines: each job is a chain of m operations in order, each on a machine for a duration, and a machine
    runs one operation at a time. The objective is to minimize the makespan.

    One start variable per operation, one completion variable per job and a makespan variable: precedences chain the
    operations of a job, a disjunctive constraint orders each machine, and the makespan is the maximum of the
    completions.

    The instances use the OR-Library format: ``jobs[j]`` is the list of ``[machine, duration]`` of job j, in order.
    :meth:`recommended_searches` gives the search for a :class:`BacktrackSolver`.
    """

    def __init__(self, jobs: list[list[list[int]]], horizon: int | None = None) -> None:
        """
        Inits the problem.

        :param jobs: for each job, the list of [machine, duration] operations in processing order
        :type jobs: List[List[List[int]]]
        :param horizon: the latest end of any operation, defaults to the sum of all the durations
        :type horizon: Optional[int]
        """
        self.jobs = jobs
        self.job_nb = len(jobs)
        self.machine_nb = len(jobs[0])
        machines = [[op[0] for op in job] for job in jobs]
        durations = [[op[1] for op in job] for job in jobs]
        if horizon is None:
            horizon = sum(sum(job_durations) for job_durations in durations)
        # earliest start: the durations before the operation in the job; latest start: the horizon minus the durations
        # from the operation on
        start_domains = []
        for j in range(self.job_nb):
            head = 0
            tail = sum(durations[j])
            for k in range(self.machine_nb):
                start_domains.append((head, horizon - tail))
                head += durations[j][k]
                tail -= durations[j][k]
        # the makespan is at least the longest job and the busiest machine
        machine_load = [0] * self.machine_nb
        for j in range(self.job_nb):
            for k in range(self.machine_nb):
                machine_load[machines[j][k]] += durations[j][k]
        makespan_lb = max(max(sum(d) for d in durations), max(machine_load))
        # the completion of each job, and the makespan
        completion_domains = [(sum(durations[j]), horizon) for j in range(self.job_nb)]
        super().__init__(start_domains + completion_domains + [(makespan_lb, horizon)])
        self.completion_start = self.job_nb * self.machine_nb
        self.makespan = self.completion_start + self.job_nb
        # operation k ends before operation k + 1 of the same job starts
        for j in range(self.job_nb):
            for k in range(self.machine_nb - 1):
                self.add_propagator(
                    ALG_LINEAR_LEQ_C, [self.start(j, k), self.start(j, k + 1)], [1, -1, -durations[j][k]]
                )
            last = self.machine_nb - 1
            self.add_propagator(ALG_ADD_C_EQ, [self.start(j, last), self.completion_start + j], [durations[j][last]])
        self.add_propagator(
            ALG_MAX_EQ, list(range(self.completion_start, self.completion_start + self.job_nb)) + [self.makespan]
        )
        # the operations of a machine do not overlap
        for machine in range(self.machine_nb):
            machine_starts = []
            machine_durations = []
            for j in range(self.job_nb):
                for k in range(self.machine_nb):
                    if machines[j][k] == machine:
                        machine_starts.append(self.start(j, k))
                        machine_durations.append(durations[j][k])
            self.add_propagator(ALG_DISJUNCTIVE, machine_starts, machine_durations)

    def resource_params(self) -> list[list[int]]:
        """
        Returns the ``(machine, duration)`` of each start variable, in variable order: the parameters of the
        critical-resource heuristic.

        :return: one ``[machine, duration]`` row per start-time variable
        :rtype: List[List[int]]
        """
        return [[op[0], op[1]] for job in self.jobs for op in job]

    def recommended_searches(self) -> list[Search]:
        """
        Returns the recommended search: Set Times on the start variables.

        It selects the unbound task that can start first (min_earliest_start), then starts it at its earliest start or
        postpones it (min_value). It proves the optimum of la01 and la05 in a few milliseconds and finds a schedule of
        la31 in 300 choices; the critical-resource heuristic does not prove la01 in 10 s in OPTIM_PRUNE and finds no
        la31 schedule in 30 s, but finds a better mt10 schedule in 10 s (1032 against 1089). The parameters of the
        critical-resource heuristic stay, so ``--var-heuristic CRITICAL_RESOURCE`` selects it. Use
        ``BacktrackSolver(problem, searches=problem.recommended_searches())``.

        :return: a single-search sequential search
        :rtype: List[Search]
        """
        return [
            Search(
                decision_variables=range(self.completion_start),
                var_heuristic=VAR_HEURISTIC_MIN_EARLIEST_START,
                var_heuristic_params=self.resource_params(),
                dom_heuristic=DOM_HEURISTIC_MIN_VALUE,
            )
        ]

    def start(self, job: int, operation: int) -> int:
        """
        Returns the variable index of the start time of an operation.

        :param job: the job index
        :type job: int
        :param operation: the operation index within the job
        :type operation: int

        :return: the start-time variable index
        :rtype: int
        """
        return job * self.machine_nb + operation
