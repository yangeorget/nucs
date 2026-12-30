#######
Solvers
#######

NuCS comes with some pre-defined :ref:`solvers <solvers>`.

****************
Solver arguments
****************

A solver accepts the following parameters:

* the problem to be solved
* the logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)


*************************
Backtracking-based solver
*************************

NuCS provides :mod:`nucs.solvers.backtrack.backtrack_solver` which is the main solver.


Backtracking solver arguments
#############################

A backtracking solver accepts the additional following parameters:

* the consistency algorithm to use (bound consistency is used by default)
* a list of searches, explored in order (by default, a single search on all the variables)

Each :code:`Search` (:mod:`nucs.solvers.searches`) gives:

* its decision variables (all the variables by default)
* a heuristic to choose a variable (the first non instantiated is chosen by default)
* some parameters for this heuristic (none by default)
* a heuristic to select a value (the first value is chosen by default)
* some parameters for this heuristic (none by default)

.. code-block:: python
   :linenos:

   solver = BacktrackSolver(
       problem, searches=[Search(var_heuristic=VAR_HEURISTIC_SMALLEST_DOMAIN, dom_heuristic=DOM_HEURISTIC_MAX_VALUE)]
   )

The searches can leave out a variable only when the propagation binds it. For the other variables, add a last
:code:`Search()`, which takes all the variables that are still unbound. When the search comes to a node with an unbound
variable that no search chooses, the solver raises a :code:`ValueError`. The solutions that it gave before are correct,
but others can be missing.

The stack of choice points and the undo trail start at sizes taken from the problem, and grow when necessary.

:code:`BacktrackSolver` also takes a :code:`neighborhood`, which makes an optimization a Large Neighborhood Search: at
each restart after the first solution, it fixes each variable of the neighborhood to its value in the best solution
with a probability, and searches the rest. Only a descent with no fixing proves the optimum.

.. code-block:: python
   :linenos:

   from nucs.solvers.neighborhoods import RandomNeighborhood

   solver = BacktrackSolver(
       problem,
       restart_policy=RestartPolicy(RESTART_LUBY, scale=100),
       neighborhood=RandomNeighborhood(range(problem.domain_nb), fix_percentage=80),
   )


*******************************
Lazy clause generation solver
*******************************

:mod:`nucs.solvers.lcg.lcg_solver` provides :code:`LcgSolver`, which learns from its failures (lazy clause
generation). At each failure, it finds a reason for the failure in terms of the bounds of the variables, adds it to
a store of learned clauses, and jumps back to the highest decision that the clause still needs. The learned clauses
then prune the rest of the search, in the same way as the propagators.

It takes the same searches, restart policy, last-conflict and neighborhood parameters as :code:`BacktrackSolver`,
and finds the same solutions and optima, with another tree. Its propagation is always bound consistency. The fixings
of a neighborhood are not facts of the root but assumptions: decisions on one level before those of the heuristics.
Thus a learned clause has the negation of each fixing that it uses and stays true in the next neighborhoods, and the
empty clause still proves the optimum.

It has two more parameters. :code:`activity_decay` is for :code:`VAR_HEURISTIC_ACTIVITY`, a variable heuristic that only
:code:`LcgSolver` feeds (see :doc:`heuristics`). :code:`clauses` gives clauses that each solution must satisfy, in
addition to the propagators of the problem. They go into the store with the learned clauses, where a clause costs less
than a propagator. A literal is a pair: :code:`(2 * x + DOMAIN_MIN, v)` is x >= v, and :code:`(2 * x + DOMAIN_MAX, v)`
is x <= v. For example, "x >= 3 or y <= 5":

.. code-block:: python
   :linenos:

   solver = LcgSolver(problem, clauses=[[(2 * x + DOMAIN_MIN, 3), (2 * y + DOMAIN_MAX, 5)]])

:code:`BacktrackSolver` has no such parameter: post the clause as a propagator there. Do this also with a variable
heuristic that counts or weighs the propagators of a variable, such as :code:`VAR_HEURISTIC_DOM_WDEG`: it does not see
the clauses of this parameter.

.. code-block:: python
   :linenos:

   from nucs.solvers.lcg.lcg_solver import LcgSolver
   from nucs.solvers.restart_policies import RESTART_LUBY, RestartPolicy

   solver = LcgSolver(
       problem,
       searches=[Search(var_heuristic=VAR_HEURISTIC_ACTIVITY, dom_heuristic=DOM_HEURISTIC_SAVED_VALUE)],
       restart_policy=RestartPolicy(RESTART_LUBY, scale=500),
       last_conflict=True,
   )

Each propagator explains its deductions with an explain function. A propagator with no explain function gets the
bounds of all its variables, which is correct but makes longer clauses.


*******************
Searching solutions
*******************

A solver exposes two searches, satisfaction and optimization, each in three forms:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Satisfaction
     - Optimization
     - Returns
   * - :code:`solve`
     - :code:`optimize`
     - an iterator over the solutions
   * - :code:`solve_all`
     - :code:`optimize_all`
     - nothing, calling a function on each solution found
   * - :code:`find_all`
     - :code:`find_best`
     - the list of all solutions / the best solution

The optimization methods take the variable to optimize and a bound: :code:`DOMAIN_MIN` to minimize it,
:code:`DOMAIN_MAX` to maximize it.

.. code-block:: python
   :linenos:

   from nucs.constants import DOMAIN_MIN

   solution = solver.find_best(problem.total_cost, DOMAIN_MIN)


*******
Timeout
*******

Every search method accepts an optional :code:`timeout`, a wall-clock budget in seconds.
When it is exhausted the search stops and the solver's :code:`interrupted` attribute is set,
which is what distinguishes an exhausted search from a truncated one:

.. code-block:: python
   :linenos:

   solution = solver.find_best(problem.total_cost, DOMAIN_MIN, timeout=60)
   if solver.interrupted:
       print("best solution found within the budget, not proven optimal")

:code:`solver.interrupt()`, for example from a signal handler, stops the search at its next node and sets
:code:`interrupted` too.

.. note::
   The budget is enforced between two solutions too: a timer stops the compiled search at its next node, so
   a long proof of optimality or an infeasible subtree cannot run past it.
   The time the caller spends between two solutions counts towards the budget.

