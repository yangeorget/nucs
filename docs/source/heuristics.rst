##########
Heuristics
##########

NuCS comes with some pre-defined :ref:`heuristics <heuristics>` and makes it possible to design custom heuristics.


*****************
Custom heuristics
*****************

NuCS makes it possible to define and use custom heuristics.

A heuristic needs to be registered before it is used.
The following code registers the :code:`SPLIT_LOW` heuristic.

.. code-block:: python
   :linenos:

   DOM_HEURISTIC_SPLIT_LOW = register_dom_heuristic(split_low_dom_heuristic)


Variable heuristics
###################

A variable heuristic chooses the variable to branch on, and returns :code:`-1` when it chooses none: the next search of
the list then chooses. When no search chooses a variable and one is still unbound, the solver raises a
:code:`ValueError`, because it would lose solutions.

.. code-block:: python
   :linenos:

   @njit(cache=True)
   def my_var_heuristic(
       decision_variables: NDArray,
       domains: NDArray,
       entailed: NDArray,
       offsets: NDArray,
       propagator_variables: NDArray,
       triggers: NDArray,
       triggers_offsets: NDArray,
       propagator_weights: NDArray,
       variable_activity: NDArray,
       params: NDArray,
   ) -> int:
       for variable in decision_variables:
           if domains[variable, DOMAIN_MIN] < domains[variable, DOMAIN_MAX]:
               return variable
       return -1

:code:`domains` is the current domains as a :code:`(domain_nb, 2)` array indexed by variable then by
:code:`DOMAIN_MIN` / :code:`DOMAIN_MAX`.

The seven arguments between :code:`domains` and :code:`params` describe the constraint network, its failures and its
conflicts, for a heuristic that needs them:

- :code:`entailed[p]` is not zero when propagator :code:`p` is entailed,
- the variables of propagator :code:`p` are
  :code:`propagator_variables[offsets[p, OFFSETS_VARIABLE]:offsets[p + 1, OFFSETS_VARIABLE]]`,
- the propagators that watch variable :code:`x` are :code:`triggers[start:end]`, where
  :code:`start, end = watchers(triggers_offsets, x)` (:mod:`nucs.propagators.propagators`): each once, in increasing
  order, without the propagators that never wake on :code:`x`,
- :code:`propagator_weights[p]` is the failure weight of propagator :code:`p`, as the dom/wdeg heuristic reads it,
- :code:`variable_activity[x]` is the activity of variable :code:`x`, as the activity heuristic reads it.

A heuristic must only read them.

Deep in the search, most of the decision variables are bound. When the choice does not depend on the bound variables, and
is :code:`-1` only when all of them are bound, register the heuristic with :code:`ignores_bound=True`: the solver can
then leave out bound variables from :code:`decision_variables`, in the same order, and the scan is shorter. By default,
the heuristic gets all the decision variables of its search.

.. code-block:: python
   :linenos:

   MY_VAR_HEURISTIC = register_var_heuristic(my_var_heuristic, ignores_bound=True)

Parameters
##########

:code:`params` is the two-dimensional table that the :code:`Search` gives in :code:`var_heuristic_params`, or in
:code:`dom_heuristic_params` for a domain heuristic. Three heuristics of NuCS need one, with a row for each variable of
the problem up to the last decision variable:

- :code:`VAR_HEURISTIC_MAX_REGRET` and :code:`DOM_HEURISTIC_MIN_COST`: :code:`params[x][v]` is the cost of the value
  :code:`v` of the variable :code:`x`. A cost that is not positive is ignored.
- :code:`VAR_HEURISTIC_CRITICAL_RESOURCE`: :code:`params[x]` is the resource and the duration of the task :code:`x`. The
  heuristic never chooses a task on a negative resource: another search must choose it.

The compiled code does not check the indices, so the solver checks the size of the table when it is made, and raises a
:code:`ValueError` when it is too small. To get this check for a custom heuristic, give the number of columns that it
reads:

.. code-block:: python
   :linenos:

   MY_VAR_HEURISTIC = register_var_heuristic(my_var_heuristic, params_column_nb=2)
   MY_COST_HEURISTIC = register_dom_heuristic(my_cost_heuristic, params_column_nb=PARAMS_COLUMN_PER_VALUE)

With :code:`PARAMS_COLUMN_PER_VALUE`, each unbound decision variable needs one column for each value up to the maximum
of its initial domain, and no negative value.

The FlatZinc selector :code:`max_regret` has no costs: it is the difference between the two smallest values of a domain.
The domains of NuCS are intervals, so this difference is always 1, and :code:`fzn-nucs` reads the selector as
:code:`input_order`.

Failure-count search
####################

:code:`VAR_HEURISTIC_DOM_WDEG` is dom/wdeg (Choco's :code:`domOverWDeg`): it chooses the variable with the
smallest ratio of domain size to the sum of the failure weights of its live propagators. The weights are learned
during the search and are never backtracked. The FlatZinc selector :code:`dom_w_deg` uses it.

.. code-block:: python
   :linenos:

   solver = BacktrackSolver(problem, searches=[Search(var_heuristic=VAR_HEURISTIC_DOM_WDEG)])

With :code:`weight_decay` below 1, the recent failures count more than the old ones, as in Gecode's AFC:

.. code-block:: python
   :linenos:

   solver = BacktrackSolver(problem, searches=[Search(var_heuristic=VAR_HEURISTIC_DOM_WDEG)], weight_decay=0.95)

Degree search
#############

The degree of a variable is the number of the propagators that watch it and are not entailed. Thus it decreases
during the search. :code:`VAR_HEURISTIC_MAX_DEGREE` chooses the variable with the largest degree: the FlatZinc
selector :code:`occurrence` uses it. :code:`VAR_HEURISTIC_SMALLEST_DOMAIN_MAX_DEGREE` chooses the variable with the
smallest domain, and on a tie the one with the largest degree: the FlatZinc selector :code:`most_constrained` uses it.
Gecode reads the two selectors in the same way.


Restarts and last-conflict
##########################

dom/wdeg learns which constraints fail, but without restarts it can only change the order of the decisions below the
first bad ones. A restart stops the descent after a number of failures and starts again from the root, where the
learned weights choose better first decisions:

.. code-block:: python
   :linenos:

   solver = BacktrackSolver(
       problem,
       searches=[Search(var_heuristic=VAR_HEURISTIC_DOM_WDEG)],
       restart_policy=RestartPolicy(RESTART_LUBY, scale=100),
   )

The policies of :mod:`nucs.solvers.restart_policies` are those of MiniZinc: :code:`RESTART_LUBY` (the scale times the
Luby sequence 1, 1, 2, 1, 1, 2, 4, ...), :code:`RESTART_GEOMETRIC` (the scale times the :code:`base` to the
power of the restart number), :code:`RESTART_LINEAR`, :code:`RESTART_CONSTANT` and :code:`RESTART_NEVER`, the default.
A limit counts failures.

- A restart keeps the search sound. When optimizing, the best solution so far is applied again at the root, so the
  search finds only better ones. When enumerating, the restarts stop at the first solution, so that no solution is
  found twice.
- The Luby, geometric and linear limits have no upper bound, so the search stays complete: it still proves that a
  problem has no solution, or that a solution is optimal. A constant limit does not.
- Restarts help only a search that learns. With :code:`VAR_HEURISTIC_FIRST_NOT_INSTANTIATED` or
  :code:`VAR_HEURISTIC_SMALLEST_DOMAIN`, each descent starts with the same decisions again.

Last-conflict (Lecoutre et al. 2009) is independent of the restarts and of the heuristic. After a decision leads to a
failure, the search branches on the variable of that decision first, as long as it is unbound. When this variable
then fails on all its values, the search refutes an earlier decision and tries the conflict variable again at once,
which tells quickly if the earlier decision was the cause:

.. code-block:: python
   :linenos:

   solver = BacktrackSolver(problem, searches=[Search(var_heuristic=VAR_HEURISTIC_DOM_WDEG)], last_conflict=True)

In a sequential search, the conflict variable waits until the search that owns it has the decision.

Activity search
###############

:code:`VAR_HEURISTIC_ACTIVITY` is the VSIDS heuristic of the SAT solvers (MiniSat, Chuffed): it chooses the unbound
variable with the highest activity, then the smallest domain, then the first variable. The conflict analysis of
:code:`LcgSolver` raises the activity of each variable of a conflict. With :code:`activity_decay` below 1 (0.95 by
default), the recent conflicts count more than the old ones. Like the failure weights, the activities are never
backtracked and never reset.

.. code-block:: python
   :linenos:

   solver = LcgSolver(problem, searches=[Search(var_heuristic=VAR_HEURISTIC_ACTIVITY)], activity_decay=0.95)

:code:`BacktrackSolver` has no conflict analysis: its activities stay equal, and the heuristic then chooses as
:code:`VAR_HEURISTIC_SMALLEST_DOMAIN`.

Saved values
############

:code:`DOM_HEURISTIC_SAVED_VALUE` is phase saving, adapted to bounds. The solver keeps a saved value for each
variable: its value in the last solution and, in :code:`LcgSolver`, its value when a backjump or a restart last
unbound it. The heuristic decides :code:`x = value` when the saved value is inside the domain, and :code:`x` = the
nearest bound when it is outside. Without a saved value, it splits the domain at the middle and explores the lower
half first. With :code:`BacktrackSolver`, only the solutions save values: this is solution-based phase saving,
the :code:`--sbps` of Chuffed.

On the objective variable, the heuristic tries the smallest improvement first: after a solution of value
:code:`v`, a minimization bounds the objective by :code:`v - 1`, and the nearest bound to the saved value
:code:`v` is :code:`v - 1`. Chuffed does the same with :code:`--sbps`. To try large improvements first, give the
objective its own search with another domain heuristic.

.. code-block:: python
   :linenos:

   solver = LcgSolver(
       problem,
       searches=[Search(var_heuristic=VAR_HEURISTIC_ACTIVITY, dom_heuristic=DOM_HEURISTIC_SAVED_VALUE)],
       restart_policy=RestartPolicy(RESTART_LUBY, scale=100),
   )

Like the activities, the saved values are never backtracked and never reset.


Domain heuristics
#################

A domain heuristic says **where** to split the chosen variable's domain; it does not split it. It returns
the kind of split and the value to split at:

============================ ======================== ==========================================
kind                         explored branch          parked alternatives (resumed in this order)
============================ ======================== ==========================================
:code:`DECISION_LE`          :code:`[min, value]`     :code:`[value + 1, max]`
:code:`DECISION_GT`          :code:`[value + 1, max]` :code:`[min, value]`
:code:`DECISION_EQ`          :code:`[value, value]`   :code:`[min, value - 1]` then :code:`[value + 1, max]`
============================ ======================== ==========================================

.. code-block:: python
   :linenos:

   @njit(cache=True)
   def my_dom_heuristic(
       domains: NDArray, variable: int, saved_values: NDArray, params: NDArray
   ) -> tuple[int, int]:
       return DECISION_LE, (domains[variable, DOMAIN_MIN] + domains[variable, DOMAIN_MAX]) >> 1

:code:`saved_values[x]` is the saved value of variable :code:`x` (see *Saved values* above), or
:code:`SAVED_VALUE_NONE`. A heuristic that does not need it ignores it.

The heuristic mutates nothing: the solver applies the decision, maintains the unbound-variable count and
schedules the propagators the split wakes. The pair is :code:`int32`; return values in the domain's range
and no cast is needed. A :code:`DECISION_EQ` value outside the domain is clamped into
it, so a split is always a partition of the domain and the enumeration stays complete.

.. warning::

   Both heuristic signatures changed in NuCS 15. A variable heuristic used to receive the whole stack of
   domains and the index of its top; it now receives the current domains directly. A domain heuristic used
   to receive the stacks and write both branches itself; it is now a pure function of the domains. A
   heuristic written against the old signatures will fail to compile against the new ones.

.. warning::

   The variable heuristic signature changed again in NuCS 17: six arguments that describe the constraint network
   and the failure weights come between :code:`domains` and :code:`params`. A variable heuristic written against
   the old signature will fail to compile. Add the six arguments; a heuristic that does not need them ignores them.

.. warning::

   Both heuristic signatures change again in NuCS 20. A variable heuristic takes :code:`variable_activity` after
   :code:`propagator_weights`, and a domain heuristic takes :code:`saved_values` after :code:`variable`. A heuristic
   written against the old signatures will fail to compile. Add the argument; a heuristic that does not need it
   ignores it.
