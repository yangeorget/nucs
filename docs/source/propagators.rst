#############################
Propagators (aka constraints)
#############################

NuCS comes with some highly-optimized :ref:`propagators <propagators>`.


********************
Propagator functions
********************

Each propagator :code:`XXX` defines three functions, and optionally two more:

- :code:`compute_domains_XXX(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int`
- :code:`get_triggers_XXX(n: int, variable: int,  parameters: NDArray) -> int`
- :code:`get_complexity_XXX(size: int, parameters: NDArray) -> int`
- :code:`is_vacuous_XXX(n: int, parameters: Sequence[int], domains: Sequence[tuple[int, int]]) -> bool`
- :code:`get_state_XXX(n: int, parameters: Sequence[int]) -> tuple[int, int]`

A propagator defines :code:`get_triggers_XXX`, :code:`get_complexity_XXX` and :code:`get_state_XXX` only when their
body is its own. Else its registration uses a shared function of :code:`nucs.propagators.propagators`:
:code:`get_triggers_min_max` (each bound change of each variable), :code:`get_triggers_condition_min` (the condition
of a half reification wakes only on its min), :code:`get_complexity_constant`, :code:`get_complexity_linear`,
:code:`get_complexity_quadratic` and :code:`get_complexity_parameter_nb`. With no :code:`get_state` function, a
propagator has no state block, or only the change report cell when it is registered with
:code:`reports_changes=True`.


:code:`compute_domains` function
################################

This function takes as its first argument the domains of the variables of the propagator and updates them.

Its third argument, :code:`prop_state`, is this propagator's own slice of solver-owned :code:`int32` memory,
sized by its :code:`get_state` function and empty by default.
It replaces the per-call :code:`np.empty`/:code:`np.zeros` a propagator would otherwise allocate for scratch
space, and lets one call carry a hint over to the next.

It is expected to implement bound consistency.

It should also be idempotent - a second consecutive run should not update the domains - since the
consistency algorithm never reschedules a propagator onto its own prunes.
A propagator that cannot reach its fixpoint in a single call must be registered with
:code:`idempotent=False`, in which case the engine puts it back on the propagation queue after every call
that changed a domain, until a call changes nothing.

It returns a status:

- :code:`PROP_INCONSISTENCY`,
- :code:`PROP_CONSISTENCY` or
- :code:`PROP_ENTAILMENT`.


:code:`get_triggers` function
#############################

This function returns an event mask.


:code:`get_complexity` function
###############################

This function returns an estimate of the work of the propagator's :code:`compute_domains` method, as an integer.

NuCS uses it only to order the calls: the propagators with a small complexity run first, and the others then see all
their changes. There are eight ranks, and the next rank starts when the complexity is four times larger. So only a large
difference is important.

Start with the number of operations of one call. Then measure your model with other values, because the best order is
not always that of the costs. A propagator that removes many values can be better early, and a propagator with many
variables can be better late.


:code:`is_vacuous` function
###########################

This optional function tells, from the parameters and the initial domains, whether the constraint is
vacuous - whether every assignment those domains allow satisfies it.

:code:`Problem.add_propagator` calls it before posting, and does not post the propagator at all when it
returns :code:`True`: there is then no call at every fixpoint, no entry in the trigger buckets and no slot
in the propagator arrays. Constraints settled this way are common in generated models - a
:code:`cumulative` whose capacity already covers the sum of every demand, or a
:code:`global_cardinality_low_up` whose capacities do not bite.

Unlike the three functions above, it is not jitted: it runs once per :code:`add_propagator`, in plain Python.

Returning :code:`True` when the constraint can still be violated silently drops it, and the search then
reports assignments that are not solutions.
The domains it receives are the ones held when the propagator is posted; since domains only shrink during
the search, a property established on them holds throughout, which is what makes it safe to look at the
domains and not only at the parameters.

A propagator that does not define this function is always posted.


:code:`get_state` function
##########################

This optional function returns :code:`(trailed_nb, hint_nb)`: how many :code:`int32` cells this propagator
wants in the state array, split into a backtrackable prefix and an untrailed suffix.
:code:`compute_domains` receives the two as one contiguous :code:`prop_state` block, the trailed cells first.

The solver saves and restores the :code:`trailed_nb` prefix like a domain bound, so it holds per-node state.
The :code:`hint_nb` suffix is never trailed: it keeps whatever the last call to *any* node left in it.
A propagator may only use it for values that are either fully overwritten before being read, or valid however
stale - a hint whose staleness costs time, never correctness.
:code:`alldifferent` uses it for both: its scratch arrays are overwritten on every call, and its warm-started
sort permutations stay valid because a stale permutation is still a permutation.

The whole block is zeroed at solver init. Each restart from the root, for example with :code:`OPTIM_RESET`, sets the
trailed prefix to zero again, but not the hint suffix - a propagator that needs a cleared hint must clear it itself.

A propagator that does not define this function gets a zero-width block.


Guards
######

A propagator that many changes wake for nothing can give *guards*. The guard of a variable says: while the minimum of
the variable is less than :code:`below` and its maximum is more than :code:`above`, a change of the variable needs no
call. The solver reads the guard before it puts the propagator in the queue, so the call does not happen at all.

Register the propagator with :code:`guarded=True`: the solver then adds two cells for each variable at the end of the
:code:`prop_state` block, and :code:`get_state` does not count them. Write the guards with the functions of
:mod:`nucs.propagators.guards`, in a call that changes nothing:

- :code:`guard_value`: a call is useful only when the domain loses a value;
- :code:`guard_value_and_neighbor`: a call is useful only when the domain loses a value, or has only this value;
- :code:`guard_inner_value`: a call is useful only when a value of the inside of the domain becomes a bound;
- :code:`guard_unbound`: a call is useful only when the variable becomes bound;
- :code:`write_guard`: the general form;
- :code:`clear_guard`: each change needs a call. Use it when the propagator goes to a state where the old guards are
  wrong, for example when the boolean of a reification becomes fixed.

A guard is not restored on backtrack, so it must be true in each node that the search can go to. The documentation of
the module gives the rule and two forms that respect it. A wrong guard removes a filtering, with no error: the solver
can then return an assignment that is not a solution.

Some guards are correct only in the node of the call and below it, because they depend on the domain of another variable:
in :math:`l_i = v`, the variables of :math:`l` that matter depend on the domain of :math:`i`. Register such a propagator
with :code:`local_guards=True`. The :code:`prop_state` block then has one more cell, which is the last trailed one: write
1 in it after the guards, in each call that returns :code:`PROP_CONSISTENCY`. The solver sets it to 0 before each call and
after a backtrack over a call, and does not use the guards while it is 0. The variables that the guards depend on must
have no guard.

:code:`neq`, :code:`linear_neq_c`, and the reified and half-reified forms of the comparisons (:code:`eq`, :code:`eq_c`,
:code:`neq`, :code:`neq_c` and :code:`leq_c`) use guards. :code:`element_l_eq` and :code:`element_l_eq_c` use local guards.


******************
Custom propagators
******************
NuCS makes it possible to define and use custom propagators.

A propagator needs to be registered before it is used.
The following code registers the :code:`AND` propagator.

.. code-block:: python
   :linenos:

   ALG_AND = register_propagator(get_triggers_and, get_complexity_and, compute_domains_and)

:code:`compute_domains` is a function compiled with :code:`@njit(cache=True)`. When it makes no array, compile it with
:code:`@njit_no_refcount` (:code:`nucs.numba_helper`) instead: Numba then does not count the references to its arrays,
and each call costs less. The functions that it calls must be inlined, or have the same decorator.

When a function of a propagator raises an exception, the search stops and the solver raises the same exception. The
solutions that it gave before are correct, but they are not all the solutions. For an exception that Numba makes, for
example a division by zero, the traceback ends at the search loop. To find the line, run the program again with
:code:`NUMBA_DISABLE_JIT=1` and :code:`python -W error`: without the JIT, NumPy gives only a warning for a division by zero.
With :code:`@njit_no_refcount`, the arguments of an exception must be constants.

:code:`register_propagator` takes more arguments, among them the :code:`is_vacuous` function described above,
:code:`idempotent`, the :code:`get_state` function described above, and :code:`guarded` or :code:`local_guards` for a propagator with
guards.
They default to :code:`is_never_vacuous`, which always posts, to :code:`True`, and to
:code:`get_state_default`, which asks for no state.

.. code-block:: python
   :linenos:

   ALG_XXX = register_propagator(
       get_triggers_XXX,
       get_complexity_XXX,
       compute_domains_XXX,
       is_vacuous_XXX,
       idempotent=False,
       get_state_fct=get_state_XXX,
   )

