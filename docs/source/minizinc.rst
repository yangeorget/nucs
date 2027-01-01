########################
Using NuCS from MiniZinc
########################

NuCS ships a `FlatZinc <https://docs.minizinc.dev/en/latest/fzn-spec.html>`_ adapter,
so you can model in `MiniZinc <https://www.minizinc.org/>`_ and solve with NuCS
via :code:`minizinc --solver nucs`.

Installing NuCS provides the :code:`fzn-nucs` executable and a MiniZinc solver configuration.


*********************
Register the solver
*********************

Run the one-off registration command:

.. code-block:: bash

   fzn-nucs --register

This writes a resolved ``nucs.msc`` into MiniZinc's user solvers directory
(:code:`~/.minizinc/solvers` on Linux/macOS, :code:`%APPDATA%\\MiniZinc\\solvers` on Windows),
with the version taken from the installed package and absolute :code:`executable` and :code:`mznlib`
paths, so no environment variable is needed.

Check that NuCS is registered:

.. code-block:: bash

   minizinc --solvers

NuCS should appear in the list as :code:`NuCS <version> (org.nucs.nucs, cp, lcg, int)`.

.. note::
   Re-run :code:`fzn-nucs --register` after upgrading NuCS or recreating the virtual environment,
   so the recorded version and paths stay correct.

For a temporary, non-persistent alternative, point MiniZinc at the bundled config instead:

.. code-block:: bash

   export MZN_SOLVER_PATH="$(python -c 'import nucs.fzn, os; print(os.path.join(os.path.dirname(nucs.fzn.__file__), "share"))')"


***************
Solve a model
***************

.. code-block:: bash

   minizinc --solver nucs model.mzn      # first solution
   minizinc --solver nucs -a model.mzn   # all solutions
   minizinc --solver nucs -n 5 model.mzn # first 5 solutions
   minizinc --solver nucs -s model.mzn   # with statistics on stderr

.. note::
   The first invocation is a few seconds slower while Numba compiles the propagators.
   With :code:`NUMBA_CACHE_DIR` set, later runs reuse the cache.

The search annotations of the model are followed exactly: :code:`int_search`, :code:`bool_search`, :code:`set_search`
and :code:`seq_search`. Two searches on the solve item run one after the other, in the order of the FlatZinc. MiniZinc
can change the order of the annotations of an item, so use a :code:`seq_search` to set the order. The MiniZinc restart
annotations are followed too, on the solve item or in a :code:`seq_search`: :code:`restart_luby`,
:code:`restart_geometric`, :code:`restart_linear`, :code:`restart_constant` and :code:`restart_none`. A restart limit
counts failures.

NuCS prints a warning when it does not follow an annotation of the solve item: the selector :code:`impact`, the
selectors :code:`outdomain_*` and :code:`indomain_split_random`, an annotation that it does not know (such as
:code:`goal_hierarchy`, whose objectives are then lost), and a second restart annotation. With :code:`-f`, only an
unknown annotation gives a warning.

Last-conflict has no annotation, so it has its own flag, and :code:`--restart` sets or replaces the restart policy:

.. code-block:: bash

   minizinc --solver nucs --last-conflict model.mzn
   minizinc --solver nucs --restart luby,500 model.mzn

**Free search.** With :code:`-f`, NuCS keeps only which variables the search annotations name, and chooses the
order and the values itself, on the annotated variables, then on the others. It solves the model with
:code:`LcgSolver` (lazy clause generation, see below): it chooses the variables by their activity in the recent
conflicts, and their values by the last value that each variable had (phase saving), with last-conflict and Luby
restarts (scale 500). :code:`--no-lcg` solves with :code:`BacktrackSolver` and dom/wdeg instead.
:code:`--no-last-conflict` and :code:`--restart` change the other defaults.

.. code-block:: bash

   minizinc --solver nucs -f model.mzn
   minizinc --solver nucs -f --no-lcg model.mzn
   minizinc --solver nucs -f --restart none model.mzn

On the 16 medium instances of the MiniZinc challenge 2026 in 120 s, :code:`-f` found a better result than
:code:`-f --no-lcg` on 11 and a worse one on 3. On four of them, only :code:`-f` found a solution. On 41 MiniZinc
challenge instances in 60 s, :code:`-f --no-lcg` found a better result than the models' own searches on 11 and a
worse one on 5: the 5 are models whose search annotation carries knowledge that dom/wdeg does not have, so the free
search is not always the better choice.

**Lazy clause generation.** :code:`LcgSolver` (see :doc:`solvers`) learns a clause from each failure, and jumps
back over the decisions that the clause does not need. It is the default with :code:`-f`. With :code:`--lcg`, it also
solves a model that follows its own search annotations; the search annotations and the restart options do not
change. With this solver, the clauses of the model (:code:`bool_clause` and the half-reified disjunctions) are not
propagators: they go into the store of the learned clauses. There is one exception: without :code:`-f`, they stay
propagators when a search annotation has the selector :code:`occurrence`, :code:`most_constrained` or
:code:`dom_w_deg`, which count or weigh the propagators of a variable. When some columns of a small table are functions
of the same variable (:code:`div`, :code:`mod`, or a sum with a constant), the store also gets redundant clauses on the
values of this variable. The variables of a :code:`circuit`, and those of an :code:`alldifferent` with as many values as
variables, get them too. With them, a learned clause can exclude one value inside a domain.

.. code-block:: bash

   minizinc --solver nucs --lcg model.mzn

**Domain consistency.** The domains of NuCS are intervals, so :code:`alldifferent` and :code:`inverse` only move the
bounds of their variables. With the annotation :code:`domain_propagation` (or :code:`domain`), they also remove the
values inside the domains, on 0/1 variables that NuCS adds:

.. code-block:: text

   constraint alldifferent(x) :: domain_propagation;

A removed value is useful only when another constraint can use it: an :code:`element` whose index is one of the
variables, or a learned clause. So :code:`BacktrackSolver` ignores the annotation when the model has no such
:code:`element`. The filter costs time in each node: measure the model with and without the annotation. The other
constraints ignore it, and so does a constraint whose variables and values make more than 40,000 pairs.

**Statistics.** With :code:`-s`, NuCS first prints the statistics that the FlatZinc specification names, which
the tools of MiniZinc read for each solver: :code:`solutions`, :code:`nodes` (the choices), :code:`failures` (the
conflicts of :code:`LcgSolver`, or the failed propagator calls of :code:`BacktrackSolver`), :code:`restarts`,
:code:`peakDepth`, :code:`propagations`, :code:`variables`, :code:`propagators`, :code:`initTime` and
:code:`solveTime` (in seconds). Its own counters follow (see :doc:`statistics`).

**Random seed.** :code:`-r` sets the seed of the random choices of the search (:code:`indomain_random`), from 0 to
:math:`2^{32} - 1`, so that two runs with the same seed explore the same tree:

.. code-block:: bash

   minizinc --solver nucs -r 42 model.mzn

**Warm start.** The :code:`warm_start` annotations of the solve item, also inside :code:`seq_search` and
:code:`warm_start_array`, give the values that the search tries first. With :code:`-f`, :code:`LcgSolver` tries
them through its saved values. In a fixed search and with :code:`-f --no-lcg`, a :code:`warm_start` is a search
over its variables that tries these values first. Inside a :code:`seq_search` it keeps its place, so it has
precedence over the searches that follow it. On the solve item it is a hint: the search annotation keeps its
variables and its selectors, and the warm start takes the variables that no search annotation lists. The search
stays complete, and after the first solution the saved values are those of the last solution.

.. code-block:: none

   solve :: warm_start(x, [9, 7, 5, 3, 1]) satisfy;

**Large Neighborhood Search.** The annotation :code:`relax_and_reconstruct(x, p)` of the solve item makes the search
of an optimization an LNS. At each restart after the first solution, each variable of :code:`x` is fixed to its value
in the best solution with a probability of :code:`p` percent, and the descent searches only the other variables.
A neighborhood acts only at the restarts: when the model gives no restart annotation, the search restarts as the
free search does (Luby, scale 500). Only one :code:`relax_and_reconstruct` is used: give it all the variables.
:code:`-r` sets the seed of the draws. The search is incomplete: with :code:`BacktrackSolver`, only a descent with no
fixing proves the optimum, so with many variables and a high :code:`p` the search ends at its time limit. With
:code:`--lcg`, the fixings are assumptions: a learned clause has the negation of each fixing that it uses, so the
clauses stay true in the next neighborhoods, and they can also prove the optimum. :code:`-f` ignores the annotation,
as it ignores the other search annotations.

.. code-block:: none

   solve :: int_search(s, first_fail, indomain_min) :: restart_luby(100) :: relax_and_reconstruct(s, 80) minimize cost;

A model that uses a builtin the adapter does not yet support exits with a clear
:code:`constraint '<name>' is not supported` message.


**********************
Use the MiniZinc IDE
**********************

Once you have run :code:`fzn-nucs --register`, NuCS appears automatically in the MiniZinc IDE
solver dropdown (the registration uses absolute paths in the standard user solvers directory,
so no extra IDE configuration is required).
