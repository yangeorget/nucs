.. _solvers:

*******
Solvers
*******

NuCS comes with the following solvers.

.. autoclass:: nucs.solvers.backtrack.backtrack_solver.BacktrackSolver
   :members:
   :inherited-members:

.. autoclass:: nucs.solvers.lcg.lcg_solver.LcgSolver
   :members:
   :inherited-members:

The restart policies it accepts:

.. autoclass:: nucs.solvers.restart_policies.RestartPolicy
   :members:
.. autofunction:: nucs.solvers.restart_policies.restart_limits
.. autofunction:: nucs.solvers.restart_policies.luby
.. autofunction:: nucs.solvers.restart_policies.parse_restart

The neighborhood of a Large Neighborhood Search that :code:`BacktrackSolver` and :code:`LcgSolver` accept:

.. autoclass:: nucs.solvers.neighborhoods.RandomNeighborhood
   :members:
.. autofunction:: nucs.solvers.neighborhoods.fix_at_root
