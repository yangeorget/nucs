---
name: write-numba-friendly-python-code
description: Conventions for Numba-jitted code in NuCS — compile caching, what types jitted code may use, in-place array writes, no allocation, passing functions as values, inlining, and debugging compile errors. Use whenever writing or editing an @njit function under nucs/, or when a Numba typing or compilation error needs diagnosing. For speed work, use measure-speed.
---

# Write Numba-friendly Python code

Most of `nucs/` runs under `@njit`. In that code:

- **Decorate with `@njit(cache=True)`.** The on-disk cache is what makes warm starts fast; never drop `cache=True`.
- **Clear the cache (`rm -rf .numba/cache`) when you change a constant that another module uses.** Numba compares
  only the date of the file of the function, so a cached caller keeps the old value, in the tests and in each run.
- **Use only typed NDArrays and scalars.** No `dict`, no exceptions, no `isinstance`, no strings other than literals.
- **Write array cells in place** (`domains[i, DOMAIN_MIN] = ...`). Never rebind a slot (`domains[i] = ...`): Numba
  cannot always type it.
- **In the engine, cast an index that comes from an `int32` array: `a[np.uint64(i)]`.** For a signed index, Numba adds a
  test for a negative index, and LLVM cannot remove it. Cast at the access only: `uint64 + int64` gives a `float64`.
  Do not cast the variable of a `range`, or an index that was tested with `i >= 0`: LLVM knows the sign. A propagator
  that stores indices in its state block gets an unsigned view of it instead: `prop_state.view(np.uint32)`, as in
  `alldifferent`. See ARCHITECTURE.md, "The engine reads its arrays with unsigned indices".
- **Pass functions as addresses.** `addresses_from_functions` in `nucs/numba_helper.py` turns functions into addresses
  with `_get_wrapper_address`, and `function_ptr_from_address` recovers a typed callable at run time. Use this
  mechanism for any new callable-typed parameter.
- **`inline="always"` is not free on a hot path.** Numba inlines at its own IR level and increfs and decrefs every
  array the inlined function takes; those calls survive into the machine code. Look with `inspect_llvm` on a fresh
  compilation — a dispatcher loaded from the cache has no IR.
- **`bc_algorithm` is compiled with `_nrt=False`.** Code inlined into it must not allocate or index a typed list (it
  will not compile), and every jitted function it calls must be `inline="always"`, or LLVM inlines it with the
  refcounts of whichever context first put it in the cache. `tests/solvers/backtrack/test_bc_algorithm.py` checks both.
- **Do not allocate in a propagator or in the propagation loop.** An `np.empty` or `np.zeros` there is paid at each
  fixpoint. Use the scratch buffer of the solver (ARCHITECTURE.md, "A solver-owned scratch buffer").
- **A new `@njit(cache=True)` function that a propagator calls costs about 0.2 s at the start of each process**, and
  nothing in the solve time. Make it `inline="always"`. This cost is for a callee of jitted code. It is not the cost
  of a function that the solver gets by its address from a warm cache (`get_triggers_*`, `compute_domains_*`): when
  #308 replaced 50 copies of `get_triggers_*` with one function, the A/B measured no difference in wall time. Do not
  predict a start-up gain from fewer such functions.
- **Debug a cryptic compile or typing error with `NUMBA_DISABLE_JIT=1`**: the plain-Python traceback points at the
  real line.

To make the solver faster, or to judge a change for speed, use the `measure-speed` skill.
