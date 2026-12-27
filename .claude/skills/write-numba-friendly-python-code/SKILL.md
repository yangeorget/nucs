---
name: write-numba-friendly-python-code
description: Conventions for Numba-jitted code in NuCS — compile caching, what types jitted code may use, in-place array writes, no allocation, passing functions as values, inlining, and debugging compile errors. Use whenever writing or editing an @njit function under nucs/, or when a Numba typing or compilation error needs diagnosing. For speed work, use measure-speed.
---

# Write Numba-friendly Python code

Most of `nucs/` runs under `@njit`. In that code:

- **Decorate with `@njit(cache=True)`, or with `@njit_no_refcount` in the search (below).** The on-disk cache is what
  makes warm starts fast; never drop `cache=True`.
- **Clear the cache (`rm -rf .numba/cache`) when you change a constant that another module uses.** Numba compares
  only the date of the file of the function, so a cached caller keeps the old value, in the tests and in each run.
- **Use only typed NDArrays and scalars.** No `dict`, no exceptions, no `isinstance`, no strings other than literals.
- **Write array cells in place** (`domains[i, DOMAIN_MIN] = ...`). Never rebind a slot (`domains[i] = ...`): Numba
  cannot always type it.
- **In the engine, cast an index that comes from an `int32` array: `a[np.uint64(i)]`.** For a signed index, Numba adds a
  test for a negative index, and LLVM cannot remove it. Cast at the access only: `uint64 + int64` gives a `float64`.
  Do not cast the variable of a `range`, or an index that was tested with `i >= 0`: LLVM knows the sign. A propagator
  that stores indices in its state block gets an unsigned view of it instead: `prop_state.view(np.uint32)`, as in
  `alldifferent`. See `ARCHITECTURE.md`,
  [The engine reads its arrays with unsigned indices](../../../ARCHITECTURE.md#the-engine-reads-its-arrays-with-unsigned-indices).
- **Pass functions as addresses.** `addresses_from_functions` in `nucs/numba_helper.py` turns functions into addresses
  with `_get_wrapper_address`, and `function_at` gives back a typed callable at run time. Without the JIT, the two work
  on the Python functions. Use this mechanism for any new callable-typed parameter.
- **`inline="always"` is not free on a hot path.** Numba inlines at its own IR level and increfs and decrefs every
  array the inlined function takes; those calls survive into the machine code. Look with `inspect_llvm` on a fresh
  compilation — a dispatcher loaded from the cache has no IR.
- **The search does not count references: decorate with `@njit_no_refcount`** (`nucs/numba_helper.py`) each function
  that the search loops or a propagator call and that is not inlined, and each `compute_domains_*` that does not
  allocate. Such a function cannot make an array or use a typed list ("NRT required but not enabled"), and an assignment
  of a slice (`a[i:j] = b[k:l]`) makes one: write a loop. A function that must allocate, and that such a function calls,
  gets `@njit_allocating`. A function with no option gets the one of its first caller, and the cache keeps it.
  `tests/test_numba_helper.py` finds a missing decorator.
- **Do not allocate in a propagator or in the propagation loop.** An `np.empty` or `np.zeros` there is paid at each
  fixpoint. Put the working memory of a propagator in the hint suffix of its state block (`ARCHITECTURE.md`, [Propagator
  state](../../../ARCHITECTURE.md#propagator-state-a-solver-owned-block-per-propagator)). The
  [experiments](../../../design/experiments.md#scratch-memory-and-warm-sort-permutations-in-the-state-block) have the
  gain.
- **A new `@njit(cache=True)` function that a propagator calls costs about 0.2 s at the start of each process**, and
  nothing in the solve time. Make it `inline="always"`. This cost is for a callee of jitted code. It is not the cost
  of a function that the solver gets by its address from a warm cache (`get_triggers_*`, `compute_domains_*`): when
  #308 replaced 50 copies of `get_triggers_*` with one function, the A/B measured no difference in wall time. Do not
  predict a start-up gain from fewer such functions. A small callee costs less: `argsort_large` added 16 ms to the start
  of `queens_12` (#357). Measure it with the wall time of `ab_benchmark.py`.
- **Debug a cryptic compile or typing error with `NUMBA_DISABLE_JIT=1`**: the plain-Python traceback points at the
  real line.

To make the solver faster, or to judge a change for speed, use the `measure-speed` skill.
