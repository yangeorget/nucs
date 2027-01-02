# The compiled code

This document gives the rules that keep the compiled search fast, and the tests that check them: no reference counts, no
test for negative indices, functions called by address, and a mode with no compiler. The skill
`write-numba-friendly-python-code` gives the procedure to write a compiled function.

## No reference counts

NRT is the runtime of Numba that counts the references to each array. An inlined helper (`inline="always"`) increments
the count of each array that it gets, and decrements it at its end: Numba inlines its own code, and the counts come with
the arguments. These counts stay in the machine code as calls, which push the live values to the stack, and the source
does not show them.

So the search is compiled with the option `_nrt=False` of Numba: the two `run_search_loop`, the two propagation loops,
all the functions that they call (`branch`, `backtrack`, `utrail_undo`, `learn_and_backjump`, the conflict analysis...),
and `compute_domains_*` of all the propagators but four. The measurements are in three entries: [the propagation
loop](experiments.md#the-propagation-loop-without-reference-counts), [the conflict
analysis](experiments.md#the-conflict-analysis-without-reference-counts) and [the full
search](experiments.md#the-full-search-without-reference-counts).

`nucs/numba_helper.py` has two decorators:

- **`njit_no_refcount`** is for a function that the search calls and that is not inlined.
- **`njit_allocating`** is for a function that makes arrays, and that a function without NRT calls: `argsort_large`, and
  the two checks of the debug mode of `LcgSolver`. It is necessary: a function with no option gets the one of the first
  function that calls it, and then does not compile.

### The two rules

1. **A function without NRT cannot make an array, and cannot read a typed list.** Else it does not compile: "NRT
   required but not enabled". An assignment of a slice (`a[i:j] = b[k:l]`) makes an array too, because Numba first
   copies the source: write a loop.
2. **Each compiled function that it calls must be inlined, or have one of the two decorators.** Without them, the
   compiled code of the callee depends on the first function that called it, and the cache keeps it: the counts can come
   back in the search. Nothing fails, and the speed of the search then depends on the history of the cache.

`tests/test_numba_helper.py` checks the second rule: it goes through the callees of the loops and of each propagator,
and fails on a function that is not inlined and has no decorator. Three more tests look at the machine code, and fail
when the propagation loops or the conflict analysis have a call that counts (`assert_compiled_without_refcounts`).
`_nrt` is a private option, so NuCS needs one exact version of Numba, and the tests fail when a new version does not
read the option.

### The consequences

- **A search loop returns only a status.** It cannot make the array of a solution, so `_next_solution` copies the
  solution from the domains.
- **The propagators and the heuristics are called [by address](#functions-are-values)**, not through a typed list.
- **Five propagators keep NRT**, because they make arrays at each call: `bin_packing_load`, `cumulative`,
  `cumulative_energy`, `cumulative_var` and `disjunctive`.
- **The explain functions keep it too**: without the counts, `fzn-nucs -f` takes the same time.

## Unsigned indices

In Python, `a[-1]` is the last cell. So for each access `a[i]` with a signed index, Numba adds a test:
`i + n if i < 0 else i`. LLVM removes the test when it knows that `i` is not negative: the variable of a `range`, a
value of a `uint32` array (`offsets`, `propagator_variables`), or an index after the test `i >= 0`. It does not know the
sign of a value of an `int32` array: the queue, `triggers`, the two trails and the learned clauses.

Three rules remove these tests:

- **Cast at the access, and only there: `a[np.uint64(i)]`.** The cast costs nothing. Do not compute with its result: in
  Numba and in NumPy, `uint64 + int64` gives a `float64`.
- **Write `i < 0`, not `i == -1`, to find the end of a list.** After this test, LLVM knows the sign of `i` with no cast.
- **Give an unsigned view to a block of indices: `prop_state.view(np.uint32)`.** Most propagators use the variable of a
  `range` and need nothing. `alldifferent` and `gcc` follow links that they store in their state block: with the view,
  LLVM knows the sign of each one, and the code of the algorithm does not change.

`tests/solvers/backtrack/test_bc_algorithm.py` counts these tests in the compiled propagation loop. One stays: the end
of a slice.

**An index that is negative by mistake reads outside of the array.** Without the JIT, NumPy stops with an error, so run
the tests with `NUMBA_DISABLE_JIT=1` after a change to an index. For the same reason, `is_vacuous_gcc` refuses a domain
that is not inside the values of the constraint.

The search does not change, and the gain is the largest where the propagators are short
([measurements](experiments.md#unsigned-indices-in-the-engine)).

## Functions are values

The search calls the propagators, the heuristics and the consistency algorithms by their id. Each registry compiles its
functions against one fixed signature (`SIGN_*`), `addresses_from_functions` puts the addresses of the compiled
functions in an array, and `function_at` makes a function from an address. A new propagator or a new heuristic is one
more entry in a table, and the compiled search does not change.

`addresses_from_functions` compiles only the algorithms that the problem uses, so the start of a solver does not pay for
the others.

**An exception goes up to the caller.** Numba makes two addresses for a compiled function. NuCS uses the one that
follows the calling convention of Numba (`jit_addr`): each call returns a status, so an exception in a propagator, a
heuristic or an explain function stops the search, and `solve()` raises it. The other one (`c_addr`) is the address of a C
wrapper, which has no status: it prints the exception and returns 0. The search then continues, and takes this 0 as
a failure, as "no trigger" or as an empty explanation, so it gives wrong answers.

## Without the JIT

Everything must also run with `NUMBA_DISABLE_JIT=1`, which runs the code as plain Python: for the debugger, for the
coverage, and for the errors that the compiled code does not show, such as a wrong index. In this mode,
`addresses_from_functions` gives the list of the Python functions, and `function_at` reads it. Do not use something that
only Numba can run, unless there is another path for this mode.
