# NuCS FlatZinc / MiniZinc adapter

This package lets you model in **MiniZinc** and solve with **NuCS**:

```bash
minizinc --solver nucs model.mzn
```

## How it works

MiniZinc flattens `model.mzn` into a `.fzn` file (a list of predicate calls) plus a `.ozn` output model.
The `fzn-nucs` executable (installed with NuCS) reads the `.fzn`, maps each builtin to a NuCS propagator,
solves with `BacktrackSolver`, and streams the FlatZinc solution format back to MiniZinc, which formats the
final output via `solns2out`/`.ozn`.

The globals library in `share/minizinc/nucs/` keeps the globals below native — either as a body-less
declaration or as a thin predicate delegating to a `nucs_`-prefixed one — so they reach NuCS's global
propagators instead of being decomposed into reified primitives. Two files give a cheaper decomposition instead
(see below):

```
all_different_int, arg_max_bool, arg_max_int, arg_min_bool, arg_min_int, array_int_union, array_opt_int_union,
at_least_int, at_most_int, bin_packing, bin_packing_capa, bin_packing_load, circuit, connected, count_eq,
count_geq, count_leq, cumulative, diffn, disjunctive, disjunctive_strict, exactly_int, global_cardinality,
global_cardinality_low_up, if_then_else_bool, if_then_else_int, if_then_else_var_bool, if_then_else_var_int,
increasing_int, inverse, lex_less_bool, lex_less_int, lex_lesseq_bool, lex_lesseq_int, member_int,
member_int_imp, member_int_reif, nvalue, reachable_enum, reachable_int, regular, seq_precede_chain_int,
strictly_increasing_int, subcircuit, table_bool, table_int, tree_enum, tree_int, value_precede_chain_int,
value_precede_int
```

`global_cardinality` keeps its native propagator only when its counts are fixed (then it is
`global_cardinality_low_up` with equal bounds, which also serves `global_cardinality_closed`), and
`seq_precede_chain_int` is redirected onto `value_precede_chain_int` over `1..ub(x)`.

`array_int_union` and `array_opt_int_union` are not native: NuCS has no set variables, so the standard `nosets.mzn`
makes each set an array of booleans. They make `array2set` and a set comprehension over variables with one reified
equality for each value in the domain of each element. The standard definition is a union of one singleton set for
each element, and it did not compile two of the five instances of 2025/gt-sort in 900 s.

A global not listed there still works: MiniZinc decomposes it into builtins NuCS supports. Linear and
`element` constraints are standard FlatZinc builtins and are emitted natively by MiniZinc.

## Registering the solver

`fzn-nucs` is installed as a console script when you `pip install nucs`, so it is on your `PATH`.

To make MiniZinc discover the solver, point `MZN_SOLVER_PATH` at this `share` directory:

```bash
export MZN_SOLVER_PATH=$(python -c "import nucs.fzn, os; print(os.path.join(os.path.dirname(nucs.fzn.__file__), 'share'))")
minizinc --solver nucs model.mzn
```

Alternatively, copy `share/nucs.msc` into a MiniZinc user solver directory (and edit `mznlib` to an
absolute path to `share/minizinc/nucs`).

## Supported builtins

The `BUILTINS` registry in `builtins.py` dispatches these 124 FlatZinc builtins (the list is
checked against the registry by `tests/fzn/test_readme.py`, so it cannot drift):

```
all_different_int, array_bool_and, array_bool_and_imp, array_bool_element, array_bool_or,
array_bool_or_imp, array_int_element, array_int_maximum, array_int_minimum, array_var_bool_element,
array_var_int_element, bool2int, bool_and, bool_and_imp, bool_clause, bool_clause_imp, bool_eq,
bool_eq_imp, bool_eq_reif, bool_ge_imp, bool_ge_reif, bool_gt_imp, bool_gt_reif, bool_le, bool_le_imp,
bool_le_reif, bool_lin_eq, bool_lin_le, bool_lt, bool_lt_imp, bool_lt_reif, bool_not, bool_or, bool_or_imp,
bool_xor, bool_xor_imp, count_eq, count_geq, count_leq, decreasing_int, fzn_all_different_int,
fzn_count_eq, fzn_count_geq, fzn_count_leq, fzn_decreasing_int, fzn_global_cardinality_low_up,
fzn_increasing_int, fzn_lex_less_int, fzn_lex_lesseq_int, fzn_nvalue, fzn_strictly_decreasing_int,
fzn_strictly_increasing_int, fzn_value_precede_chain_int, fzn_value_precede_int, global_cardinality_low_up,
increasing_int, int_abs, int_div, int_eq, int_eq_imp, int_eq_reif, int_ge, int_ge_imp, int_ge_reif, int_gt,
int_gt_imp, int_gt_reif, int_le, int_le_imp, int_le_reif, int_lin_eq, int_lin_eq_imp, int_lin_eq_reif,
int_lin_ge, int_lin_ge_reif, int_lin_le, int_lin_le_imp, int_lin_le_reif, int_lin_ne, int_lin_ne_imp,
int_lin_ne_reif, int_lt, int_lt_imp, int_lt_reif, int_max, int_min, int_mod, int_ne, int_ne_imp,
int_ne_reif, int_plus, int_times, lex_less_int, lex_lesseq_int, nucs_bin_packing_load, nucs_circuit,
nucs_connected, nucs_cumulative, nucs_cumulative_general, nucs_cumulative_var, nucs_diffn,
nucs_disjunctive, nucs_if_then_else_bool, nucs_if_then_else_int, nucs_if_then_else_var_bool,
nucs_if_then_else_var_int, nucs_inverse, nucs_maximum_arg_int, nucs_member_int, nucs_member_int_imp,
nucs_member_int_reif, nucs_minimum_arg_int, nucs_regular, nucs_subcircuit, nucs_table_int, nucs_tree,
nvalue, set_in, set_in_imp, set_in_reif, strictly_decreasing_int, strictly_increasing_int,
value_precede_chain_int, value_precede_int
```

Anything else raises a clear `FznUnsupportedError` naming the constraint. Coverage grows by adding one
entry to `nucs/fzn/builtins.py`.

### Known limitations

- NuCS domains are intervals: a non-contiguous set domain (`var {1, 3, 5}`) is bounded to its enclosing
  interval plus a `member` constraint for the holes. Filtering is bound-consistent throughout.
- No float constraints. `var set` is rewritten into an array of `var bool` by the standard `nosets.mzn`,
  which the library includes, so set models flatten rather than fail — but a set over a large universe
  blows up into a big boolean encoding.
- Boolean output variables are printed as `true`/`false`.
- Unbounded `var int` declarations fall back to a wide finite interval.
- `-t` (time limit) stops the search at its next node once the budget is spent, including between two
  solutions. MiniZinc enforces its own limit with SIGTERM, which does the same. Either way the run still
  prints its best solution, `=====UNKNOWN=====` when it has none, and its statistics.
