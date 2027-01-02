# State block: `get_state_<name>`, `reports_changes` and `guarded`

`compute_domains` gets `prop_state`, which is its part of one int32 array that the solver owns. This part is empty,
unless the propagator declares a size:

```python
def get_state_<name>(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    # plain Python, called one time for each propagator when the problem is initialized
    # returns (trailed_nb, hint_nb): a trailed prefix, then a hint suffix that is not trailed, in one block
```

[design/propagators.md](../../../../design/propagators.md#the-state-block) describes what the engine does with the
block, the reports and the guards, and gives the reasons for the rules below.

Give each cell a module constant whose comment tells the part of the block where the cell is, as
`counts.py` does for the `count_*` propagators:

```python
STATE_LIVE_NB = 0  # trailed: how many x_i are still undetermined
STATE_COUNT_MIN = 1  # trailed: how many x_i are already fixed to a
STATE_LIVE_SET_REPORT = 2  # the engine's change-report cell, which must be the first cell of the hint suffix
STATE_LIVE = 3  # the live permutation
```

## Types of cell

- **Scratch** (hint suffix): it replaces an `np.empty` or `np.zeros` in each call, which would cost time at each
  fixpoint. Write all of it before you read it. `gcc` has one.
- **Hint** (hint suffix): it stays from one call to the next, but the trail does not restore it. Thus it contains the
  value of the last call, from *any* node. Keep in it only values that stay valid when they are old: an old value can
  cost time, but it must not make a wrong result. `alldifferent` starts its sort permutations from a hint. This is safe,
  because an old permutation is still a permutation. One exception: a propagator that is only for redundant constraints
  can count its useless calls there, and skip some ([Hint cells](../../../../design/propagators.md#hint-cells)).
- **State for each node** (trailed prefix): the trail saves and restores it as a domain bound, so a node reads the
  value that it wrote. Each trailed cell adds trail entries, so keep the prefix small. The `count_*` propagators
  keep the size of a live set and a count there. `lexleq` and `relation` also have trailed cells.

## Change reporting: `reports_changes=True`

When many calls narrow nothing, the engine can skip its write-back scan, but only when the propagator tells it. To do
this, register with `reports_changes=True`, and keep the report cell. This cell is the first cell of the hint suffix,
`prop_state[trailed_nb]`, so `hint_nb` must be 1 or more: else the init of the problem raises a `ValueError`. When the
report cell is the only state, as in `sum_eq_c`, give no `get_state_fct`: the default reserves the cell. When the
block has no trailed cell, the index of the report cell is `STATE_REPORT` (`nucs/constants.py`); else, define a
constant in the module.

- Before each call, the engine sets the cell to 1 ("changed"). It reads the cell only when the call returns
  `PROP_CONSISTENCY`. Write 0 only when the call narrowed no domain, as `sum_eq_c_propagator.py` does.
- **A wrong 0 removes a pruning, and nothing tells you.** The search then explores more nodes. It can also give a
  wrong answer, when the removed write was the one that made the node fail. If you do not write the cell, you only
  lose the time of the scan. Thus, when you are not sure, keep the 1.
- `assert_compute_domains` checks the report at each call of your test cases.

## Guards: `guarded=True`

A guard removes a call; a change report only makes a call cheaper. Use guards when most calls come from a change of a
bound that cannot matter: `neq` can filter only when a variable is bound, or when its forbidden value becomes a bound.
They do not help when each new bound needs a new support (`relation`, `alldifferent`): then each change needs a call.
The module `nucs/propagators/guards.py` has the functions, the rule and two forms that are easy to prove.

- Register with `guarded=True`. The engine adds two cells for each variable at the end of the block: do not count them
  in `get_state_<name>`, and never write them directly.
- The triggers must have each event that can make a call useful. The guards then remove the calls that are not useful.
- Write the guards only in a call that changes nothing. After another call, an old guard stays, so it must be correct
  too. When it is not, for example because the boolean of a reification is now fixed, clear it (`clear_guard`).
- Write the guards of all the variables in the same call, each time: a new guard of `y` with an old guard of `x` is not a
  proof. `comparisons.py` has the guard functions of the comparisons: each one gets the status of the call, returns it,
  and writes nothing when the call decided something.
- **A wrong guard gives a wrong answer, and nothing tells you.** Check the guards with
  `assert_guards_are_sound(compute_domains_<name>, root, parameters)`, which looks at all the pairs of nested boxes of
  a small root, also after a backtrack. A small root can miss a case that needs larger domains: break each rule, and
  add a direct test when no test fails (`test_guards.py::test_guards_after_a_backtrack`).
- The engine does not use the guard of a variable that the propagator has more than once.
- A test that calls `compute_domains_<name>` directly must give a block with the cells of the guards (`get_state_sz`):
  with the JIT, a write outside of the block gives no error.

### Local guards: `local_guards=True`

Use local guards when the guards of a variable depend on the domain of another one: in `l_i = v`, the variables of `l`
that matter depend on the domain of `i`. They are valid in the node of the call and below it. `element_l_eq` is the
example.

- The engine adds one trailed cell, the last one of the trailed prefix: do not count it in `get_state_<name>`. It sets it
  to 0 before each call, and a backtrack over a call gives 0. The guards are used only while it is 1.
- In each call that returns `PROP_CONSISTENCY`, also when it narrowed a domain, write the guards for the domains that the
  call leaves, then write 1 in the cell. `assert_guards_are_sound` checks that you do.
- Give no guard to the variables that the other guards depend on: each of their changes must make a call.
- When the list is long, do not write all the guards at each call: remember the few variables that have a guard, and give
  the guard that accepts all (`guard_nothing`) to the others one time.
- Do not add guards to a propagator whose call is cheap: on `element_l_eq_alldifferent`, 37% fewer calls gave no speed.

## Rules

- **When the block is set to 0.** The solver allocates the array with zeros. At each reset to the root (solver
  init, the start of each search, each restart, each `OPTIM_RESET`), it sets the trailed prefix to 0 again, and a
  backtrack restores it. Nothing sets the hint suffix to 0 again. If a call needs an empty hint or scratch cell,
  clear it in `compute_domains`.
- **A warm start does not limit the work.** `argsort_into_warm` costs the number of inversions since the previous
  call. This number is small after a decision, but it is O(n²) after a jump. For this reason, `argsort_into` keeps
  its `np.argsort` path above `SORT_MAX_N`. If a hint is fast only when the calls are near in the search, keep a
  path that does not use it.
- **Give the reason for each cell in the docstring of `get_state_<name>`**: why the cell is trailed, or why it is
  safe that it is not. See `get_state_alldifferent`, `get_state_gcc` and `get_state_change_report`. A wrong claim that a
  cell needs no trail makes a bug that is difficult to reproduce: the search finds different solutions, as a
  function of the path that it took to a node.

## Tests

- **A trailed live set, or another trailed state** (the scan positions of `lexleq`):
  `assert_live_set_is_sound(compute_domains_<name>, domains, parameters, rng, backtrack)` makes a sequence of
  narrowings. With `backtrack=True`, it also restores the trailed prefix. At each step, it makes sure that the warm
  block and a new block give the same status, bounds and change report. See `tests/propagators/test_count_eq.py`.
- **Change reporting** needs no other test: `assert_compute_domains` checks it.
- **Guards**: `assert_guards_are_sound`, see above, and `tests/propagators/test_neq.py`.
