% Keep cumulative native: NuCS has one propagator for constant durations, demands and capacity (timetabling + energetic
% reasoning), one for variable durations only, and one where all of them are variables (timetabling).
predicate nucs_cumulative(
  array [int] of var int: s,
  array [int] of int: d,
  array [int] of int: r,
  int: b,
);

% Variable durations, but fixed demands and capacity: NuCS's variable-duration cumulative propagator
% (compulsory parts use each task's minimum duration).
predicate nucs_cumulative_var(
  array [int] of var int: s,
  array [int] of var int: d,
  array [int] of int: r,
  int: b,
);

% All are variables. A demand is often 0..1: the task runs on this resource or not.
predicate nucs_cumulative_general(
  array [int] of var int: s,
  array [int] of var int: d,
  array [int] of var int: r,
  var int: b,
);

predicate fzn_cumulative(
  array [int] of var int: s,
  array [int] of var int: d,
  array [int] of var int: r,
  var int: b,
) =
  if forall (i in index_set(d)) (is_fixed(d[i]))
    /\ forall (i in index_set(r)) (is_fixed(r[i]))
    /\ is_fixed(b) then
    nucs_cumulative(
      s,
      [fix(d[i]) | i in index_set(d)],
      [fix(r[i]) | i in index_set(r)],
      fix(b),
    )
  elseif forall (i in index_set(r)) (is_fixed(r[i])) /\ is_fixed(b) then
    nucs_cumulative_var(
      s,
      d,
      [fix(r[i]) | i in index_set(r)],
      fix(b),
    )
  else
    let {
      set of int: tasks = {i | i in index_set(s) where ub(r[i]) > 0 /\ ub(d[i]) > 0},
    } in
    if card(tasks) == 0 then
      true
    else
      nucs_cumulative_general(
        [s[i] | i in tasks],
        [d[i] | i in tasks],
        [r[i] | i in tasks],
        b,
      )
    endif
  endif;
