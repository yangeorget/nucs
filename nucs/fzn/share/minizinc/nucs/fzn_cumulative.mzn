% Keep cumulative native. All the arguments can be variables. A demand is often 0..1: the task runs on this resource or
% not.
predicate nucs_cumulative(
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
  let {
    set of int: tasks = {i | i in index_set(s) where ub(r[i]) > 0 /\ ub(d[i]) > 0},
  } in
  if card(tasks) == 0 then
    true
  else
    nucs_cumulative(
      [s[i] | i in tasks],
      [d[i] | i in tasks],
      [r[i] | i in tasks],
      b,
    )
  endif;
