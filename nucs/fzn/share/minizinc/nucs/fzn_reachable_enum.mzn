% As fzn_reachable_int.mzn, for the version of reachable whose nodes are in any index set.
include "fzn_connected.mzn";

predicate fzn_reachable(
  array [int] of int: from,
  array [int] of int: to,
  var int: root,
  array [int] of var bool: ns,
  array [int] of var bool: es,
) =
  ns[root] /\ fzn_connected(from, to, ns, es);
