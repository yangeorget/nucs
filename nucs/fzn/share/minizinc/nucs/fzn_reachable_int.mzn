% All the selected nodes are reachable from the root by the selected edges, in the two directions: the subgraph is
% connected, and the root is selected.
include "fzn_connected.mzn";

predicate fzn_reachable(
  int: N,
  int: E,
  array [int] of int: from,
  array [int] of int: to,
  var int: root,
  array [int] of var bool: ns,
  array [int] of var bool: es,
) =
  ns[root] /\ fzn_connected(from, to, ns, es);
