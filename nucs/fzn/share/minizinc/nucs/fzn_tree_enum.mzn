% Keep tree native so NuCS uses its bounds-consistent tree propagator, instead of the decomposition of the standard
% library, with a parent and a distance for each node.
%
% The propagator has no root: the root is only a node that is selected. fzn_connected.mzn tells why the first label of
% the nodes is a parameter.
predicate nucs_tree(
  array [int] of int: from,
  array [int] of int: to,
  int: offset,
  array [int] of var bool: ns,
  array [int] of var bool: es,
);

predicate fzn_tree(
  array [int] of int: from,
  array [int] of int: to,
  var int: root,
  array [int] of var bool: ns,
  array [int] of var bool: es,
) =
  ns[root] /\ nucs_tree(from, to, min(index_set(ns)), ns, es);
