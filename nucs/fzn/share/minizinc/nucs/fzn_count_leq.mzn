% Keep count_leq native so NuCS uses its count_geq_c propagator
% instead of MiniZinc's int_eq_reif + int_lin_le decomposition.
% MiniZinc: count_leq(x, y, c) is c <= count(x, y), the form of count(x, y) >= c.
predicate fzn_count_leq(array[int] of var int: x, var int: y, var int: c);
