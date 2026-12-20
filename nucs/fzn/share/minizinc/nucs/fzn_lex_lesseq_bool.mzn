% Keep the boolean lex_lesseq native, as the integer one. Booleans are 0/1 integer variables in NuCS, and the adapter
% absorbs bool2int into the variable of the boolean, so the arrays go to the lexleq propagator with no new variable.
include "fzn_lex_lesseq_int.mzn";

predicate fzn_lex_lesseq_bool(
  array [int] of var bool: xs :: promise_ctx_antitone,
  array [int] of var bool: ys :: promise_ctx_monotone,
) = fzn_lex_lesseq_int([bool2int(xs[i]) | i in index_set(xs)], [bool2int(ys[i]) | i in index_set(ys)]);
