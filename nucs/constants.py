###############################################################################
# __   _            _____    _____
# | \ | |          / ____|  / ____|
# |  \| |  _   _  | |      | (___
# | . ` | | | | | | |       \___ \
# | |\  | | |_| | | |____   ____) |
# |_| \_|  \__,_|  \_____| |_____/
#
# Fast constraint solving in Python  - https://github.com/yangeorget/nucs
#
# Copyright 2024-2026 - Yan Georget
###############################################################################
# Only the constants that several layers share are here; a constant of one module lives with it. An index constant
# starts with the name of the array that it indexes (DOMAIN_, BB_, CHOICEPOINT_, OFFSETS_, INFO_, STATS_IDX_).

# Domain bounds
DOMAIN_MIN = 0
DOMAIN_MAX = 1
DOMAIN_GROUND = 2

# The kinds of decisions that a domain heuristic returns. The heuristic only chooses the split; the solver applies it,
# so the bookkeeping is in one place. The parked alternatives are listed deepest first: this is the order of an
# enumeration.
DECISION_LE = 0  # explore [min, value], park [value + 1, max]
DECISION_GT = 1  # explore [value + 1, max], park [min, value]
DECISION_EQ = 2  # explore [value, value], park [min, value - 1] then [value + 1, max]

# The saved value of a variable that has none. The saved values are int64, so this value is outside the int32 domains.
SAVED_VALUE_NONE = -(1 << 62)

# The statuses that compute_domains returns.
PROP_INCONSISTENCY = 0
PROP_CONSISTENCY = 1
PROP_ENTAILMENT = 2

# The properties of each algorithm, in one word, so that a new property does not change SIGN_CONSISTENCY_ALG.
PROP_FLAG_IDEMPOTENT = 1  # one call reaches the fixpoint of the propagator
# The propagator writes 0 in the first hint cell of its state block when it wrote no domain, and the engine skips the
# scan. The engine sets the cell to 1 before each call.
PROP_FLAG_REPORTS_CHANGES = 2
PROP_FLAG_GUARDED = 4  # the propagator writes guards (nucs.propagators.guards) in the last cells of its state block
# The guards are valid only below the node of the call that wrote them. The last trailed cell of the state block tells if
# they are: the engine sets it to 0 before each call, and the undo trail logs this 0.
PROP_FLAG_LOCAL_GUARDS = 8
# The first hint cell of a state block with no trailed cell. A propagator with trailed cells has its own constant.
STATE_REPORT = 0
# Below this arity, a propagator has no live set: the two trailed cells cost more than the skipped variables save.
# Measured: 1.00x at 16 variables, 1.54-1.65x at 256; a count_leq_c of arity 3 was 5-8% slower with one.
LIVE_SET_MIN_ARITY = 16

# The indices of the bb array. The bound is solver state: it is not trailed, so the search applies it again to each
# choice point that it resumes.
BB_VARIABLE = 0  # -1 when not optimizing
BB_BOUND = 1  # the side of the domain to tighten
BB_VALUE = 2  # the best value so far
BB_WIDTH = 3

# Events
EVENT_NB = 3
EVENT_MASK_NB = 1 << EVENT_NB
EVENT_MASK_NONE = 0
EVENT_MASK_MIN = 1 << DOMAIN_MIN
EVENT_MASK_MAX = 1 << DOMAIN_MAX
EVENT_MASK_GROUND = 1 << DOMAIN_GROUND
EVENT_MASK_MIN_MAX = EVENT_MASK_MIN | EVENT_MASK_MAX
EVENT_MASK_MIN_MAX_GROUND = EVENT_MASK_MIN | EVENT_MASK_MAX | EVENT_MASK_GROUND

LOG_FORMAT = "[ %(asctime)s | %(processName)s | %(levelname)s ] %(name)s.%(funcName)s - %(message)s"
LOG_LEVEL_DEBUG = "DEBUG"
LOG_LEVEL_INFO = "INFO"
LOG_LEVEL_WARNING = "WARNING"
LOG_LEVEL_ERROR = "ERROR"
LOG_LEVEL_CRITICAL = "CRITICAL"
LOG_LEVELS = [LOG_LEVEL_DEBUG, LOG_LEVEL_INFO, LOG_LEVEL_WARNING, LOG_LEVEL_ERROR, LOG_LEVEL_CRITICAL]
