"""WakeSym: Candidate-centric permutation-invariant multi-agent wake routing."""

from wakesym.prompt import (
    SYS_SYM,
    build_sym_user_json,
    build_sym_user_payload,
    verify_permutation_invariance,
)

__all__ = [
    "SYS_SYM",
    "build_sym_user_json",
    "build_sym_user_payload",
    "verify_permutation_invariance",
]
__version__ = "0.1.0"
