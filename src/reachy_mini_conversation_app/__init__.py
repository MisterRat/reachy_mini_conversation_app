"""Nothing (for ruff)."""

from reachy_mini_conversation_app.local_first import apply_offline_defaults, keep_numpy_to_one_thread


# Before anything imports numpy.
keep_numpy_to_one_thread()
# Before any module reads its configuration from the environment.
apply_offline_defaults()
