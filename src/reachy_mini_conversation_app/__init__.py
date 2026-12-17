"""Nothing (for ruff)."""

from reachy_mini_conversation_app.local_first import apply_offline_defaults


# Before any module reads its configuration from the environment.
apply_offline_defaults()
