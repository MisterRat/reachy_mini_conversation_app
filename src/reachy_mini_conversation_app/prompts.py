"""Resolve active profile prompts, voice and language settings."""

import os
import logging
from pathlib import Path

from reachy_mini_conversation_app.config import HF_SPEECH_LANGUAGES, config, get_default_voice
from reachy_mini_conversation_app.name_mode import NAME_ENV
from reachy_mini_conversation_app.profile_store import (
    DEFAULT_PROFILE_NAME,
    ProfileDefinition,
    ProfileFormatError,
    read_profile,
    canonical_profile_name,
    read_packaged_default_profile,
)
from reachy_mini_conversation_app.profile_voices import read_profile_voice


logger = logging.getLogger(__name__)

# What holds for every personality ("always use short sentences"), written by Studio.
GLOBAL_PROMPT_FILE = "global_prompt.txt"

DEFAULT_GREETING_PROMPT = (
    "Start the conversation now with a brief, spontaneous greeting in character. "
    "Keep it to one sentence, invite the user in naturally, and vary the wording each time."
)


def _active_profile() -> ProfileDefinition:
    return read_profile(config.REACHY_MINI_CUSTOM_PROFILE)


def get_session_language() -> str:
    """Return the language saved for the active profile, else the one saved for all profiles."""
    profile_name = canonical_profile_name(config.REACHY_MINI_CUSTOM_PROFILE)
    return config.PROFILE_LANGUAGES.get(profile_name, config.REALTIME_TRANSCRIPTION_LANGUAGE)


def read_global_prompt(instance_path: str | Path | None = None) -> str:
    """Return the instructions that go before every personality's own ("" = none)."""
    folder = instance_path or config.INSTANCE_PATH
    if not folder:
        return ""
    try:
        return (Path(folder) / GLOBAL_PROMPT_FILE).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeError) as exc:
        logger.warning("Couldn't read %s: %s", GLOBAL_PROMPT_FILE, exc)
        return ""


def get_session_instructions(instance_path: str | Path | None = None) -> str:
    """Return the global instructions, then the active profile's, then its language."""
    selected_profile = config.REACHY_MINI_CUSTOM_PROFILE
    profile_name = selected_profile or DEFAULT_PROFILE_NAME
    answers_to: tuple[str, ...] = ()
    try:
        profile = _active_profile()
        instructions = profile.instructions.strip()
        answers_to = profile.answers_to
    except (FileNotFoundError, ProfileFormatError) as exc:
        logger.warning("Failed to load profile %r: %s", profile_name, exc)
        instructions = ""

    if not instructions and selected_profile and selected_profile != DEFAULT_PROFILE_NAME:
        logger.warning("Using bundled default instructions because profile %r is incomplete", selected_profile)
        try:
            instructions = read_packaged_default_profile().instructions.strip()
        except (FileNotFoundError, ProfileFormatError) as exc:
            raise RuntimeError("Default profile has no usable instructions") from exc
    if not instructions:
        raise RuntimeError("Default profile has no usable instructions")

    if global_prompt := read_global_prompt(instance_path):
        instructions = f"{global_prompt}\n\n{instructions}"

    # The backend forces speech recognition and synthesis to this language, but not the model's replies.
    language = get_session_language()
    if language != "auto":
        language_name = next(
            (choice.name for choice in HF_SPEECH_LANGUAGES if choice.code == language),
            f"the language with ISO 639-1 code {language!r}",
        )
        instructions = (
            f"{instructions}\n\nSpeak only {language_name}, starting with your first greeting, "
            "whatever language these instructions are written in."
        )

    if answers_to:
        instructions = f"{instructions}\n\n{other_spellings_note(answers_to)}"

    # What Reachy remembers is kept with each person (face recognition tells it who
    # is there, with what it knows about them): no memory about "the user" here.
    return instructions


def other_spellings_note(answers_to: tuple[str, ...] | list[str], name: str | None = None) -> str:
    """Tell the model that the other spellings of its name are its name, so it doesn't correct anyone."""
    name = name if name is not None else os.environ.get(NAME_ENV, "").strip()
    yours = f"your name ({name})" if name else "your name"
    spellings = ", ".join(f'"{a}"' for a in answers_to)
    return (
        f"What people say reaches you through speech recognition, which sometimes writes {yours} as "
        f"{spellings}. When you see one of these, the person said your name correctly: answer as you "
        "would to your name, and never correct them or mention how it was written."
    )


def get_session_voice(default: str | None = None) -> str:
    """Return the active profile's effective voice, or the backend default.

    The instance-local override wins over the voice the profile document
    authors; see :mod:`profile_voices`.
    """
    fallback = get_default_voice() if default is None else default
    try:
        return read_profile_voice(config.REACHY_MINI_CUSTOM_PROFILE, config.INSTANCE_PATH) or fallback
    except (FileNotFoundError, ProfileFormatError, OSError, RuntimeError) as exc:
        logger.warning("Failed to load the active profile voice: %s", exc)
        return fallback


def get_session_greeting_prompt() -> str:
    """Return the active profile greeting prompt or the app default."""
    try:
        return _active_profile().greeting or DEFAULT_GREETING_PROMPT
    except (FileNotFoundError, ProfileFormatError) as exc:
        logger.warning("Failed to load the active profile greeting: %s", exc)
        return DEFAULT_GREETING_PROMPT
