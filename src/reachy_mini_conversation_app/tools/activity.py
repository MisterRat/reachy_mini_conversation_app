"""Cooking together, games, language practice (local-first fork); offered once switched on in Studio."""

import logging
from typing import Any

from reachy_mini_conversation_app.prompts import get_session_language
from reachy_mini_conversation_app.activities import KINDS
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class Activity(Tool):
    """Start, follow and end an activity."""

    name = "activity"
    description = (
        "Things to do together: cooking a recipe step by step, trivia, twenty questions, rock paper scissors, "
        "practising a language. Use action 'start' with kind when they want one ('help me cook pancakes', 'let's play "
        "a game', 'quiz me about space', 'let me practise Spanish'); its answer tells you how it goes. 'stop' when "
        "they have had enough. 'status' when you lost track. Cooking: 'next', 'back'. Trivia: 'answer'. Twenty "
        "questions: 'asked'. Rock paper scissors: 'play'."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "stop", "status", "next", "back", "answer", "asked", "play"],
            },
            "kind": {"type": "string", "enum": list(KINDS), "description": "For start."},
            "title": {"type": "string", "description": "Cooking, start: the dish."},
            "ingredients": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Cooking, start: each with its amount, for the number of people.",
            },
            "steps": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Cooking, start: the whole recipe, one thing to do in each, with times and heat.",
            },
            "topic": {"type": "string", "description": "Trivia or practice, start: what about (optional)."},
            "rounds": {"type": "integer", "description": "Trivia, start: how many questions (default 10)."},
            "language": {"type": "string", "description": "Practice, start: the language, in English."},
            "level": {"type": "string", "description": "Practice, start: beginner, intermediate or advanced."},
            "correct": {"type": "boolean", "description": "Trivia, answer: whether they were right."},
            "player": {"type": "string", "description": "Trivia, answer: who, when several play."},
            "move": {"type": "string", "enum": ["rock", "paper", "scissors"], "description": "Theirs, for play."},
        },
        "required": ["action"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Do one action."""
        action = str(kwargs.get("action") or "")
        logger.info("Tool call: activity action=%s kind=%s", action, kwargs.get("kind"))
        if deps.activities is None:
            return {"error": "Activities aren't possible right now."}
        try:
            return dict(deps.activities.do(action, kwargs, get_session_language()))
        except (TypeError, ValueError):
            return {"error": "Give rounds as a number."}
