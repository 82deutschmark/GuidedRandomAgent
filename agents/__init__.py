# agents/__init__.py

from typing import Type, cast

from dotenv import load_dotenv

from .agent import Agent, Playback
from .recorder import Recorder
from .swarm import Swarm
# Import your new agent class here
from .templates.llm_agents import LLM, FastLLM, GuidedLLM, ReasoningLLM
from .templates.random_agent import Random
from .templates.reasoning_agent import ReasoningAgent
from .templates.guided_random_agent import GuidedRandom
# from .templates.smolagents import SmolCodingAgent, SmolVisionAgent

load_dotenv()

# This automatically discovers most direct subclasses of Agent.
AVAILABLE_AGENTS: dict[str, Type[Agent]] = {
    cls.__name__.lower(): cast(Type[Agent], cls)
    for cls in Agent.__subclasses__()
    if cls.__name__ != "Playback"
}

# Add all the recording files as valid agent names
for rec in Recorder.list():
    AVAILABLE_AGENTS[rec] = Playback

# --- THIS IS THE CRITICAL FIX ---
# Manually and explicitly register the GeminiAgent. This is the most reliable method.

AVAILABLE_AGENTS["guidedrandom"] = GuidedRandom
# -------------------------------

# This part is slightly redundant now because of the list comprehension above,
# but we'll leave it for clarity and to ensure other agents are registered correctly.
AVAILABLE_AGENTS["reasoningagent"] = ReasoningAgent

# The __all__ list makes the classes available for import elsewhere.
# Add GeminiAgent to it.
__all__ = [
    "Swarm",
    "Random",
    "LLM",
    "FastLLM",
    "ReasoningLLM",
    "GuidedLLM",
    "ReasoningAgent",
    # "SmolCodingAgent",
    # "SmolVisionAgent",
    "Agent",
    "Recorder",
    "Playback",
    # Add your new agent here
    "GuidedRandom"
    "AVAILABLE_AGENTS",
]