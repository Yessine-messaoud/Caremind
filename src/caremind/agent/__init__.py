"""Agent: router + tools (rag_search, find_provider, read_label)."""

from caremind.agent.agent import CareAgent, LabelReadingUnavailableError
from caremind.agent.router import Router
from caremind.agent.tools import ToolBox
from caremind.config import Settings
from caremind.generation.llm import LLMClient
from caremind.retrieval.models import Retriever

__all__ = ["CareAgent", "LabelReadingUnavailableError", "Router", "ToolBox", "build_agent"]


def build_agent(retriever: Retriever, llm: LLMClient, settings: Settings) -> CareAgent:
    return CareAgent(
        router=Router(llm, settings.router_prompt_version),
        tools=ToolBox(retriever, settings),
        llm=llm,
        settings=settings,
    )
