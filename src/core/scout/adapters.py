"""
Concrete scout parts:

- HermesReportSource (Adapter): wraps NousResearch's `hermes-agent` AIAgent, an
  unpinned git dependency, behind the small ReportSource interface so the
  engine never imports it and tests can use a fake.
- LLMItemExtractor: asks an LLM to turn a report into a JSON list of items.
"""

import asyncio
import json
import logging
import os
from typing import Optional

from agno.agent import Agent

from src.core.settings import get_settings
from src.utils.model_builder import build_model

logger = logging.getLogger(__name__)


class HermesReportSource:
    """Runs a Hermes AIAgent (web search via Tavily) and returns its report.

    `prompt_template` receives `{name}` and `{query}`; `function_name` is the
    TensorZero function the agent's model is routed through.
    """

    def __init__(self, prompt_template: str, *, function_name: str):
        self.prompt_template = prompt_template
        self.function_name = function_name

    async def fetch_report(self, subject_name: str, query: str) -> Optional[str]:
        settings = get_settings()
        if settings.tavily_api_key:
            os.environ["TAVILY_API_KEY"] = settings.tavily_api_key  # read by hermes-agent's search tool
        logger.info("Running Hermes Agent scouting task for '%s'...", subject_name)
        try:
            from run_agent import AIAgent  # provided by the hermes-agent package

            # build_model routes through TensorZero only when LLM_BASE_URL points at it,
            # exactly like every other agent (a raw provider would reject the id).
            model = build_model(self.function_name)
            agent = AIAgent(
                model=model.id,
                quiet_mode=True,
                base_url=model.base_url or settings.llm_base_url,
                api_key=model.api_key or settings.llm_api_key,
                skip_context_files=True,
                skip_memory=True,
            )
            prompt = self.prompt_template.format(name=subject_name, query=query)
            loop = asyncio.get_running_loop()
            report = await loop.run_in_executor(None, agent.chat, prompt)
            logger.info("Hermes Agent finished '%s': %d chars.", subject_name, len(report or ""))
            return report
        except Exception as exc:
            logger.error("Error running Hermes Agent for '%s': %s", subject_name, exc, exc_info=True)
            return None


def _strip_code_fence(text: str) -> str:
    if not text.startswith("```"):
        return text
    lines = text.split("\n")
    if lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


class LLMItemExtractor:
    """`prompt_template` receives `{report}`; the model must answer with a JSON
    array of {title, content, published_at, source_url}."""

    def __init__(self, prompt_template: str, *, function_name: str):
        self.prompt_template = prompt_template
        self.function_name = function_name

    async def extract(self, report: str) -> list[dict]:
        if not report or not report.strip():
            return []
        try:
            agent = Agent(
                model=build_model(self.function_name),
                instructions=[
                    "You are a structured data extractor.",
                    "Always return ONLY the JSON block. Do not include markdown code block syntax "
                    "(like ```json). Just the raw json text.",
                ],
            )
            response = await agent.arun(self.prompt_template.format(report=report))
            text = _strip_code_fence(response.content.strip() if response and response.content else "")
            items = json.loads(text)
            return items if isinstance(items, list) else []
        except Exception as exc:
            logger.error("Failed to parse items from scout report: %s", exc)
            return []
