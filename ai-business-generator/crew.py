import re
import time

from crewai import Crew, Process, Task

from agents import (
    competitor_agent,
    idea_generator_agent,
    marketing_agent,
    market_research_agent,
)
from rag.retriever import get_rag_context
from tasks import create_tasks


class CrewRateLimitError(RuntimeError):
    pass


def _extract_retry_seconds(message: str, default_seconds: int = 20) -> int:
    match = re.search(r"try again in\\s+([0-9]+(?:\\.[0-9]+)?)s", message, flags=re.IGNORECASE)
    if not match:
        return default_seconds
    try:
        return int(float(match.group(1)))
    except ValueError:
        return default_seconds


def _is_rate_limit_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "rate_limit" in message or "ratelimiterror" in message


def _run_with_retry(crew: Crew, max_retries: int) -> str:
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return str(crew.kickoff())
        except Exception as exc:
            last_error = exc
            if not _is_rate_limit_error(exc):
                raise

            wait_seconds = _extract_retry_seconds(str(exc))
            if attempt >= max_retries:
                raise CrewRateLimitError(
                    f"Groq rate limit reached. Please wait about {wait_seconds} seconds and try again."
                ) from exc
            time.sleep(wait_seconds + 1)

    if last_error:
        raise last_error
    raise CrewRateLimitError("Unknown crew error")


def _run_one_shot_fallback(niche: str, rag_context: str, max_retries: int = 4) -> str:
    fallback_task = Task(
        description=(
            f"Create one concise startup report for {niche} with these sections only: "
            "Market Snapshot (5 bullets), Startup Concept (3 bullets), Competitor Gaps (3 bullets), "
            "Business Model (5 bullets), 30-day Go-To-Market (Week1-4), and 5 KPIs. "
            "Keep whole answer <=350 words. "
            f"Use this RAG context if relevant: {rag_context}"
        ),
        agent=idea_generator_agent,
        expected_output="Single compact startup report.",
    )

    fallback_crew = Crew(
        agents=[idea_generator_agent],
        tasks=[fallback_task],
        process=Process.sequential,
        verbose=False,
    )
    return _run_with_retry(fallback_crew, max_retries=max_retries)


def run_crew(niche: str, max_retries: int = 4):
    rag_context = get_rag_context(query=f"market analysis, startup opportunities, and strategy for {niche}")
    tasks = create_tasks(niche=niche, rag_context=rag_context)

    crew = Crew(
        agents=[
            market_research_agent,
            competitor_agent,
            marketing_agent,
        ],
        tasks=tasks,
        process=Process.sequential,
        verbose=False,
    )

    try:
        return _run_with_retry(crew, max_retries=max_retries)
    except CrewRateLimitError:
        # Final safety net: one-shot report to reduce call volume drastically.
        return _run_one_shot_fallback(niche=niche, rag_context=rag_context, max_retries=max_retries)