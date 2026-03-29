from crewai import Task

from agents import (
    competitor_agent,
    idea_generator_agent,
    marketing_agent,
    market_research_agent,
)


OUTPUT_RULES = (
    "Keep response concise. "
    "Use short bullets/tables only. "
    "Hard cap: <=120 words unless a table is explicitly requested."
)


def create_tasks(niche: str, rag_context: str) -> list[Task]:
    shared_context = (
        f"Niche: {niche}\\n"
        f"{OUTPUT_RULES}\\n"
        "Use RAG evidence when relevant; if missing, label assumptions.\\n\\n"
        f"RAG Evidence:\\n{rag_context}\\n"
    )

    market_and_idea_task = Task(
        description=(
            f"For {niche}, produce: "
            "(1) market snapshot with 4 trends + 3 pains + 3 opportunities, "
            "(2) exactly 2 startup ideas, "
            "(3) choose 1 winner with 2 reasons.\\n\\n"
            f"{shared_context}"
        ),
        agent=market_research_agent,
        expected_output="Compact market snapshot + 2 ideas + selected winner.",
    )

    competition_and_model_task = Task(
        description=(
            "For the selected winner, provide: "
            "(1) top 3 competitors in a compact table (Offer, Pricing, Strength, Gap), "
            "(2) lean business model in 5 bullets (ICP, value prop, revenue, pricing, KPI).\\n\\n"
            f"{shared_context}"
        ),
        agent=competitor_agent,
        expected_output="Compact competitor table + 5-bullet business model.",
        context=[market_and_idea_task],
    )

    launch_plan_task = Task(
        description=(
            "Create final startup report with: "
            "(1) 30-day launch plan (Week 1-4 bullets), "
            "(2) channel table (3 channels), "
            "(3) 5 KPIs, "
            "(4) final 3-line executive summary.\\n\\n"
            f"{shared_context}"
        ),
        agent=marketing_agent,
        expected_output="Final concise startup report with launch plan and KPIs.",
        context=[market_and_idea_task, competition_and_model_task],
    )

    return [
        market_and_idea_task,
        competition_and_model_task,
        launch_plan_task,
    ]