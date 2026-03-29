from crewai import Agent
from utils.llm import llm


market_research_agent = Agent(
    role="Market Research Specialist",
    goal="Analyze market trends, TAM/SAM/SOM, customer pain points, and opportunities.",
    backstory="You are a startup ecosystem analyst who turns raw data into clear market insights.",
    llm=llm,
    verbose=True,
)

idea_generator_agent = Agent(
    role="Startup Idea Generator",
    goal="Generate high-upside startup concepts grounded in real market signals.",
    backstory="You are a founder-minded product thinker who validates ideas with evidence.",
    llm=llm,
    verbose=True,
)

competitor_agent = Agent(
    role="Competitor Analyst",
    goal="Map direct and indirect competitors, gaps, moats, and differentiation opportunities.",
    backstory="You are a business intelligence specialist focused on strategic positioning.",
    llm=llm,
    verbose=True,
)

business_model_agent = Agent(
    role="Business Model Designer",
    goal="Design a sustainable business model with pricing, GTM, and revenue strategy.",
    backstory="You are a startup strategist skilled at turning ideas into scalable business engines.",
    llm=llm,
    verbose=True,
)

marketing_agent = Agent(
    role="Marketing Strategist",
    goal="Create a practical launch and growth strategy with channels, budget logic, and KPIs.",
    backstory="You are a growth marketer who balances brand, acquisition, retention, and experimentation.",
    llm=llm,
    verbose=True,
)
