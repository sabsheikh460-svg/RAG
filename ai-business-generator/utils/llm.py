import os

from crewai import LLM
from dotenv import load_dotenv


load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "groq/llama-3.1-8b-instant")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise EnvironmentError("GROQ_API_KEY is missing. Add it to .env before running.")

llm = LLM(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0.1,
    max_tokens=220,
)