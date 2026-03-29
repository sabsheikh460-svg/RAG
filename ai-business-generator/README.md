# AI Business Idea Generator (Agentic AI + RAG + CrewAI)

## What this does
- Takes a niche/industry input.
- Uses RAG context from your local business documents.
- Runs 5 CrewAI agents:
  - Market Research
  - Idea Generation
  - Competitor Analysis
  - Business Model
  - Marketing Strategy
- Produces one final startup report.

## Setup
1. Activate your venv:
   - `C:\Users\blite\OneDrive\RAG1\.venv\Scripts\Activate.ps1`
2. Install project deps:
   - `pip install -r requirements.txt`
3. Create `.env` from `.env.example` and add your `GROQ_API_KEY`.
4. Put PDFs/TXT/MD files in `data/`.

## Run (CLI)
- `python rag/ingest.py`
- `python main.py`

## Run (Streamlit)
- `streamlit run app.py`

## Notes
- RAG embeddings are local hash embeddings (no extra key needed).
- LLM generation uses Groq via CrewAI.
