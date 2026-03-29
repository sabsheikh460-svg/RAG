from crew import run_crew
from rag.ingest import ingest_documents


def main() -> None:
    print("AI Business Idea Generator (CrewAI + RAG)")
    niche = input("Enter business niche/industry: ").strip()
    if not niche:
        raise ValueError("Niche cannot be empty.")

    ingest_choice = input("Ingest PDFs from ./data now? (y/n): ").strip().lower()
    if ingest_choice == "y":
        ingest_documents()
        print("RAG ingestion complete.\n")

    result = run_crew(niche=niche)

    print("\nFINAL STARTUP REPORT\n")
    print(result)


if __name__ == "__main__":
    main()
