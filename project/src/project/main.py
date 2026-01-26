#!/usr/bin/env python
import sys
import warnings
from datetime import datetime
from pathlib import Path

from project.crew import Project

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

# This main file is intended to be a way for you to run your
# crew locally, so refrain from adding unnecessary logic into this file.
# Replace with inputs you want to test with, it will automatically
# interpolate any tasks and agents information

def run(timeout=3):
    """
    Run the crew.
    """
    def get_pdf_paths(pdf_dir="pdfs"):
        """
        Retourne automatiquement tous les chemins PDF du dossier.
        """
        pdf_dir = Path(pdf_dir)
        if not pdf_dir.exists():
            raise FileNotFoundError(f"PDF directory '{pdf_dir}' does not exist")

        pdfs = [str(pdf) for pdf in pdf_dir.glob("*.pdf")]

        if not pdfs:
            raise ValueError(f"No PDF files found in '{pdf_dir}'")

        return pdfs

    inputs = {
        "research_topic": "Causal discovery in multivariate time series",

        "pdf": get_pdf_paths("arxiv_pdfs"),

        "reading_instructions": (
            "Extract main contribution, methodology, mathematical formulation, "
            "datasets, and limitations from each paper."
        ),

        "summary_guidelines": (
            "Produce structured Markdown summaries with technical depth."
        ),

        "review_criteria": (
            "Check correctness, clarity, and scientific rigor."
        )
    }

    try:
        Project().crew().kickoff(inputs=inputs)
    except Exception as e:
        raise Exception(f"An error occurred while running the crew: {e}")


def train():
    """
    Train the crew for a given number of iterations.
    """
    query = "machine learning transformers"
    articles = "machine learning transformers"
    inputs = {
        "articles": articles,
        "query": query,
        'current_year': str(datetime.now().year)
    }
    try:
        Project().crew().train(n_iterations=int(sys.argv[1]), filename=sys.argv[2], inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")

def replay():
    """
    Replay the crew execution from a specific task.
    """
    try:
        Project().crew().replay(task_id=sys.argv[1])

    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")

def test():
    """
    Test the crew execution and returns the results.
    """
    query = "machine learning transformers"
    articles = "machine learning transformers"
    inputs = {
        "articles": articles,
        "query": query,
        'current_year': str(datetime.now().year)
    }

    try:
        Project().crew().test(n_iterations=int(sys.argv[1]), eval_llm=sys.argv[2], inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")

def run_with_trigger():
    """
    Run the crew with trigger payload.
    """
    import json

    if len(sys.argv) < 2:
        raise Exception("No trigger payload provided. Please provide JSON payload as argument.")

    try:
        trigger_payload = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        raise Exception("Invalid JSON payload provided as argument")

    query = "machine learning transformers"
    articles = "machine learning transformers"
    inputs = {
        "articles": articles,
        "query": query,
        'current_year': str(datetime.now().year)
    }

    try:
        result = Project().crew().kickoff(inputs=inputs)
        return result
    except Exception as e:
        raise Exception(f"An error occurred while running the crew with trigger: {e}")


if __name__ == "__main__":
    run(timeout=3)