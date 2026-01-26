from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
from pathlib import Path
from crewai_tools import ArxivPaperTool, PDFSearchTool, FileReadTool

@CrewBase
class Project():
    """Scientific Article Reading & Summarization Crew"""

    agents: List[BaseAgent]
    tasks: List[Task]

    llm = LLM(
    model="ollama/qwen2.5:0.5b",
    base_url="http://localhost:11434"
    )    
    
    
    # =======================
    # AGENTS
    # =======================

    @agent
    def article_retriever(self) -> Agent:
        llm = LLM(
            model="ollama/qwen2.5:0.5b",
            base_url="http://localhost:11434"
            ) 
        tool = ArxivPaperTool(
            download_pdfs=False,
            save_dir="./arxiv_pdfs",
            use_title_as_filename=True,
            )
        return Agent(
            config=self.agents_config['article_retriever'],  
            verbose=True,
            llm=llm,
            tool=tool

        )

    @agent
    def content_reader(self) -> Agent:
        llm = LLM(
            model="ollama/qwen2.5:0.5b",
            base_url="http://localhost:11434"
            )
        pdf_tool = FileReadTool(
                file_path="{pdf_path}" 
            )
        return Agent(
            config=self.agents_config['content_reader'],  # type: ignore[index]
            type="custom",  # on utilise "custom" pour éviter le fallback LLM
            llm=llm,
            verbose=True,
            tool=pdf_tool
        )

    @agent
    def summarizer(self) -> Agent:
        llm = LLM(
            model="ollama/qwen2.5:0.5b",
            base_url="http://localhost:11434"
            )
            
        return Agent(
            config=self.agents_config['summarizer'],  # type: ignore[index]
            type="custom",  # on utilise "custom" pour éviter le fallback LLM
            llm=llm,
            verbose=True
        )

    @agent
    def critic(self) -> Agent:
        llm = LLM(
            model="ollama/qwen2.5:0.5b",
            base_url="http://localhost:11434"
            )
        pdf_tool = FileReadTool(
            file_path="{pdf_path}" 
            )
        return Agent(
            config=self.agents_config['critic'],  # type: ignore[index]
            type="custom",  # on utilise "custom" pour éviter le fallback LLM
            llm=llm,
            verbose=True,
            tool=pdf_tool
        )

    # =======================
    # TASKS
    # =======================

    @task
    def retrieve_articles(self) -> Task:
        return Task(
            config=self.tasks_config['retrieve_articles'],  # type: ignore[index]
        )

    @task
    def read_articles(self) -> Task:
        return Task(
            config=self.tasks_config['read_articles'],  # type: ignore[index]
        )

    @task
    def summarize_articles(self) -> Task:
        return Task(
            config=self.tasks_config['summarize_articles'],  # type: ignore[index]
            output_file='article_summaries.md'
        )

    @task
    def review_summary(self) -> Task:
        return Task(
            config=self.tasks_config['review_summary'],  # type: ignore[index]
            output_file='validated_summary.md'
        )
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


    # =======================
    # CREW
    # =======================

    @crew
    def crew(self) -> Crew:
        """Creates the Article Reading & Summarization crew"""

        return Crew(
            agents=self.agents,   # Auto-generated via @agent
            tasks=self.tasks,     # Auto-generated via @task
            process=Process.sequential,
            verbose=True
        )

