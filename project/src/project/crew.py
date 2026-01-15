from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List

@CrewBase
class Project():
    """Scientific Article Reading & Summarization Crew"""

    agents: List[BaseAgent]
    tasks: List[Task]

    # =======================
    # AGENTS
    # =======================

    @agent
    def article_retriever(self) -> Agent:
        return Agent(
            config=self.agents_config['article_retriever'],  # type: ignore[index]
            verbose=True
        )

    @agent
    def content_reader(self) -> Agent:
        return Agent(
            config=self.agents_config['content_reader'],  # type: ignore[index]
            verbose=True
        )

    @agent
    def summarizer(self) -> Agent:
        return Agent(
            config=self.agents_config['summarizer'],  # type: ignore[index]
            verbose=True
        )

    @agent
    def critic(self) -> Agent:
        return Agent(
            config=self.agents_config['critic'],  # type: ignore[index]
            verbose=True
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

