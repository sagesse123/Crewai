
import os
from crewai import Agent, Task, Crew
from crewai_tools import ScrapeWebsiteTool
from langchain_community.llms import Ollama

llm = Ollama(
    model="qwen2.5:0.5b",
    base_url="http://localhost:11434",
    temperature=0.6
)


# Clé OpenAI (ou via variable d'environnement)
# os.environ["OPENAI_API_KEY"] = "sk-..."  # Déjà défini si besoin
# os.environ["OPENAI_MODEL_NAME"] = "gpt-3.5-turbo"
# os.environ["OPENAI_MODEL_KEY"] = 
# mon_llm = Llm(
#     model = "ollama/quen2.5:0.5",
#     base_url = "http://127.0.0.1:11434"
# )
# Agent support client
support_agent = Agent(
    role="Senior Support Representative",
    goal="Provide accurate, friendly and complete customer support",
    backstory=(
        "You work at CrewAI and handle high-value customers. "
        "You always provide well-structured, sourced and complete answers. "
        "You never assume missing information."
    ),
    allow_delegation=False,  # ne délègue pas
    llm = llm,
    verbose=True
)

# Agent assurance qualité
qa_agent = Agent(
    role="Support Quality Assurance Specialist",
    goal="Ensure the highest possible support quality",
    backstory=(
        "You review support answers before they are sent to customers. "
        "You improve clarity, completeness, tone and correctness."
    ),
    llm = llm,
    verbose=True
)

# -----------------------------
# 3️⃣ Outils
# -----------------------------

# Scraper pour la documentation
docs_tool = ScrapeWebsiteTool(
    website_url="https://docs.crewai.com/how-to/Creating-a-Crew-and-kick-it-off/"
)

prompt = """
"How can I create a Crew and enable memory "
        "so agents remember previous tasks?"
"""

# -----------------------------
# 4️⃣ Définition des Tasks
# -----------------------------

# Task 1 : Résolution demande client
resolve_inquiry = Task(
    description=prompt,
    expected_output=(
        "A complete, well-structured and friendly answer. "
        "Include references or explanations when relevant."
    ),
    tools=[docs_tool],      # outil au niveau TASK
    agent=support_agent
)

# Task 2 : Revue qualité
quality_review = Task(
    description=(
        "Review the support response for {customer}.\n"
        "Ensure accuracy, completeness, clarity and tone.\n"
        "Improve the response if needed."
    ),
    expected_output=(
        "A final customer-ready response, professional but friendly."
    ),
    agent=qa_agent
)

# -----------------------------
# 5️⃣ Création de la Crew (équipe + mémoire)
# -----------------------------
crew = Crew(
    agents=[support_agent, qa_agent],
    tasks=[resolve_inquiry, quality_review],
    memory=False,   # 🧠 mémoire partagée
    verbose=2
)

# -----------------------------
# 6️⃣ Kickoff / exécution du workflow
# -----------------------------
inputs = {
    "customer": "DeepLearningAI",
    "person": "Andrew Ng",
    "inquiry": (
        "How can I create a Crew and enable memory "
        "so agents remember previous tasks?"
    )
}


# Exécution
result = crew.kickoff()

# -----------------------------
# 7️⃣ Affichage du résultat final
# -----------------------------
print("----- FINAL RESPONSE -----\n")
print(result)
print("\n---------------------------")
