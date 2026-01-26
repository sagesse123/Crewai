#!/usr/bin/env python
from agentcheckarticle.crew import AgentcheckarticleCrew


def run():
    # Replace with your inputs, it will automatically interpolate any tasks and agents information
    inputs = {
        'topic': 'AI LLMs'
    }
    AgentcheckarticleCrew().crew().kickoff(inputs=inputs)