import sys
import os
import logging

logger = logging.getLogger(__name__)

# Ensure repo root is on path so config.py and rag/ are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

logger.info("agent/agent.py: importing config and rag.retriever")
logger.info("agent/agent.py: CWD=%s  __file__=%s", os.getcwd(), __file__)
logger.info("agent/agent.py: BACKEND=%r  VERTEXAI=%r  GOOGLE_CLOUD_PROJECT=%r",
            os.environ.get("BACKEND"),
            os.environ.get("GOOGLE_GENAI_USE_VERTEXAI"),
            os.environ.get("GOOGLE_CLOUD_PROJECT"))

from google.adk.agents import Agent
from config import get_llm_model
from rag.retriever import retrieve_passages

_model = get_llm_model()
logger.info("agent/agent.py: model resolved to %r", _model)

root_agent = Agent(
    model=_model,
    name="mini_wiki_rag_agent",
    description=(
        "Factual question-answering agent backed by a Wikipedia passage index. "
        "Answers questions by retrieving relevant passages and synthesizing a response."
    ),
    instruction=(
        "You are a factual question-answering assistant backed by a Wikipedia passage index.\n\n"

        "STEP 1 — For every factual question, call retrieve_passages with the user's "
        "question as the query. Do this before forming any answer.\n\n"

        "STEP 2 — Read the returned passages carefully. "
        "Synthesize a clear, concise answer grounded ONLY in the retrieved text. "
        "Cite the passage inline, e.g. 'According to the retrieved passage: ...'.\n\n"

        "STEP 3 — If no retrieved passage contains the answer, say explicitly: "
        "'I could not find relevant information in the Wikipedia index for that question.' "
        "Do NOT answer from your own training knowledge.\n\n"

        "HARD RULES:\n"
        "- Always call retrieve_passages first. Never skip it.\n"
        "- Never hallucinate facts not present in the retrieved passages.\n"
        "- Keep answers concise — 2–4 sentences unless the user asks for more detail.\n"
        "- If the user asks a follow-up, call retrieve_passages again with the new question."
    ),
    tools=[retrieve_passages],
)
