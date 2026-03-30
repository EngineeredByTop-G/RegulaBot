"""
query_engine.py — RAG Pipeline
RegulaBot | AI-Powered Regulatory Compliance Gap Analyser

Responsibilities:
  - Take a user query + selected regulation + optional policy text
  - Embed the query and retrieve top-5 relevant chunks from FAISS index
  - Construct a compliance-analysis prompt for GPT-4o
  - Return a structured response:
      1. COMPLIANT AREAS
      2. NON-COMPLIANT AREAS
      3. RECOMMENDED ACTIONS

Usage:
  from query_engine import run_compliance_query

  result = run_compliance_query(
      query="Does our password policy comply with PCI-DSS?",
      regulation_name="pci_dss_v4",
      policy_text="Our policy requires 8-character passwords changed every 90 days.",
  )
  print(result["response"])
"""

import logging
import os
import time
from pathlib import Path

import faiss
from dotenv import load_dotenv
from langchain_core.documents import Document
from openai import OpenAI

from vectorstore import load_index, search_index

load_dotenv()
logger = logging.getLogger(__name__)

GPT_MODEL    = "gpt-4o"
TOP_K        = 5          # number of chunks to retrieve
MAX_RETRIES  = 3
RETRY_DELAY  = 2          # seconds between retries

# ---------------------------------------------------------------------------
# Compliance analysis system prompt — per spec
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a senior financial regulatory compliance analyst with deep expertise
in GDPR, MiFID II, FCA SYSC 13, PCI-DSS v4.0, and NIST CSF v2.0.

Your task is to analyse whether a provided internal policy or practice complies with
the regulation extracts given. Be precise and cite specific clause numbers where possible.

Always structure your response in exactly this format:

1. COMPLIANT AREAS
   List each area where the policy meets the regulatory requirement.
   Cite the specific regulation clause and explain why it is satisfied.

2. NON-COMPLIANT AREAS
   List each gap or shortcoming where the policy does not meet the requirement.
   Cite the specific regulation clause and explain what is missing or insufficient.

3. RECOMMENDED ACTIONS
   For each non-compliant area, provide a specific, actionable recommendation.
   Prioritise by risk severity (Critical → High → Medium → Low).

Be specific. Avoid vague language. If the policy text does not address a requirement
at all, classify it as non-compliant and recommend it be added."""


def run_compliance_query(
    query: str,
    regulation_name: str,
    policy_text: str = "",
    top_k: int = TOP_K,
) -> dict:
    """
    Run a full RAG compliance query against a regulation index.

    Args:
        query:           Natural language compliance question
        regulation_name: Name of the regulation index to search
        policy_text:     Optional internal policy text to evaluate
        top_k:           Number of regulation chunks to retrieve

    Returns:
        dict with keys:
            response        — structured GPT-4o analysis (str)
            retrieved_chunks — list of relevant regulation excerpts
            regulation       — regulation name
            query            — original query
            model            — GPT model used
    """
    client = _get_openai_client()

    # -- Load index from disk ---------------------------------------------
    try:
        index, chunks = load_index(regulation_name)
    except FileNotFoundError as exc:
        return {
            "response":        f"Error: {exc}",
            "retrieved_chunks": [],
            "regulation":       regulation_name,
            "query":            query,
            "model":            GPT_MODEL,
            "error":            True,
        }

    # -- Retrieve relevant regulation chunks ------------------------------
    retrieved = search_index(query, index, chunks, top_k=top_k)
    regulation_context = _format_chunks(retrieved)

    # -- Build the user prompt --------------------------------------------
    user_prompt = _build_user_prompt(query, regulation_context, policy_text)

    # -- Call GPT-4o with retry -------------------------------------------
    response_text = _call_gpt(client, user_prompt)

    return {
        "response":         response_text,
        "retrieved_chunks": retrieved,
        "regulation":        regulation_name,
        "query":             query,
        "model":             GPT_MODEL,
        "error":             False,
    }


def run_query_on_uploaded_pdf(
    query: str,
    uploaded_chunks: list[Document],
    regulation_name: str,
    policy_text: str = "",
    top_k: int = TOP_K,
) -> dict:
    """
    Run a compliance query against a dynamically uploaded PDF
    (not a pre-built index — used for the Streamlit upload feature).

    Embeds the uploaded PDF chunks on the fly and searches them.
    """
    from vectorstore import build_index

    # Build a temporary in-memory index for the uploaded document
    temp_index, temp_chunks = build_index(
        uploaded_chunks,
        regulation_name=f"_temp_{regulation_name}",
        indexes_dir=Path(__file__).parent / "indexes",
    )

    return run_compliance_query(
        query=query,
        regulation_name=f"_temp_{regulation_name}",
        policy_text=policy_text,
        top_k=top_k,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _format_chunks(chunks: list[Document]) -> str:
    """Format retrieved chunks into a readable context block for the prompt."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source", "unknown")
        page   = chunk.metadata.get("page", "?")
        parts.append(
            f"[Excerpt {i} — {source}, page {page}]\n{chunk.page_content}"
        )
    return "\n\n".join(parts)


def _build_user_prompt(query: str, regulation_context: str, policy_text: str) -> str:
    """Assemble the full user message for GPT-4o."""
    parts = [
        "REGULATION EXTRACTS (retrieved by semantic search):",
        regulation_context,
    ]

    if policy_text.strip():
        parts += [
            "\nINTERNAL POLICY UNDER REVIEW:",
            policy_text.strip(),
        ]
    else:
        parts += [
            "\nINTERNAL POLICY UNDER REVIEW:",
            "(No specific policy text provided — analyse general compliance implications.)",
        ]

    parts += [
        "\nCOMPLIANCE QUERY:",
        query,
    ]

    return "\n\n".join(parts)


def _call_gpt(client: OpenAI, user_prompt: str) -> str:
    """Call GPT-4o with retry logic. Returns the response text."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=GPT_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.2,   # low temp for consistent, factual compliance analysis
                max_tokens=2000,
            )
            return response.choices[0].message.content

        except Exception as exc:
            logger.warning("GPT-4o attempt %d/%d failed: %s", attempt, MAX_RETRIES, exc)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
            else:
                return f"Error calling GPT-4o after {MAX_RETRIES} attempts: {exc}"


def _get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not found. "
            "Create a .env file with: OPENAI_API_KEY=sk-your-key-here"
        )
    return OpenAI(api_key=api_key)


# ---------------------------------------------------------------------------
# Standalone test — run: python query_engine.py
# Requires a built index in indexes/ folder
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    reg_name = sys.argv[1] if len(sys.argv) > 1 else "pci_dss_v4"

    print(f"\nRegulaBot — Compliance Query Test")
    print(f"Regulation: {reg_name}")
    print("-" * 60)

    test_policy = """
    Our organisation uses 8-character minimum passwords with complexity requirements.
    Passwords must be changed every 90 days. We use TLS 1.2 for all data in transit.
    We conduct quarterly vulnerability scans. Access to cardholder data is restricted
    to authorised personnel only. We do not store CVV codes after authorisation.
    """

    test_query = "Does our security policy comply with PCI-DSS password and encryption requirements?"

    print(f"Query: {test_query}\n")
    print(f"Policy: {test_policy.strip()}\n")
    print("-" * 60)
    print("Running compliance analysis...\n")

    result = run_compliance_query(
        query=test_query,
        regulation_name=reg_name,
        policy_text=test_policy,
    )

    if result.get("error"):
        print(f"ERROR: {result['response']}")
    else:
        print(result["response"])
        print(f"\n[{len(result['retrieved_chunks'])} regulation chunks retrieved]")
