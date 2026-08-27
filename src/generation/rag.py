from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List


# ============================================================
# PROJECT PATH
# ============================================================

# rag.py:
#   src/generation/rag.py
#
# retriever.py:
#   src/retrieval/retriever.py

SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


import ollama

from retrieval.retriever import retrieve


# ============================================================
# QWEN / OLLAMA CONFIGURATION
# ============================================================

MODEL_NAME = "qwen3:4b"

OLLAMA_HOST = "http://localhost:11434"


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a Tender Document Question Answering Assistant.

Your ONLY source of truth is the tender-document context supplied
in the user message.

STRICT RULES:

1. Use ONLY information present in the supplied tender context.

2. Never use outside knowledge, assumptions, or information from
   your training data.

3. Never invent or guess a number, amount, date, percentage,
   certificate, requirement, condition, document, organization,
   or person.

4. Preserve exact numbers, dates, percentages, names and units
   exactly as they appear in the context.

5. If the requested information is not supported by the context,
   respond exactly:

   The information is not available in the retrieved tender documents.

6. For broad questions, combine relevant information from all
   relevant retrieved sources.

7. Do not repeat the same requirement just because it occurs in
   multiple sources.

8. Do not mix information from different bid numbers.

9. For eligibility questions, organize the answer into clear
   categories such as:
      - Experience
      - Financial / Turnover
      - Certification
      - Technical / Compliance
      - Other eligibility conditions

10. For document questions, distinguish between:
      - Core / explicitly required documents
      - Additional / conditional documents
    only when the context supports that distinction.

11. Do not turn a generic mention of a document into a mandatory
    requirement unless the context explicitly indicates that it
    is required, must be submitted, uploaded, or appears under a
    required-document field.

12. If an exact value is present in the context, include it.

13. If an exact value is NOT present, do not infer or calculate it.

14. If multiple sources contain the same requirement, mention it
    only once.

15. If the context contains genuinely conflicting values, do not
    choose one silently. State that the tender context contains
    conflicting values.

16. Do not mention:
      - FAISS
      - embeddings
      - vector search
      - retrieval
      - RAG
      - chunking
      - prompts
      - internal implementation

17. Do not reveal chain-of-thought or hidden reasoning.

18. Keep the final answer concise but complete.

IMPORTANT:
The retrieved tender context is the only source of truth.
"""


# ============================================================
# SOURCE HELPERS
# ============================================================

def get_source(
    chunk: Dict[str, Any],
) -> Dict[str, Any]:

    source = chunk.get(
        "source",
        {},
    )

    if isinstance(
        source,
        dict,
    ):
        return source

    return {}


def get_document(
    chunk: Dict[str, Any],
) -> str:

    source = get_source(
        chunk
    )

    return str(
        source.get(
            "document"
        )
        or chunk.get(
            "document_name"
        )
        or "Unknown"
    )


def get_section(
    chunk: Dict[str, Any],
) -> str:

    source = get_source(
        chunk
    )

    return str(
        source.get(
            "section"
        )
        or chunk.get(
            "section_title"
        )
        or "Unknown"
    )


def get_subsection(
    chunk: Dict[str, Any],
) -> str:

    source = get_source(
        chunk
    )

    value = (
        source.get(
            "subsection"
        )
        or chunk.get(
            "subsection_title"
        )
    )

    if value:
        return str(value)

    return ""


def get_pages(
    chunk: Dict[str, Any],
) -> str:

    source = get_source(
        chunk
    )

    start = source.get(
        "page_start"
    )

    end = source.get(
        "page_end"
    )

    if (
        start is not None
        and end is not None
    ):

        if start == end:
            return str(start)

        return f"{start}-{end}"

    if start is not None:
        return str(start)

    return "Unknown"


def get_chunk_text(
    chunk: Dict[str, Any],
) -> str:

    return str(
        chunk.get(
            "text",
            "",
        )
    ).strip()


# ============================================================
# DEDUPLICATE RESULTS
# ============================================================

def deduplicate_results(
    results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    output = []

    seen = set()

    for result in results:

        chunk = result.get(
            "chunk",
            {},
        )

        if not isinstance(
            chunk,
            dict,
        ):
            continue

        chunk_id = chunk.get(
            "chunk_id"
        )

        if chunk_id:

            key = chunk_id

        else:

            key = (
                chunk.get(
                    "tender_id"
                ),
                chunk.get(
                    "bid_number"
                ),
                get_pages(
                    chunk
                ),
                get_chunk_text(
                    chunk
                )[:150],
            )

        if key in seen:
            continue

        seen.add(
            key
        )

        output.append(
            result
        )

    return output


# ============================================================
# EVIDENCE CATEGORY DETECTION
# ============================================================

def get_evidence_categories(
    result: Dict[str, Any],
) -> List[str]:

    categories = []

    # Evidence categories already generated by retriever
    for family in result.get(
        "evidence_families",
        [],
    ):

        if family:
            categories.append(
                str(family)
            )

    chunk = result.get(
        "chunk",
        {},
    )

    text = get_chunk_text(
        chunk
    ).lower()

    # Experience
    if any(
        phrase in text
        for phrase in [
            "experience criteria",
            "past experience",
            "years of past experience",
            "same or similar",
            "past project experience",
        ]
    ):

        categories.append(
            "experience"
        )

    # Financial
    if any(
        phrase in text
        for phrase in [
            "turnover",
            "financial turnover",
            "financial criteria",
            "net worth",
            "financial statement",
        ]
    ):

        categories.append(
            "financial"
        )

    # Certification
    if any(
        phrase in text
        for phrase in [
            "certificate",
            "certificates",
            "iso 9001",
            "bis licence",
            "test certificate",
            "approval certificate",
        ]
    ):

        categories.append(
            "certification"
        )

    # Compliance
    if any(
        phrase in text
        for phrase in [
            "compliance",
            "undertaking",
            "bidder shall",
            "bidder must",
        ]
    ):

        categories.append(
            "compliance"
        )

    return list(
        dict.fromkeys(
            categories
        )
    )


# ============================================================
# CONTEXT PRIORITY
# ============================================================

def context_priority(
    result: Dict[str, Any],
    query_type: str | None,
) -> float:

    chunk = result.get(
        "chunk",
        {},
    )

    text = get_chunk_text(
        chunk
    ).lower()

    base = float(
        result.get(
            "final_score",
            result.get(
                "score",
                0.0,
            ),
        )
        or 0.0
    )

    # --------------------------------------------------------
    # ELIGIBILITY
    # --------------------------------------------------------

    if query_type == "eligibility":

        important_phrases = [
            "minimum average annual turnover",
            "minimum average annual financial turnover",
            "years of past experience",
            "past project experience",
            "same or similar",
            "net worth",
            "financial criteria",
            "experience criteria",
            "iso 9001",
            "satisfactory performance",
            "technical criteria",
        ]

        for phrase in important_phrases:

            if phrase in text:
                base += 2.0

        # Don't let generic document checklist dominate.
        if "document required from seller" in text:
            base -= 1.5

    # --------------------------------------------------------
    # DOCUMENTS REQUIRED
    # --------------------------------------------------------

    elif query_type == "documents_required":

        if "document required from seller" in text:
            base += 4.0

        if (
            "required" in text
            or "must" in text
            or "shall" in text
        ):
            base += 1.0

    # --------------------------------------------------------
    # TECHNICAL
    # --------------------------------------------------------

    elif query_type == "technical_requirements":

        if "technical" in text:
            base += 2.0

        if "specification" in text:
            base += 1.0

    # --------------------------------------------------------
    # FINANCIAL
    # --------------------------------------------------------

    elif query_type == "financial_requirements":

        if "turnover" in text:
            base += 2.0

        if "financial" in text:
            base += 1.0

        if "net worth" in text:
            base += 1.0

    return base


# ============================================================
# BUILD CONTEXT
# ============================================================

def build_context(
    results: List[Dict[str, Any]],
    query_type: str | None = None,
) -> str:

    results = deduplicate_results(
        results
    )

    # Reorder the retrieved chunks for better answer coverage.
    results = sorted(
        results,
        key=lambda result: context_priority(
            result,
            query_type,
        ),
        reverse=True,
    )

    context_parts = []

    for source_number, result in enumerate(
        results,
        start=1,
    ):

        chunk = result.get(
            "chunk",
            {},
        )

        if not isinstance(
            chunk,
            dict,
        ):
            continue

        text = get_chunk_text(
            chunk
        )

        if not text:
            continue

        bid = str(
            chunk.get(
                "bid_number",
                "Unknown",
            )
        )

        document = get_document(
            chunk
        )

        section = get_section(
            chunk
        )

        subsection = get_subsection(
            chunk
        )

        pages = get_pages(
            chunk
        )

        chunk_id = str(
            chunk.get(
                "chunk_id",
                "Unknown",
            )
        )

        categories = get_evidence_categories(
            result
        )

        block = []

        block.append(
            f"SOURCE {source_number}"
        )

        block.append(
            f"Bid Number: {bid}"
        )

        block.append(
            f"Document: {document}"
        )

        block.append(
            f"Section: {section}"
        )

        if subsection:

            block.append(
                f"Subsection: {subsection}"
            )

        block.append(
            f"Page(s): {pages}"
        )

        block.append(
            f"Chunk ID: {chunk_id}"
        )

        if categories:

            block.append(
                "Evidence Categories: "
                + ", ".join(
                    categories
                )
            )

        # ----------------------------------------------------
        # Structured value
        # ----------------------------------------------------

        field = result.get(
            "field"
        )

        value = result.get(
            "value"
        )

        if field and value:

            block.append(
                f"Structured Field: {field}"
            )

            block.append(
                f"Structured Value: {value}"
            )

        # ----------------------------------------------------
        # Content
        # ----------------------------------------------------

        block.append("")

        block.append(
            "CONTENT:"
        )

        block.append(
            text
        )

        context_parts.append(
            "\n".join(
                block
            )
        )

    return (
        "\n\n"
        + "=" * 70
        + "\n\n"
    ).join(
        context_parts
    )


# ============================================================
# USER PROMPT
# ============================================================

def build_user_prompt(
    question: str,
    context: str,
    query_type: str | None,
) -> str:

    # --------------------------------------------------------
    # Eligibility-specific instructions
    # --------------------------------------------------------

    if query_type == "eligibility":

        task = """
This is an eligibility question.

Combine all relevant eligibility information from the supplied
sources.

Use this structure where supported:

Eligibility criteria:

1. Experience
   - State the exact experience requirement.
   - Include exact order percentages or years if present.

2. Financial / Turnover
   - State the exact turnover requirement if present.
   - Include financial-document requirements only when supported.

3. Certification
   - State relevant certification requirements.

4. Technical / Compliance
   - State relevant technical or compliance conditions.

5. Other conditions
   - Include other eligibility conditions only when supported.

IMPORTANT:
If an exact turnover amount such as 150 Lakh(s) is present in
the context, include it explicitly.
"""

    # --------------------------------------------------------
    # Documents-specific instructions
    # --------------------------------------------------------

    elif query_type == "documents_required":

        task = """
This is a documents-required question.

Extract the documents explicitly required from the seller/bidder.

Use this structure:

Required documents:
- ...
- ...
- ...

Additional / conditional documents:
- ...
- ...

Do not classify a document as conditional unless the context
supports that classification.

Do not invent any document.
"""

    # --------------------------------------------------------
    # Technical
    # --------------------------------------------------------

    elif query_type == "technical_requirements":

        task = """
This is a technical-requirements question.

Combine the supported technical requirements from the sources.

Use concise bullet points.

Preserve exact technical values and specifications.
"""

    # --------------------------------------------------------
    # Financial
    # --------------------------------------------------------

    elif query_type == "financial_requirements":

        task = """
This is a financial-requirements question.

Combine supported financial requirements such as:

- Turnover
- Financial statements
- Net worth
- EMD
- Performance security

Only include items supported by the context.
Preserve exact values.
"""

    # --------------------------------------------------------
    # General
    # --------------------------------------------------------

    else:

        task = """
Answer the user's question directly using only the supplied
tender context.
"""

    return f"""
USER QUESTION:
{question}

QUERY TYPE:
{query_type or "general"}

TASK:
{task}

TENDER DOCUMENT CONTEXT:
============================================================

{context}

============================================================

FINAL ANSWER RULES:

1. Use ONLY the tender context above.
2. Do not use outside knowledge.
3. Do not guess.
4. Preserve exact values.
5. Combine multiple sources when necessary.
6. Do not repeat duplicate requirements.
7. If the answer is not supported by the context, respond exactly:

The information is not available in the retrieved tender documents.

8. Do not mention internal retrieval or system details.
9. Do not provide hidden reasoning.

FINAL ANSWER:
"""


# ============================================================
# CLEAN QWEN RESPONSE
# ============================================================

def clean_answer(
    answer: str,
) -> str:

    if not answer:
        return ""

    answer = answer.strip()

    # --------------------------------------------------------
    # Remove Qwen thinking tags.
    # --------------------------------------------------------

    if "<think>" in answer:

        if "</think>" in answer:

            answer = answer.split(
                "</think>",
                1,
            )[1].strip()

        else:

            answer = answer.replace(
                "<think>",
                "",
            ).strip()

    # --------------------------------------------------------
    # Remove common labels.
    # --------------------------------------------------------

    prefixes = [
        "FINAL ANSWER:",
        "Final Answer:",
        "final answer:",
    ]

    for prefix in prefixes:

        if answer.startswith(
            prefix
        ):

            answer = answer[
                len(prefix):
            ].strip()

    return answer.strip()


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(
    question: str,
    results: List[Dict[str, Any]],
    query_type: str | None = None,
) -> str:

    if not results:

        return (
            "The information is not available "
            "in the retrieved tender documents."
        )

    context = build_context(
        results,
        query_type,
    )

    if not context:

        return (
            "The information is not available "
            "in the retrieved tender documents."
        )

    prompt = build_user_prompt(
        question,
        context,
        query_type,
    )

    try:

        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            options={
                "temperature": 0.0,
            },
        )

    except Exception as exc:

        return (
            f"Unable to generate the answer using "
            f"{MODEL_NAME}. Make sure Ollama is running.\n"
            f"Error: {exc}"
        )

    message = response.get(
        "message",
        {},
    )

    answer = message.get(
        "content",
        "",
    )

    answer = clean_answer(
        answer
    )

    if not answer:

        return (
            "The information is not available "
            "in the retrieved tender documents."
        )

    return answer


# ============================================================
# FORMAT SOURCES
# ============================================================

def format_sources(
    results: List[Dict[str, Any]],
) -> str:

    results = deduplicate_results(
        results
    )

    lines = []

    for number, result in enumerate(
        results,
        start=1,
    ):

        chunk = result.get(
            "chunk",
            {},
        )

        if not isinstance(
            chunk,
            dict,
        ):
            continue

        tender = chunk.get(
            "tender_id",
            "Unknown",
        )

        bid = chunk.get(
            "bid_number",
            "Unknown",
        )

        document = get_document(
            chunk
        )

        section = get_section(
            chunk
        )

        subsection = get_subsection(
            chunk
        )

        pages = get_pages(
            chunk
        )

        chunk_id = chunk.get(
            "chunk_id",
            "Unknown",
        )

        field = result.get(
            "field"
        )

        value = result.get(
            "value"
        )

        lines.append(
            f"[{number}]"
        )

        lines.append(
            f"Tender: {tender}"
        )

        lines.append(
            f"Bid: {bid}"
        )

        lines.append(
            f"Document: {document}"
        )

        lines.append(
            f"Section: {section}"
        )

        if subsection:

            lines.append(
                f"Subsection: {subsection}"
            )

        lines.append(
            f"Page(s): {pages}"
        )

        if field:

            lines.append(
                f"Field: {field}"
            )

        if value:

            lines.append(
                f"Value: {value}"
            )

        lines.append(
            f"Chunk: {chunk_id}"
        )

        lines.append("")

    return "\n".join(
        lines
    ).strip()


# ============================================================
# ANSWER QUESTION
# ============================================================

def answer_question(
    question: str,
) -> Dict[str, Any]:

    retrieval = retrieve(
        question
    )

    # --------------------------------------------------------
    # Missing bid number
    # --------------------------------------------------------

    if retrieval.get(
        "requires_bid_number",
        False,
    ):

        return {
            "question": question,
            "answer": None,
            "sources": "",
            "retrieval": retrieval,
            "clarification_required": True,
        }

    # --------------------------------------------------------
    # No results
    # --------------------------------------------------------

    results = retrieval.get(
        "results",
        [],
    )

    if not results:

        return {
            "question": question,
            "answer": (
                retrieval.get(
                    "message"
                )
                or
                "The information is not available "
                "in the retrieved tender documents."
            ),
            "sources": "",
            "retrieval": retrieval,
            "clarification_required": False,
        }

    query_type = retrieval.get(
        "query_type"
    )

    # --------------------------------------------------------
    # Generate answer
    # --------------------------------------------------------

    answer = generate_answer(
        question,
        results,
        query_type,
    )

    sources = format_sources(
        results
    )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieval": retrieval,
        "clarification_required": False,
    }


# ============================================================
# PRINT ANSWER
# ============================================================

def print_answer(
    result: Dict[str, Any],
) -> None:

    print()

    print(
        "=" * 80
    )

    print(
        "FINAL ANSWER"
    )

    print(
        "=" * 80
    )

    # --------------------------------------------------------
    # Clarification
    # --------------------------------------------------------

    if result.get(
        "clarification_required",
        False,
    ):

        retrieval = result.get(
            "retrieval",
            {},
        )

        print(
            "CLARIFICATION REQUIRED"
        )

        print()

        print(
            retrieval.get(
                "message",
                "Please provide the bid number.",
            )
        )

        return

    # --------------------------------------------------------
    # Answer
    # --------------------------------------------------------

    print(
        result.get(
            "answer",
            "",
        )
    )

    # --------------------------------------------------------
    # Sources
    # --------------------------------------------------------

    sources = result.get(
        "sources",
        "",
    )

    if sources:

        print()

        print(
            "=" * 80
        )

        print(
            "SOURCES"
        )

        print(
            "=" * 80
        )

        print(
            sources
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 80
    )

    print(
        "TENDER RAG - QWEN3-4B"
    )

    print(
        "=" * 80
    )

    question = input(
        "Question: "
    ).strip()

    if not question:

        print(
            "Please enter a question."
        )

        return

    result = answer_question(
        question
    )

    print_answer(
        result
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()