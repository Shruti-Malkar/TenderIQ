"""
Tender Document QA - RAG Answer Generator

Design:

1. Exact structured questions:
       Retriever -> field/value -> DIRECT ANSWER

2. Eligibility:
       Retriever -> multiple eligibility chunks
                 -> deterministic extraction
                 -> complete answer

3. Other descriptive questions:
       Retriever -> context -> Gemini

Eligibility is deliberately deterministic so that unrelated text from
the same chunk does not get mixed into the wrong eligibility category.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

#import ollama

from dotenv import load_dotenv
import os
import time

from google import genai

load_dotenv()

# ============================================================
# PROJECT PATH
# ============================================================

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logger = logging.getLogger("tenderiq")

from retrieval.retriever import (
    retrieve,
    detect_query_type,
    detect_bid_number,
)


# ============================================================
# CONFIG
# ============================================================

#MODEL_NAME = "qwen3:4b"

MODEL_NAME = "gemini-3.5-flash"

MAX_CONTEXT_CHARS = 18000

NOT_AVAILABLE = (
    "The information is not available in the retrieved tender documents."
)

# Gemini client is initialized lazily so importing this module does not fail
# when the API key is missing. Set GEMINI_API_KEY in the project .env file.
_gemini_client = None

def _generate_model_text(prompt: str, system_instruction: str = "") -> str:
    """Generate text with Gemini, retrying temporary service overloads."""
    global _gemini_client

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from the environment/.env file.")

    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=api_key)

    contents = prompt
    if system_instruction.strip():
        contents = (
            "SYSTEM INSTRUCTIONS:\n" + system_instruction.strip()
            + "\n\nUSER REQUEST:\n" + prompt
        )

    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            response = _gemini_client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
            )
            return str(response.text or "").strip()
        except Exception as exc:
            error_text = str(exc).lower()
            is_temporary = any(
                marker in error_text
                for marker in ("503", "unavailable", "overloaded", "temporarily")
            )
            if not is_temporary or attempt == max_attempts - 1:
                raise
            delay = 2 ** attempt
            logger.warning(
                "Gemini temporarily unavailable; retrying in %ss (attempt %s/%s)",
                delay,
                attempt + 1,
                max_attempts - 1,
            )
            time.sleep(delay)

    return ""


# ============================================================
# BASIC HELPERS
# ============================================================

def normalize(value: Any) -> str:
    if value is None:
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value).strip().lower(),
    )


def clean_answer(text: Any) -> str:
    if text is None:
        return ""

    text = str(text).strip()

    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    text = re.sub(
        r"^\s*answer\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    return text.strip()


# ============================================================
# TEMPORARY CONVERSATION MEMORY
# ============================================================

_HISTORY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "i", "in", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "please", "tell", "that", "the", "their", "them", "there",
    "this", "to", "was", "we", "what", "when", "where", "which", "who",
    "why", "will", "with", "you", "your", "about", "explain", "give",
}


def _history_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_./-]{1,}", text.lower())
    return {token for token in tokens if token not in _HISTORY_STOPWORDS}


def select_relevant_history(
    question: str,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    max_messages: int = 8,
) -> List[Dict[str, str]]:
    """Select previous user/assistant turns relevant to the current question.

    Keyword overlap is intentionally lightweight; recent turns receive a small
    tie-break boost so short follow-up questions can use nearby context.
    """
    if not isinstance(conversation_history, list):
        return []

    query_tokens = _history_tokens(question)
    candidates = []
    valid = conversation_history[-50:]
    total = len(valid)

    for index, message in enumerate(valid):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = str(message.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue

        tokens = _history_tokens(content)
        overlap = len(query_tokens & tokens) / max(1, len(query_tokens))
        recency = (index + 1) / max(1, total)
        # Preserve nearby context for pronouns/follow-ups even with few shared words.
        followup = bool(re.search(r"\b(it|that|those|they|them|he|she|his|her|there|what about|and|also|same)\b", question.lower()))
        score = overlap + (0.12 * recency) + (0.12 if followup and index >= total - 4 else 0)
        if score >= 0.12:
            candidates.append((score, index, {"role": role, "content": content[:2500]}))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = [item[2] for item in candidates[:max_messages]]
    # Restore chronological order before placing the turns in the prompt.
    selected_ids = {id(item) for item in selected}
    selected.sort(key=lambda item: next((i for i, m in enumerate(valid) if isinstance(m, dict) and m.get("role") == item["role"] and str(m.get("content") or "").strip()[:2500] == item["content"]), 0))
    return selected


def answer_from_local_memory(question: str, conversation_history: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    """Answer simple fact-recall questions from prior user statements without an LLM."""
    if not isinstance(conversation_history, list):
        return None
    q = normalize(question).strip(" ?.!\t")
    user_messages = [
        str(m.get("content", "")).strip()
        for m in conversation_history[-50:]
        if isinstance(m, dict) and m.get("role") == "user" and str(m.get("content", "")).strip()
    ]
    # Never treat a question or an assistant's own response as a user-provided fact.
    facts = [m for m in user_messages if "?" not in m and not re.match(r"^(who|what|when|where|why|how|which|is|are|do|does|did|can|could|tell me|explain)\b", m, re.I)]

    # Recall residence statements such as "I live in Pune" / "I currently live in Pune".
    if re.search(
        r"\b(?:where do i live|where am i living|what is my (?:city|place of residence)|"
        r"what city do i live in|where do i currently live)\b",
        q,
        re.I,
    ):
        for fact in reversed(facts):
            location_match = re.search(
                r"^\s*i\s+(?:currently\s+)?live\s+in\s+(.+?)\s*[.!?]*\s*$",
                fact,
                re.I,
            )
            if location_match:
                location = location_match.group(1).strip().rstrip(".!? ")
                if location:
                    return f"You previously told me that you live in {location}."

    # Match age statements such as "I am 35 years old" and common recall phrasings.
    if re.search(r"\b(?:how old (?:am i|is me)|what is my age|what's my age|my age)\b", q):
        for fact in reversed(facts):
            age_match = re.search(r"\b(?:i am|i'm|my age is)\s+(\d{1,3})\s*(?:years?\s*old|years?|yrs?\s*old)?\b", fact, re.I)
            if age_match:
                return f"You previously told me that you are {age_match.group(1)} years old."

    # Match dates the user explicitly supplied, e.g. "today's date is 16/10/2026".
    if re.search(r"\b(?:what is|what's|tell me)\s+today'?s date\b|\btoday'?s date\b", q):
        for fact in reversed(facts):
            date_match = re.search(
                r"\btoday'?s date\s+(?:is|=)\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})",
                fact, re.I,
            )
            if date_match:
                return f"You previously told me that today's date is {date_match.group(1)}."

    # Support common natural-language ways of asking to recall the user's name.
    # This is local/history-based and does not call the language-model API.
    name_recall_question = re.search(
        r"\b(?:can you remind me what i told you my name was|"
        r"can you remind me of my name|what name did i tell you|"
        r"what did i tell you my name was|what did i say my name was|"
        r"do you remember my name|remember my name)\b",
        q,
        re.I,
    )
    if name_recall_question:
        for fact in reversed(facts):
            name_match = re.search(
                r"^\s*my\s+name\s+(?:is|=)\s+(.+?)\s*[.!?]*\s*$",
                fact,
                re.I,
            )
            if name_match:
                name = name_match.group(1).strip().rstrip(".!? ")
                if name:
                    return f"You previously told me that your name is {name}."

    # Semantic-style personal fact recall across different word orders.
    # Example: "My bottle color is purple" should answer both
    # "What is my bottle color?" and "What is the color of my bottle?".
    # This normalizes paraphrases in conversation memory; it does not change
    # tender retrieval or allow unrelated general-knowledge answers.
    attribute_aliases = {
        "color": "color", "colour": "color", "size": "size",
        "height": "height", "weight": "weight", "name": "name",
        "brand": "brand", "model": "model", "type": "type",
        "material": "material", "location": "location", "address": "address",
        "price": "price", "age": "age",
    }
    attribute_pattern = "|".join(
        re.escape(x) for x in sorted(attribute_aliases, key=len, reverse=True)
    )
    requested_object = ""
    requested_attribute = ""
    semantic_question_patterns = [
        rf"^(?:what is|what's|tell me) the ({attribute_pattern}) of my (.+)$",
        rf"^(?:what|which) ({attribute_pattern}) is my (.+)$",
        rf"^(?:what is|what's|tell me) my (.+?)(?:'s|\s+)({attribute_pattern})$",
    ]
    for pattern_index, pattern in enumerate(semantic_question_patterns):
        qm = re.match(pattern, q, re.I)
        if not qm:
            continue
        if pattern_index in (0, 1):
            requested_attribute = attribute_aliases.get(normalize(qm.group(1)), normalize(qm.group(1)))
            requested_object = normalize(qm.group(2)).strip(" ?.!'")
        else:
            requested_object = normalize(qm.group(1)).strip(" ?.!'")
            requested_attribute = attribute_aliases.get(normalize(qm.group(2)), normalize(qm.group(2)))
        break

    if requested_object and requested_attribute:
        requested_object_tokens = set(_history_tokens(requested_object))
        for fact in reversed(facts):
            clean_fact = fact.strip().rstrip(".! ")
            fact_patterns = [
                r"^my\s+(.{2,100}?)\s+(?:is|are|=)\s+(.{1,200})$",
                r"^(?:the\s+)?(color|colour|size|height|weight|brand|model|type|material|price)\s+of\s+my\s+(.{2,80}?)\s+(?:is|are|=)\s+(.{1,200})$",
            ]
            for fact_pattern_index, fact_pattern in enumerate(fact_patterns):
                fm = re.match(fact_pattern, clean_fact, re.I)
                if not fm:
                    continue
                if fact_pattern_index == 0:
                    fact_key = normalize(fm.group(1))
                    value = fm.group(2).strip().rstrip(".! ")
                else:
                    fact_key = normalize(f"{fm.group(2)} {fm.group(1)}")
                    value = fm.group(3).strip().rstrip(".! ")
                fact_key = fact_key.replace("colour", "color")
                fact_tokens = set(_history_tokens(fact_key))
                attribute_in_key = requested_attribute in fact_key.split()
                object_matches = bool(requested_object_tokens) and requested_object_tokens.issubset(fact_tokens)
                if attribute_in_key and object_matches and value:
                    return f"You previously told me that your {requested_object} {requested_attribute} is {value}."

    # Generic personal fact recall: "My X is Y" -> "What is my X?".
    # Match the longest question key first so values are not confused with keys.
    personal_question = re.match(r"(?:what is|what's|tell me)\s+my\s+(.+)$", q, re.I)
    if personal_question:
        requested_key = normalize(personal_question.group(1).strip(" ?.!")).removeprefix("current ")
        for fact in reversed(facts):
            personal_fact = re.match(r"my\s+(.{2,100}?)\s+(?:is|are|=)\s+(.{1,200})$", fact.strip().rstrip(".! "), re.I)
            if personal_fact:
                key, value = normalize(personal_fact.group(1)), personal_fact.group(2).strip().rstrip(".! ")
                # Exact key matching avoids confusing "my name" with "my college name".
                if requested_key == key:
                    return f"You previously told me that your {key} is {value}."

    # Match explicit personal-preference statements.
    for fact in reversed(facts):
        m = re.search(r"\bmy\s+favourite\s+programming\s+language\s+is\s+(.+?)[.!]*$", fact, re.I)
        if m and q in {"what is my favourite programming language", "what's my favourite programming language", "which is my favourite programming language", "what programming language do i like"}:
            value = m.group(1).strip().rstrip(".! ")
            return f"You previously told me that your favourite programming language is {value}."

    # Match simple statements of the form "X is Y" for questions like "Who is the Prime Minister of India?"
    for fact in reversed(facts):
        clean = fact.strip().rstrip(".! ")
        match = re.match(r"^(.{2,100}?)\s+is\s+(?:the\s+)?(.{2,200})$", clean, re.I)
        if not match:
            continue
        subject, predicate = match.group(1).strip(), match.group(2).strip()
        # Compare the role/description requested with the predicate supplied earlier.
        who_match = re.match(r"who\s+is\s+(?:the\s+)?(.+)$", q, re.I)
        if who_match:
            requested = who_match.group(1).strip(" ?.! ")
            predicate_norm = normalize(predicate)
            requested_norm = normalize(requested)
            if requested_norm and (requested_norm in predicate_norm or predicate_norm in requested_norm):
                return f"Earlier in this conversation, you stated that {subject} is {predicate}."
        # "Who did I say was the Prime Minister of India?"
        recall_match = re.match(r"who\s+did\s+i\s+say\s+(?:was|is)\s+(?:the\s+)?(.+)$", q, re.I)
        if recall_match:
            requested_norm = normalize(recall_match.group(1).strip(" ?.! "))
            if requested_norm and requested_norm in normalize(predicate):
                return f"You previously stated that {subject} is {predicate}."
    return None


def is_plain_statement(question: str) -> bool:
    """Identify simple user statements to acknowledge without an LLM call."""
    text = str(question).strip()
    if not text or "?" in text:
        return False
    if re.match(r"^(who|what|when|where|why|how|which|tell me|explain|show|find|give me)\b", text, re.I):
        return False
    # Keep acknowledgements for conversational facts, not commands or tender queries.
    # Residence statements like "I live in Pune" should be acknowledged locally,
    # rather than sent to the general-answer LLM/API.
    return bool(re.search(
        r"\b(is|are|am|was|were|uses|use|prefer|favourite|favorite|my|i am|i'm|"
        r"live|lives|living)\b",
        text,
        re.I,
    ))


def generate_general_answer(
    question: str,
    relevant_history: List[Dict[str, str]],
) -> str:
    """Answer a non-tender question using relevant conversation context."""
    history_text = "\n".join(
        f"{message['role'].upper()}: {message['content']}"
        for message in relevant_history
    ) or "No relevant prior conversation was found."

    prompt = f"""CURRENT QUESTION:
{question}

RELEVANT PREVIOUS CONVERSATION:
{history_text}

Instructions:
- Answer the current question helpfully and naturally.
- Use the previous conversation when it is relevant, including facts the user previously stated.
- Treat statements in conversation history as user-provided context, not automatically verified facts.
- If the user asks about a fact they previously supplied, answer based on that context and make clear when appropriate that it came from the earlier conversation.
- Do not invent facts that are absent from the history. If general knowledge is needed, answer from your knowledge and acknowledge uncertainty where appropriate.
- Do not force the answer to be about tenders unless the user asks about tenders.
"""
    try:
        answer = clean_answer(
            _generate_model_text(
                prompt,
                system_instruction=(
                    "You are TenderIQ's conversational assistant. Use relevant conversation "
                    "history to resolve references and personalize continuity. Be accurate, "
                    "concise, and do not claim that temporary conversation history is permanent."
                ),
            )
        )
        return answer or "I couldn't find enough context in our conversation to answer that confidently."
    except Exception:
        logger.exception("General conversation answer generation failed")
        return "I can't answer that right now."


# ============================================================
# RESULT HELPERS
# ============================================================

def get_chunk(result: Dict[str, Any]) -> Dict[str, Any]:
    chunk = result.get("chunk")

    if isinstance(chunk, dict):
        return chunk

    return {}


def get_field(result: Dict[str, Any]) -> str:
    field = (
        result.get("field")
        or get_chunk(result).get("field")
        or ""
    )

    return str(field).strip()


def get_value(result: Dict[str, Any]) -> str:
    value = result.get("value")

    if value is None:
        value = get_chunk(result).get("value")

    if value is None:
        return ""

    return str(value).strip()


def get_text(result: Dict[str, Any]) -> str:
    chunk = get_chunk(result)

    text = (
        chunk.get("text")
        or result.get("text")
        or chunk.get("embedding_text")
        or ""
    )

    return str(text).strip()


def get_chunk_id(result: Dict[str, Any]) -> str:
    chunk = get_chunk(result)

    return str(
        chunk.get("chunk_id")
        or result.get("chunk_id")
        or ""
    ).strip()


def combined_text(result: Dict[str, Any]) -> str:
    return normalize(
        get_field(result)
        + " "
        + get_value(result)
        + " "
        + get_text(result)
    )


# ============================================================
# BID FILTER
# ============================================================

def filter_results_by_bid(
    results: List[Dict[str, Any]],
    bid_number: str,
) -> List[Dict[str, Any]]:

    if not results:
        return []

    if not bid_number:
        return results

    target = bid_number.upper()

    filtered = []

    for result in results:

        chunk = get_chunk(result)

        result_bid = str(
            result.get("bid_number")
            or chunk.get("bid_number")
            or ""
        ).upper()

        # STRICT BID ISOLATION:
        # Never allow a result with a missing bid number.
        if not result_bid:
            continue

        if result_bid == target:
            filtered.append(result)

    return filtered


# ============================================================
# DIRECT ANSWER
# ============================================================

def direct_answer(
    result: Dict[str, Any],
) -> Optional[str]:

    direct = result.get("_direct_answer")

    if direct:
        return str(direct).strip()

    value = get_value(result)

    if value:
        return value

    return None


# ============================================================
# FIND FIELD
# ============================================================

def find_field(
    results: List[Dict[str, Any]],
    phrases: List[str],
) -> Optional[Dict[str, Any]]:

    for result in results:

        field = normalize(get_field(result))
        value = get_value(result)

        if not field or not value:
            continue

        for phrase in phrases:

            phrase_norm = normalize(phrase)

            if (
                field == phrase_norm
                or phrase_norm in field
            ):
                return result

    return None


# ============================================================
# EXACT ANSWERS
# ============================================================

def answer_exact(
    results: List[Dict[str, Any]],
    question_type: str,
) -> Optional[str]:

    if not results:
        return None

    # ========================================================
    # HEADER / TENDER DATE
    # ========================================================

    if question_type == "start_date":
        for result in results:
            value = direct_answer(result)
            if value and re.fullmatch(r"\d{2}-\d{2}-\d{4}", value):
                return f"The tender document date is {value}."
            match = re.search(
                r"\bDated\s*:\s*(\d{2}-\d{2}-\d{4})",
                get_text(result),
                flags=re.IGNORECASE,
            )
            if match:
                return f"The tender document date is {match.group(1)}."

    # ========================================================
    # BID TO RA / REVERSE AUCTION
    # ========================================================

    elif question_type == "bid_to_ra":
        result = find_field(
            results,
            ["Bid to RA enabled", "Bid to RA", "Reverse Auction Enabled"],
        )
        if result:
            return f"Bid to RA (reverse auction) is {direct_answer(result)}."
        for result in results:
            match = re.search(
                r"Bid to RA enabled\s*\|\s*(Yes|No)",
                get_text(result),
                flags=re.IGNORECASE,
            )
            if match:
                return f"Bid to RA (reverse auction) is {match.group(1)}."

    # ========================================================
    # GRIEVANCE REDRESSAL CONTACT
    # ========================================================

    elif question_type == "grievance_contact":
        result = find_field(
            results,
            ["Contact details of Grievance redressal", "Grievance redressal"],
        )
        if result:
            return f"Grievance redressal contact details: {direct_answer(result)}"
        for result in results:
            text = get_text(result)
            match = re.search(
                r"Contact details of Grievance redressal\s*\|\s*(.*?)(?=\s+(?:Total Quantity|Item Category|GeMARPTS)|$)",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if match:
                return "Grievance redressal contact details: " + match.group(1).strip()

    # ========================================================
    # EMD
    # ========================================================

    if question_type == "emd":

        result = find_field(
            results,
            [
                "EMD Amount",
                "Earnest Money Deposit Amount",
            ],
        )

        if result:
            return direct_answer(result)

        for result in results:

            text = get_text(result)

            match = re.search(
                r"EMD\s+Amount\s*\|\s*([^\r\n|]+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:

                value = match.group(1).strip()

                value = re.match(
                    r"[\d,]+",
                    value,
                )

                if value:
                    return value.group(0)

    # ========================================================
    # BID OPENING
    # ========================================================

    elif question_type == "bid_opening":

        result = find_field(
            results,
            [
                "Bid Opening Date/Time",
                "Bid Opening Date",
                "Bid Opening Time",
            ],
        )

        if result:

            value = direct_answer(result)

            if value:
                return (
                    f"The bid opening date/time is "
                    f"{value}."
                )

        for result in results:

            text = get_text(result)

            match = re.search(
                r"Bid Opening Date/Time\s*\|\s*([^\r\n|]+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:

                return (
                    "The bid opening date/time is "
                    + match.group(1).strip()
                    + "."
                )

    # ========================================================
    # BID END
    # ========================================================

    elif question_type == "bid_end":

        result = find_field(
            results,
            [
                "Bid End Date/Time",
                "Bid End Date",
                "Bid End Time",
            ],
        )

        if result:

            value = direct_answer(result)

            if value:
                return (
                    "The bid end date/time is "
                    f"{value}."
                )

        for result in results:

            text = get_text(result)

            match = re.search(
                r"Bid End Date/Time\s*\|\s*([^\r\n|]+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:

                return (
                    "The bid end date/time is "
                    + match.group(1).strip()
                    + "."
                )

    # ========================================================
    # BID VALIDITY
    # ========================================================

    elif question_type == "bid_validity":

        result = find_field(
            results,
            [
                "Bid Offer Validity",
                "Bid Offer Validity (From End Date)",
                "Bid Validity",
            ],
        )

        if result:

            value = direct_answer(result)

            if value:
                return (
                    "The bid offer is valid for "
                    f"{value}."
                )

        for result in results:

            text = get_text(result)

            match = re.search(
                r"Bid Offer Validity(?:\s*\(From End Date\))?"
                r"\s*\|\s*([^\r\n|]+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:

                return (
                    "The bid offer is valid for "
                    + match.group(1).strip()
                    + "."
                )

    # ========================================================
    # TOTAL QUANTITY
    # ========================================================

    elif question_type == "total_quantity":

        result = find_field(
            results,
            [
                "Total Quantity",
                "Quantity Required",
                "Required Quantity",
            ],
        )

        if result:

            value = direct_answer(result)

            if value:
                return (
                    "The total quantity is "
                    f"{value}."
                )

    # ========================================================
    # BID TYPE
    # ========================================================

    elif question_type == "bid_type":

        result = find_field(
            results,
            [
                "Type of Bid",
            ],
        )

        if result:

            value = direct_answer(result)

            if value:
                return (
                    f"The type of bid is {value}."
                )

        for result in results:

            text = normalize(get_text(result))

            if "two packet bid" in text:

                return (
                    "The type of bid is "
                    "Two Packet Bid."
                )

    # ========================================================
    # MINISTRY
    # ========================================================

    elif question_type == "ministry":

        result = find_field(
            results,
            [
                "Ministry/State Name",
                "Ministry Name",
            ],
        )

        if result:

            return (
                "The ministry is "
                f"{direct_answer(result)}."
            )

        for result in results:

            match = re.search(
                r"Ministry/State Name\s*\|\s*([^\r\n|]+)",
                get_text(result),
                flags=re.IGNORECASE,
            )

            if match:

                return (
                    "The ministry is "
                    + match.group(1).strip()
                    + "."
                )

    # ========================================================
    # DEPARTMENT
    # ========================================================

    elif question_type == "department":

        result = find_field(
            results,
            [
                "Department Name",
            ],
        )

        if result:

            return (
                f"The department is "
                f"{direct_answer(result)}."
            )

    # ========================================================
    # ORGANISATION
    # ========================================================

    elif question_type == "organisation":

        result = find_field(
            results,
            [
                "Organisation Name",
                "Organization Name",
            ],
        )

        if result:

            return (
                f"The organisation is "
                f"{direct_answer(result)}."
            )

    # ========================================================
    # OFFICE
    # ========================================================

    elif question_type == "office":

        result = find_field(
            results,
            [
                "Office Name",
            ],
        )

        if result:

            return (
                f"The office is "
                f"{direct_answer(result)}."
            )

    # ========================================================
    # ITEM CATEGORY
    # ========================================================

    elif question_type == "item_category":

        result = find_field(
            results,
            [
                "Item Category",
            ],
        )

        if result:

            return (
                f"The item category is "
                f"{direct_answer(result)}."
            )

    # ========================================================
    # PRODUCT
    # ========================================================

    elif question_type == "product":

        result = find_field(
            results,
            [
                "Item Category",
                "Product",
                "Product Name",
            ],
        )

        if result:

            return (
                f"The product/item is "
                f"{direct_answer(result)}."
            )

    # ========================================================
    # AUTO EXTENSION COUNT
    # ========================================================

    elif question_type == "auto_extension_count":

        result = find_field(
            results,
            [
                "Number of Auto Extension count",
                "Auto Extension Count",
            ],
        )

        if result:

            return (
                "The auto-extension count is "
                f"{direct_answer(result)}."
            )

        for result in results:

            match = re.search(
                r"Number of Auto Extension count\s*\|\s*(\d+)",
                get_text(result),
                flags=re.IGNORECASE,
            )

            if match:

                return (
                    "The auto-extension count is "
                    f"{match.group(1)}."
                )

    # ========================================================
    # AUTO EXTENSION DAYS
    # ========================================================

    elif question_type == "auto_extension_days":

        result = find_field(
            results,
            [
                "Number of days for which Bid would be auto-extended",
                "Number of days for which Bid would be auto - extended",
            ],
        )

        if result:

            return (
                "The bid will be auto-extended for "
                f"{direct_answer(result)}."
            )

        for result in results:

            match = re.search(
                r"Number of days for which Bid would be auto\s*-\s*"
                r"extended\s*\|\s*([^\r\n|]+)",
                get_text(result),
                flags=re.IGNORECASE,
            )

            if match:

                return (
                    "The bid will be auto-extended for "
                    f"{match.group(1).strip()}."
                )

    # ========================================================
    # TECHNICAL CLARIFICATION
    # ========================================================

    elif question_type == "technical_clarification":

        result = find_field(
            results,
            [
                "Time allowed for Technical Clarifications during technical evaluation",
            ],
        )

        if result:

            return (
                "The time allowed for technical clarifications "
                f"is {direct_answer(result)}."
            )

        for result in results:

            match = re.search(
                r"Time allowed for Technical Clarifications during "
                r"technical evaluation\s*\|\s*([^\r\n|]+)",
                get_text(result),
                flags=re.IGNORECASE,
            )

            if match:

                return (
                    "The time allowed for technical clarifications "
                    f"is {match.group(1).strip()}."
                )

    return None


# ============================================================
# BENEFICIARY
# ============================================================

def extract_beneficiary(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    # ========================================================
    # 1. Try structured Beneficiary field with a value
    # ========================================================

    result = find_field(
        results,
        [
            "Beneficiary",
        ],
    )

    if result:
        value = direct_answer(result)

        if value:
            return value

    # ========================================================
    # 2. Check raw text for a blank Beneficiary field
    # ========================================================

    for result in results:

        text = get_text(result)

        if not text:
            continue

        lines = [
            line.strip()
            for line in text.replace(
                "\r",
                "\n",
            ).splitlines()
            if line.strip()
        ]

        for line in lines:

            normalized = normalize(line)

            # Matches:
            # Beneficiary :
            # Beneficiary:
            # Beneficiary |
            if re.match(
                r"^beneficiary\s*[:|]?\s*$",
                normalized,
                flags=re.IGNORECASE,
            ):
                return (
                    "not specified in the tender document"
                )

    # ========================================================
    # 3. Existing subsection-based fallback
    # ========================================================

    for result in results:

        chunk = get_chunk(result)

        subsection = str(
            chunk.get(
                "subsection_title",
                "",
            )
        ).strip()

        if subsection:

            subsection_norm = normalize(
                subsection
            )

            if (
                "director" in subsection_norm
                and (
                    "beneficiary"
                    in normalize(get_text(result))
                    or
                    "emd"
                    in normalize(get_text(result))
                    or
                    "payment"
                    in normalize(get_text(result))
                    or
                    "address"
                    in normalize(get_text(result))
                )
            ):
                return subsection

    # ========================================================
    # 4. Existing raw-text Beneficiary:value fallback
    # ========================================================

    for result in results:

        text = get_text(result)

        if not text:
            continue

        match = re.search(
            r"Beneficiary\s*[:|]\s*([^\n|]+)",
            text,
            flags=re.IGNORECASE,
        )

        if match:

            value = match.group(1).strip()

            if (
                value
                and len(value) > 2
                and normalize(value)
                not in {
                    "beneficiary",
                    "b",
                    "b /beneficiary",
                }
            ):
                return value

    return None

# ============================================================
# DOCUMENTS REQUIRED
# ============================================================

def answer_documents(
    results: List[Dict[str, Any]],
) -> Optional[str]:
    """Return concise detailed document names and the original GeM checklist.

    The structured field may be missing from a retrieved result even when its
    row is present in the chunk text. Therefore, inspect both result metadata
    and raw chunk text. Keep the source heading exactly as "Document required
    from seller" for the generic checklist.
    """
    all_text_parts: List[str] = []
    generic_items: List[str] = []
    generic_conditions: List[str] = []
    seen_generic = set()

    def add_generic_value(value: str) -> None:
        value = re.sub(r"\s+", " ", str(value or "")).strip(" |;\t\r\n")
        if not value:
            return
        pieces = re.split(
            r"\*?\s*in case any bidder",
            value,
            maxsplit=1,
            flags=re.IGNORECASE,
        )
        checklist_text = pieces[0]
        if len(pieces) > 1:
            condition = (
                "In case any bidder is seeking exemption from Experience / "
                "Turnover Criteria, supporting documents proving eligibility "
                "for exemption must be uploaded for evaluation by the buyer."
            )
            if condition.casefold() not in {x.casefold() for x in generic_conditions}:
                generic_conditions.append(condition)

        for item in checklist_text.split(","):
            item = re.sub(r"\s+", " ", item).strip(" ;\t\r\n")
            if item and item.casefold() not in seen_generic:
                seen_generic.add(item.casefold())
                generic_items.append(item)

    for result in results or []:
        field = normalize(get_field(result))
        value = str(get_value(result) or "").strip()
        chunk = result.get("chunk") or {}
        text = str(get_text(result) or chunk.get("text") or "").strip()
        if text:
            all_text_parts.append(text)

        is_generic_document_field = (
            "document required from seller" in field
            or "documents required from seller" in field
            or field in {"document required", "documents required"}
        )
        if value and is_generic_document_field:
            add_generic_value(value)

        # Fallback: some retriever results expose the original row only in
        # chunk text, not in result.field/result.value. Parse that row too.
        if text:
            row_match = re.search(
                r"(?:document\s+required\s+from\s+seller|documents\s+required\s+from\s+seller)\s*[|:]\s*([^\n\r]+)",
                text,
                flags=re.IGNORECASE,
            )
            if row_match:
                add_generic_value(row_match.group(1))

    raw_source = "\n".join(all_text_parts)
    source = re.sub(r"\s+", " ", raw_source).strip()

    # Extract concise document names from detailed ATC wording, not full policy
    # paragraphs. Keep conditional language when it affects applicability.
    patterns = [
        (r"(?:undertaking\s*/\s*declaration|undertaking or declaration)[^.]{0,100}?clause\s*(?:no\.?\s*)?29\s+of\s+gem\s+gtc[^.]{0,160}?(?:annexure\s*[-–]?\s*d)?", "Undertaking/Declaration under Clause 29 of GeM GTC (Annexure-D)."),
        (r"seller declaration stating that the offered product is manufactured by them", "Seller declaration confirming the offered product is manufactured by the bidder."),
        (r"(?:declaration from the oem|oem declaration)[^.]{0,220}?make in india[^.]{0,100}", "Make in India declaration from the OEM, where applicable (sample format: Annexure-M)."),
        (r"undertaking/declaration duly signed by the bidder[^.]{0,220}?mse benefits", "Signed MSE Benefits undertaking/declaration."),
        (r"udyam registration certificate[^.]{0,120}(?:mse benefits|availing mse benefits|if applied)?", "Udyam Registration Certificate, if claiming MSE benefits."),
        (r"mandate form[^.]{0,100}annexure\s*[-–]?\s*f", "Mandate Form and Annexure-F."),
        (r"(?:declaration form for gst|gst declaration form)", "GST Declaration Form."),
        (r"supporting documents[^.]{0,180}(?:exemption|relaxation)[^.]{0,120}(?:experience|turnover|criteria)?", "Supporting documents for any claimed experience/turnover exemption or relaxation, if applicable."),
        (r"(?:certificate from the oem|oem certificate)[^.]{0,180}local content", "OEM certificate stating local-content percentage and value-addition locations, if claiming Make in India preference."),
        (r"test certificate\s*\(\s*if applicable\s*\)", "Test certificate, if applicable."),
        (r"e[- ]invoice\s*if applicable[^.;]{0,100}", "E-invoice, if applicable."),
        (r"seller'?s? bank details", "Seller's bank details."),
        (r"original invoice[^.;]{0,100}(?:bill to|shipped to)", 'Original invoice marked “Bill to” and “Shipped to” (after dispatch).'),
    ]

    extracted: List[str] = []
    seen = set()
    for pattern, label in patterns:
        if re.search(pattern, source, flags=re.IGNORECASE):
            key = normalize(label)
            if key not in seen:
                seen.add(key)
                extracted.append(label)

    # Add the checklist under the exact source heading requested by the user.
    for item in generic_items:
        cleaned = re.sub(r"\s+", " ", item).strip()
        if cleaned and normalize(cleaned) not in seen:
            seen.add(normalize(cleaned))
            # Checklist items are rendered separately below, not mixed into
            # the detailed document-name list.

    if not extracted and not generic_items and not generic_conditions:
        return None

    sections: List[str] = []
    if extracted:
        sections.append("Detailed documents identified in the tender:\n" + "\n".join(f"- {item}" for item in extracted))

    if generic_items:
        sections.append("Document required from seller:\n" + "\n".join(f"- {item}" for item in generic_items))

    if generic_conditions:
        sections.append("Conditions:\n" + "\n".join(f"- {item}" for item in generic_conditions))

    return "\n\n".join(sections)


# ============================================================
# TURNOVER
# ============================================================

def answer_turnover(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    for result in results:

        field = normalize(
            get_field(result)
        )

        value = get_value(result)

        if not field or not value:
            continue

        if (
            "minimum average annual turnover"
            in field
            or
            "minimum average annual financial turnover"
            in field
        ):

            return (
                "The minimum average annual turnover is "
                f"{value}."
            )

    for result in results:

        text = get_text(result)

        patterns = [
            r"Minimum Average Annual Turnover\s*\|\s*([^\r\n|]+)",
            r"Minimum average annual financial turnover\s*\|\s*([^\r\n|]+)",
        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                text,
                flags=re.IGNORECASE,
            )

            if match:

                return (
                    "The minimum average annual turnover is "
                    + match.group(1).strip()
                    + "."
                )

    for result in results:

        text = get_text(result)

        if (
            "minimum average annual turnover"
            in normalize(text)
        ):

            match = re.search(
                r"minimum average annual turnover[^\n|]*\|\s*"
                r"([0-9,]+(?:\s*lakh\s*\(s\))?)",
                text,
                flags=re.IGNORECASE,
            )

            if match:

                return (
                    "The minimum average annual turnover is "
                    + match.group(1).strip()
                    + "."
                )

    return None


# ============================================================
# EXPERIENCE
# ============================================================

def answer_experience(results):
    """
    Return only the exact number of years of past experience required.
    """

    for r in results:

        field = str(
            r.get("field", "")
        ).lower().strip()

        value = str(
            r.get("value", "")
        ).strip()

        if (
            "years of past experience required"
            in field
            or
            "years of past experience"
            in field
        ):

            if value:
                return (
                    "The required past experience is "
                    f"{value}."
                )

    for r in results:

        text = str(
            r.get("text", "")
        )

        m = re.search(
            r"Years of Past Experience Required.*?"
            r"\|\s*([0-9]+\s*Year\s*\(s\))",
            text,
            re.I,
        )

        if m:

            return (
                "The required past experience is "
                f"{m.group(1)}."
            )

    return (
        "The past experience requirement "
        "could not be found."
    )


# ============================================================
# WARRANTY
# ============================================================

def answer_warranty(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    clauses = []

    seen = set()

    for result in results:

        text = (
            get_value(result)
            or get_text(result)
        )

        if "warranty" not in normalize(text):
            continue

        key = normalize(text)

        if key in seen:
            continue

        seen.add(key)

        clauses.append(text)

    if not clauses:
        return None

    lines = [
        "The warranty requirements are:"
    ]

    for clause in clauses:

        if len(clause) > 1500:

            clause = (
                clause[:1500].rstrip()
                + "..."
            )

        lines.append(
            f"- {clause}"
        )

    return "\n".join(lines)


# ============================================================
# CERTIFICATES
# ============================================================

def answer_certificates(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    selected = []

    seen = set()

    keywords = [
        "certificate",
        "certification",
        "bis licence",
        "type test",
        "approval certificate",
        "iso 9001",
        "oem authorization",
    ]

    for result in results:

        text = (
            get_value(result)
            or get_text(result)
        )

        text_norm = normalize(text)

        if not any(
            keyword in text_norm
            for keyword in keywords
        ):
            continue

        key = normalize(text)

        if key in seen:
            continue

        seen.add(key)

        selected.append(text)

    if not selected:
        return None

    lines = [
        "The certificates/certifications mentioned in the tender are:"
    ]

    for text in selected:

        if len(text) > 1200:

            text = (
                text[:1200].rstrip()
                + "..."
            )

        lines.append(
            f"- {text}"
        )

    return "\n".join(lines)


# ============================================================
# EMD EXEMPTION
# ============================================================

def answer_emd_exemption(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    for result in results:

        text = get_text(result)

        text_norm = normalize(text)

        if "emd exemption" in text_norm:

            match = re.search(
                r"EMD EXEMPTION:.*?"
                r"(?=Advisory Bank|ePBG Percentage|EMD Amount|$)",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )

            if match:

                return (
                    "The EMD exemption requirement is:\n"
                    + match.group(0).strip()
                )

            return (
                "The EMD exemption information is:\n"
                + text.strip()
            )

    # GeM bid documents may not contain a literal "EMD EXEMPTION"
    # label. In that case report the explicit EMD Detail -> Required value,
    # without claiming a separate exemption that the document does not state.
    for result in results:
        text = get_text(result)
        if re.search(r"EMD Detail", text, flags=re.IGNORECASE):
            match = re.search(
                r"(?:EMD Detail.{0,250}?Required\s*\|\s*(Yes|No)|Required\s*\|\s*(Yes|No).{0,100}?EMD Detail)",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if match:
                required = (match.group(1) or match.group(2)).capitalize()
                if required == "No":
                    return (
                        "The tender states that EMD is not required "
                        "(EMD Detail — Required: No). It does not specify "
                        "a separate EMD exemption field."
                    )
                return (
                    "The tender states that EMD is required "
                    "(EMD Detail — Required: Yes). No separate EMD "
                    "exemption value was found."
                )

    return None


# ============================================================
# PURCHASE PREFERENCE
# ============================================================

def answer_purchase_preference(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    relevant = []

    seen = set()

    for result in results:

        text = (
            get_value(result)
            or get_text(result)
        )

        text_norm = normalize(text)

        if (
            "purchase preference" not in text_norm
            and "make in india" not in text_norm
            and "mii" not in text_norm
        ):
            continue

        key = normalize(text)

        if key in seen:
            continue

        seen.add(key)

        relevant.append(text)

    if not relevant:
        return None

    lines = [
        "The Make in India / purchase preference requirements are:"
    ]

    for text in relevant:

        if len(text) > 1800:

            text = (
                text[:1800].rstrip()
                + "..."
            )

        lines.append(
            f"- {text}"
        )

    return "\n".join(lines)


# ============================================================
# ALLOWED SUPPLIERS
# ============================================================

def answer_allowed_suppliers(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    for result in results:

        text = (
            get_value(result)
            or get_text(result)
        )

        text_norm = normalize(text)

        if (
            "only class-i and class-ii local suppliers"
            in text_norm
        ):

            return (
                "Only Class-I and Class-II local suppliers "
                "are eligible to bid. Non-Local suppliers are "
                "not eligible to participate. Eligible micro and "
                "small enterprises are allowed to participate."
            )

        if (
            "allow participation only from class 1/class 2 local suppliers"
            in text_norm
        ):

            return (
                "Participation is allowed only from "
                "Class 1/Class 2 local suppliers."
            )

    return None


# ============================================================
# TECHNICAL CLARIFICATION
# ============================================================

def answer_technical_clarification(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    result = find_field(
        results,
        [
            "Time allowed for Technical Clarifications during technical evaluation",
        ],
    )

    if result:

        return (
            "The time allowed for technical clarifications "
            f"is {direct_answer(result)}."
        )

    return None


# ============================================================
# AUTO EXTENSION
# ============================================================

def answer_auto_extension(
    results: List[Dict[str, Any]],
    question_type: str,
) -> Optional[str]:

    if question_type == "auto_extension_count":

        result = find_field(
            results,
            [
                "Number of Auto Extension count",
                "Auto Extension Count",
            ],
        )

        if result:

            return (
                "The auto-extension count is "
                f"{direct_answer(result)}."
            )

    if question_type == "auto_extension_days":

        result = find_field(
            results,
            [
                "Number of days for which Bid would be auto-extended",
                "Number of days for which Bid would be auto - extended",
            ],
        )

        if result:

            return (
                "The bid will be auto-extended for "
                f"{direct_answer(result)}."
            )

    return None


# ============================================================
# ELIGIBILITY HELPERS
# ============================================================

def _dedupe(items: List[str]) -> List[str]:

    seen = set()
    output = []

    for item in items:

        item = re.sub(
            r"\s+",
            " ",
            str(item).strip(),
        )

        if not item:
            continue

        key = normalize(item)

        if key in seen:
            continue

        seen.add(key)
        output.append(item)

    return output


def find_text_with_phrase(
    results: List[Dict[str, Any]],
    phrases: List[str],
) -> List[str]:

    output = []

    for result in results:

        text = (
            get_value(result)
            or get_text(result)
        )

        text_norm = normalize(text)

        if not text:
            continue

        if any(
            normalize(phrase) in text_norm
            for phrase in phrases
        ):
            output.append(text)

    return _dedupe(output)


def first_page_value(
    results: List[Dict[str, Any]],
    phrases: List[str],
) -> Optional[str]:

    result = find_field(
        results,
        phrases,
    )

    if result:

        value = direct_answer(result)

        if value:
            return value

    for result in results:

        text = get_text(result)

        for phrase in phrases:

            pattern = (
                re.escape(phrase)
                + r"\s*\|\s*([^\r\n|]+)"
            )

            match = re.search(
                pattern,
                text,
                flags=re.IGNORECASE,
            )

            if match:
                return match.group(1).strip()

    return None


def _all_result_text(
    results: List[Dict[str, Any]],
) -> str:

    parts = []

    for result in results:

        value = get_value(result)
        text = get_text(result)

        if value:
            parts.append(value)

        if text and text != value:
            parts.append(text)

    return "\n".join(parts)


def _sentences(
    text: str,
) -> List[str]:

    text = str(text or "")

    text = text.replace(
        "\r",
        "\n",
    )

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    text = re.sub(
        r"\n{2,}",
        "\n",
        text,
    )

    pieces = re.split(
        r"(?<=[.!?])\s+|\n+",
        text,
    )

    return [
        re.sub(
            r"\s+",
            " ",
            piece,
        ).strip()
        for piece in pieces
        if piece.strip()
    ]


# ============================================================
# EXPERIENCE EXTRACTION
# ============================================================

def extract_experience_value(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    exact_phrases = [
        "years of past experience required",
        "years of past experience",
    ]

    result = find_field(
        results,
        exact_phrases,
    )

    if result:

        value = direct_answer(result)

        if value:
            return value

    for result in results:

        text = get_text(result)

        match = re.search(
            r"Years\s+of\s+Past\s+Experience\s+Required"
            r".*?\|\s*"
            r"([0-9]+(?:\s*Year|\s*Years)\s*\(s\))",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:

            return re.sub(
                r"\s+",
                " ",
                match.group(1),
            ).strip()

    for result in results:

        text = get_text(result)

        match = re.search(
            r"Years\s+of\s+Past\s+Experience\s+Required"
            r".{0,250}?\|\s*([0-9]+)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:

            return (
                f"{match.group(1)} Year (s)"
            )

    return None


def extract_experience_clause(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    clauses = []

    for result in results:

        field = normalize(
            get_field(result)
        )

        value = get_value(result)

        if (
            "experience criteria" in field
            and value
        ):
            clauses.append(value)
            continue

        text = get_text(result)

        match = re.search(
            r"Experience\s+Criteria\s*[:|]\s*"
            r"(.*?)"
            r"(?="
            r"The\s+minimum\s+average\s+annual\s+financial\s+turnover"
            r"|Minimum\s+Average\s+Annual\s+Financial\s+Turnover"
            r"|Bidder\s+Turnover"
            r"|$)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:
            clauses.append(
                match.group(1).strip()
            )

    clauses = _dedupe(clauses)

    if not clauses:
        return None

    clause = max(
        clauses,
        key=len,
    )

    clause = re.sub(
        r"\s+",
        " ",
        clause,
    ).strip()

    if len(clause) > 1800:
        clause = (
            clause[:1800].rstrip()
            + "..."
        )

    return clause


# ============================================================
# TURNOVER EXTRACTION
# ============================================================

def extract_turnover_value(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    exact_phrases = [
        "Minimum Average Annual Turnover",
        "Minimum Average Annual Financial Turnover",
        "Minimum average annual financial turnover",
    ]

    result = find_field(
        results,
        exact_phrases,
    )

    if result:

        value = direct_answer(result)

        if value:
            return value

    patterns = [
        r"Minimum\s+Average\s+Annual\s+Turnover\s*\|\s*([^\r\n|]+)",
        r"Minimum\s+Average\s+Annual\s+Financial\s+Turnover\s*\|\s*([^\r\n|]+)",
    ]

    for result in results:

        text = get_text(result)

        for pattern in patterns:

            match = re.search(
                pattern,
                text,
                flags=re.IGNORECASE,
            )

            if match:

                value = match.group(1).strip()

                numeric = re.search(
                    r"([0-9][0-9,]*(?:\s*Lakh\s*\(s\))?)",
                    value,
                    flags=re.IGNORECASE,
                )

                if numeric:
                    return numeric.group(1).strip()

                return value

    for result in results:

        text = get_text(result)

        match = re.search(
            r"(?:minimum\s+average\s+annual\s+financial\s+turnover"
            r"|minimum\s+average\s+annual\s+turnover)"
            r".{0,300}?"
            r"([0-9][0-9,]*)\s*Lakh",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:
            return (
                f"{match.group(1)} Lakh"
            )

    return None


def extract_turnover_clause(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    clauses = []

    for result in results:

        field = normalize(
            get_field(result)
        )

        value = get_value(result)

        if (
            "minimum average annual financial turnover"
            in field
            or
            "minimum average annual turnover"
            in field
        ):

            if value:
                clauses.append(value)
                continue

        text = get_text(result)

        match = re.search(
            r"(The\s+minimum\s+average\s+annual\s+financial\s+turnover"
            r".*?)"
            r"(?="
            r"Experience\s+Criteria"
            r"|Past\s+Experience"
            r"|MSE"
            r"|Startup"
            r"|Registration"
            r"|Product"
            r"|GST"
            r"|$)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:
            clauses.append(
                match.group(1).strip()
            )

    clauses = _dedupe(clauses)

    if not clauses:
        return None

    clause = max(
        clauses,
        key=len,
    )

    clause = re.sub(
        r"\s+",
        " ",
        clause,
    ).strip()

    if len(clause) > 1600:
        clause = (
            clause[:1600].rstrip()
            + "..."
        )

    return clause


# ============================================================
# FINANCIAL STANDING
# ============================================================

def extract_financial_standing(
    results: List[Dict[str, Any]],
) -> List[str]:

    output = []

    for result in results:

        field = normalize(
            get_field(result)
        )

        value = get_value(result)
        text = get_text(result)

        # Exact structured field.
        if (
            "bidder financial standing"
            in field
            and value
        ):
            output.append(value)

        # Exact net-worth field.
        if (
            "net worth"
            in field
            and value
        ):
            output.append(value)

        # Raw financial-standing clause.
        match = re.search(
            r"Bidder\s+financial\s+standing\s*:\s*"
            r"(.*?)"
            r"(?="
            r"\n[A-Z][A-Za-z /()-]{2,60}:"
            r"|NET\s+WORTH\s*:"
            r"|$)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:
            output.append(
                match.group(1).strip()
            )

        # Raw net-worth clause.
        match = re.search(
            r"NET\s+WORTH\s*:\s*"
            r"(.*?)"
            r"(?="
            r"\n[A-Z][A-Za-z /()-]{2,60}:"
            r"|$)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:
            output.append(
                match.group(1).strip()
            )

    cleaned = []

    for item in _dedupe(output):

        item = re.sub(
            r"\s+",
            " ",
            item,
        ).strip()

        item = item.strip(
            " :-|"
        )

        if item:
            cleaned.append(item)

    return _dedupe(cleaned)


# ============================================================
# REGISTRATION / EMPANELMENT
# ============================================================

def extract_registration_requirement(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    combined = _all_result_text(results)

    combined = re.sub(
        r"\s+",
        " ",
        combined,
    ).strip()

    normalized_combined = normalize(
        combined
    )

    if (
        "contract shall be awarded to only such sellers"
        in normalized_combined
    ):

        match = re.search(
            r"(Contract\s+shall\s+be\s+awarded\s+to\s+only\s+such\s+sellers"
            r".{0,900}?"
            r"(?:Any\s+DRDO\s+Lab)"
            r".*?)"
            r"(?="
            r"GST"
            r"|Make\s+in\s+India"
            r"|MII"
            r"|Payment"
            r"|Delivery"
            r"|Warranty"
            r"|$)",
            combined,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:

            clause = re.sub(
                r"\s+",
                " ",
                match.group(1),
            ).strip()

            return clause

    for result in results:

        field = normalize(
            get_field(result)
        )

        value = get_value(result)
        text = get_text(result)

        if (
            "registration / empanelment requirement"
            in field
            and value
        ):

            clause = value

            if (
                "any drdo lab"
                not in normalize(clause)
            ):

                for other in results:

                    other_text = (
                        get_value(other)
                        or get_text(other)
                    )

                    if (
                        "any drdo lab"
                        in normalize(other_text)
                    ):

                        clause += " Any DRDO Lab"
                        break

            return re.sub(
                r"\s+",
                " ",
                clause,
            ).strip()

        match = re.search(
            r"Registration\s*/\s*Empanelment\s+Requirement"
            r"\s*[:|]\s*"
            r"(.*?)"
            r"(?="
            r"GST"
            r"|Make\s+in\s+India"
            r"|MII"
            r"|Payment"
            r"|Delivery"
            r"|Warranty"
            r"|$)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:

            clause = re.sub(
                r"\s+",
                " ",
                match.group(1),
            ).strip()

            return clause

    return None


# ============================================================
# MII
# ============================================================

def extract_mii_requirements(
    results: List[Dict[str, Any]],
) -> List[str]:

    candidates = []

    for result in results:

        value = get_value(result)
        text = get_text(result)

        for source_text in [
            value,
            text,
        ]:

            if not source_text:
                continue

            for sentence in _sentences(
                source_text
            ):

                s = normalize(
                    sentence
                )

                if (
                    "class-i and class-ii local suppliers"
                    in s
                    or
                    "class i and class ii local suppliers"
                    in s
                    or
                    "class 1/class 2 local suppliers"
                    in s
                    or
                    "class 1 / class 2 local suppliers"
                    in s
                    or
                    "non-local suppliers"
                    in s
                    or
                    "non local suppliers"
                    in s
                    or
                    "make in india"
                    in s
                    or
                    (
                        "mii" in s
                        and "supplier" in s
                    )
                ):
                    candidates.append(
                        sentence
                    )

    candidates = _dedupe(
        candidates
    )

    selected = []

    for sentence in candidates:

        s = normalize(
            sentence
        )

        if (
            "only class-i and class-ii local suppliers"
            in s
            or
            "only class i and class ii local suppliers"
            in s
            or
            "class 1/class 2 local suppliers"
            in s
            or
            "non-local suppliers are not eligible"
            in s
            or
            "non local suppliers are not eligible"
            in s
        ):
            selected.append(
                sentence
            )

    if not selected:
        selected = candidates[:5]

    return _dedupe(
        selected
    )[:5]


# ============================================================
# PRODUCT QUALIFICATION
# ============================================================

def extract_product_qualification(
    results: List[Dict[str, Any]],
) -> List[str]:

    candidates = []

    for result in results:

        value = get_value(result)
        text = get_text(result)

        for source_text in [
            value,
            text,
        ]:

            if not source_text:
                continue

            for sentence in _sentences(
                source_text
            ):

                s = normalize(
                    sentence
                )

                if (
                    "residual market life"
                    in s
                    or
                    "obsolete"
                    in s
                    or
                    "end-of-life"
                    in s
                    or
                    "end of life"
                    in s
                ):

                    if (
                        "product" in s
                        or
                        "goods" in s
                        or
                        "oem" in s
                        or
                        "market life" in s
                    ):
                        candidates.append(
                            sentence
                        )

    return _dedupe(
        candidates
    )[:6]


# ============================================================
# RELAXATION
# ============================================================

def extract_relaxation(
    results: List[Dict[str, Any]],
) -> Dict[str, Optional[str]]:

    mse = None
    startup = None

    for result in results:

        field = normalize(
            get_field(result)
        )

        value = get_value(result)
        text = get_text(result)

        if (
            "mse purchase preference"
            in field
        ):
            mse = value

        if (
            "startup" in field
            and value
        ):
            startup = value

        if mse is None:

            match = re.search(
                r"MSE\s+Purchase\s+Preference\s*\|\s*"
                r"([^\r\n|]+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:
                mse = match.group(1).strip()

        if startup is None:

            match = re.search(
                r"Startup(?:\s+Purchase\s+Preference)?\s*\|\s*"
                r"([^\r\n|]+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:
                startup = match.group(1).strip()

        # GeM bid-summary chunks often use these exact field labels instead
        # of "MSE Purchase Preference" / "Startup Purchase Preference".
        if mse is None:
            match = re.search(
                r"MSE\s+Relaxation\s+for\s+Years(?:\s+of)?\s+Experience"
                r"(?:\s+and\s+Turnover)?\s*\|\s*([^|\r\n]+)",
                text,
                flags=re.IGNORECASE,
            )
            if match:
                mse = match.group(1).strip()

        if startup is None:
            match = re.search(
                r"Startup\s+Relaxation\s+for\s+Years(?:\s+of)?\s+Experience"
                r"(?:\s+and\s+Turnover)?\s*\|\s*([^|\r\n]+)",
                text,
                flags=re.IGNORECASE,
            )
            if match:
                startup = match.group(1).strip()

    return {
        "mse": mse,
        "startup": startup,
    }


# ============================================================
# ELIGIBILITY ANSWER
# ============================================================

def answer_eligibility(
    results: List[Dict[str, Any]],
) -> Optional[str]:
    """Return a concise, deduplicated eligibility summary from tender evidence.

    Keep the answer focused on actual requirements. Do not append a second
    full-text clause dump after the numbered extractor output.
    """
    if not results:
        return None

    # Gather source text and structured fields from all retrieved evidence.
    source_parts: List[str] = []
    structured_pairs: List[tuple[str, str]] = []
    for result in results:
        chunk = get_chunk(result)
        for candidate in (
            get_text(result),
            str(result.get("text", "") or ""),
            str(chunk.get("embedding_text", "") or ""),
        ):
            candidate = re.sub(r"\s+", " ", candidate).strip()
            if candidate:
                source_parts.append(candidate)
        for item in chunk.get("structured_fields", []) or []:
            if isinstance(item, dict):
                field = str(item.get("field", "") or item.get("normalized_field", "")).strip()
                value = str(item.get("value", "") or "").strip()
                if field and value:
                    structured_pairs.append((field, value))
                    source_parts.append(f"{field} | {value}")

    source_text = " ".join(source_parts)
    source_norm = normalize(source_text)
    sections: List[str] = []

    # Baseline experience / turnover values, when present in retrieved evidence.
    experience_value = extract_experience_value(results)
    if not experience_value:
        match = re.search(
            r"Years\s+of\s+Past\s+Experience\s+Required[^|\r\n]*\|\s*([^|\r\n]+)",
            source_text, re.IGNORECASE,
        )
        if match:
            experience_value = match.group(1).strip()
    if experience_value:
        sections.append(f"- Past experience: {experience_value}.")

    turnover_value = extract_turnover_value(results)
    if not turnover_value:
        match = re.search(
            r"Minimum\s+Average\s+Annual\s+Turnover[^|\r\n]*\|\s*([^|\r\n]+)",
            source_text, re.IGNORECASE,
        )
        if match:
            turnover_value = match.group(1).strip()
    if turnover_value:
        sections.append(f"- Turnover: {turnover_value}.")
    else:
        match = re.search(r"Turnover\s+eligibility\s+criteria\s*\|\s*([^|\r\n]+)", source_text, re.IGNORECASE)
        if match:
            sections.append(f"- Turnover: {match.group(1).strip()}.")

    # Detect the four narrative exemptions, but summarize rather than echoing
    # multi-sentence paragraphs. Include a point only when source evidence exists.
    has_mse_exp = has_mse_turnover = False
    has_startup_exp = has_startup_turnover = False
    clause_boundary = re.compile(
        r"(?i)(?=if the bidder is a micro or small enterprise|"
        r"if the bidder is a dpiit registered startup|"
        r"purchase preference to micro and small enterprises\s*\(mses\)\s*:|"
        r"estimated bid value indicated above)"
    )
    for candidate in source_parts:
        for clause in clause_boundary.split(candidate):
            low_clause = normalize(clause)
            if low_clause.startswith("if the bidder is a micro or small enterprise"):
                if "experience criteria" in low_clause:
                    has_mse_exp = True
                if "bidder turnover" in low_clause or "oem average turnover" in low_clause:
                    has_mse_turnover = True
            elif low_clause.startswith("if the bidder is a dpiit registered startup"):
                if "experience criteria" in low_clause:
                    has_startup_exp = True
                if "bidder turnover" in low_clause or "oem average turnover" in low_clause:
                    has_startup_turnover = True

    # Structured summary flags can establish that the tender marks relaxation
    # as available, but do not by themselves prove every specific exemption.
    relaxation = extract_relaxation(results)
    mse_flag = str(relaxation.get("mse") or "").strip()
    startup_flag = str(relaxation.get("startup") or "").strip()
    for field, value in structured_pairs:
        field_norm = normalize(field)
        if "mse" in field_norm and "relaxation" in field_norm and value:
            mse_flag = value
        if "startup" in field_norm and "relaxation" in field_norm and value:
            startup_flag = value

    if has_mse_exp or has_mse_turnover or (mse_flag and "yes" in mse_flag.lower()):
        details = []
        if has_mse_exp:
            details.append("experience")
        if has_mse_turnover:
            details.append("bidder turnover and, for an MSE OEM, OEM average turnover")
        if details:
            sections.append(
                "- MSE relaxation: eligible Micro/Small Enterprises may receive relaxation from "
                + " and ".join(details)
                + ", subject to meeting quality/technical specifications and submitting supporting documents."
            )
        elif mse_flag:
            sections.append(f"- MSE relaxation flag: {mse_flag} (the detailed exemption clauses were not found in the retrieved text).")

    if has_startup_exp or has_startup_turnover or (startup_flag and "yes" in startup_flag.lower()):
        details = []
        if has_startup_exp:
            details.append("experience")
        if has_startup_turnover:
            details.append("bidder turnover and, for a DPIIT-registered OEM, OEM average turnover")
        if details:
            sections.append(
                "- DPIIT startup relaxation: eligible registered startups may receive relaxation from "
                + " and ".join(details)
                + ", subject to meeting quality/technical specifications and submitting supporting documents."
            )
        elif startup_flag:
            sections.append(f"- Startup relaxation flag: {startup_flag} (the detailed exemption clauses were not found in the retrieved text).")

    # Summarize MSE purchase preference using the relevant clause/fields only.
    has_mse_purchase = (
        "purchase preference to micro and small enterprises" in source_norm
        or any("purchase preference to micro and small enterprises" in normalize(field) for field, _ in structured_pairs)
    )
    if has_mse_purchase:
        sections.append(
            "- MSE purchase preference: requires a valid Udyam certificate and online validation; "
            "the bidder must be the product manufacturer/OEM or the service provider. Traders/resellers are excluded; supporting evidence is required."
        )

    # Use explicit bid-summary field, rather than treating a policy citation as
    # proof that Make-in-India preference applies.
    mii_value = None
    for field, value in structured_pairs:
        if "mii purchase preference" in normalize(field):
            mii_value = value
            break
    if mii_value and normalize(mii_value) in {"no", "yes", "yes | complete", "no | complete"}:
        sections.append(f"- Make in India purchase preference: {mii_value.split('|')[0].strip()}.")

    # Compact document requirements; avoid reproducing the whole ATC field.
    docs = answer_documents(results)
    docs_value = None
    for field, value in structured_pairs:
        if "document required from seller" in normalize(field):
            docs_value = value
            break
    if docs_value or docs:
        document_summary = "Experience Criteria certificate and supporting documents for any claimed MSE/startup exemption."
        sections.append(f"- Documents: {document_summary}")

    # Estimated bid value is a clarification, not a bidder qualification criterion.
    if "estimated bid value indicated above" in source_norm:
        sections.append(
            "- Estimated bid value: used for EMD guidance and certain eligibility calculations; it does not set the bidder's quoted price."
        )

    # Stable de-duplication: repeated overlapping Chroma chunks must not repeat bullets.
    deduped: List[str] = []
    seen = set()
    for section in sections:
        key = normalize(section)
        if key not in seen:
            seen.add(key)
            deduped.append(section)

    if not deduped:
        return None
    return "Key eligibility requirements:\n" + "\n".join(deduped)


# ============================================================
# FIRST-PAGE / CHUNK 00000 SUPPORT
# ============================================================

@lru_cache(maxsize=32)
def load_first_page_chunk(
    bid_number: str,
) -> Optional[Dict[str, Any]]:

    """
    Load chunk 00000 directly from chunks.json when eligibility
    retrieval did not return it.

    This ensures that exact first-page values such as:
        - turnover
        - past experience
        - MSE relaxation
        - startup relaxation

    are still available to deterministic eligibility extraction.
    """

    chunks_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "chunks"
        / "chunks.json"
    )

    if not chunks_path.exists():

        print(
            "\nWarning: chunks.json not found at:"
            f"\n{chunks_path}"
        )

        return None

    try:

        with chunks_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

    except Exception as exc:

        print(
            "\nWarning: Could not load first-page chunk:"
            f" {exc}"
        )

        return None

    target = (
        str(bid_number or "")
        .upper()
        .strip()
    )

    def walk(obj):

        if isinstance(obj, dict):

            chunk_id = str(
                obj.get(
                    "chunk_id",
                    "",
                )
            ).strip()

            obj_bid = str(
                obj.get(
                    "bid_number",
                    "",
                )
            ).upper().strip()

            if (
                chunk_id
                and (
                    chunk_id == "00000"
                    or chunk_id.endswith("00000")
                )
                and (
                    not obj_bid
                    or obj_bid == target
                    or target in str(obj).upper()
                )
            ):

                return obj

            for value in obj.values():

                found = walk(value)

                if found is not None:
                    return found

        elif isinstance(obj, list):

            for item in obj:

                found = walk(item)

                if found is not None:
                    return found

        return None

    return walk(data)


def ensure_first_page_for_eligibility(
    results: List[Dict[str, Any]],
    bid_number: str,
) -> List[Dict[str, Any]]:

    """
    Guarantee that chunk 00000 is present for eligibility.

    If the retriever already returned it, do nothing.

    Otherwise load it directly from chunks.json and prepend it.
    """

    if not results:
        results = []

    for result in results:

        chunk_id = get_chunk_id(
            result
        )

        if (
            chunk_id == "00000"
            or chunk_id.endswith("00000")
        ):
            return results

    first_page = load_first_page_chunk(
        bid_number
    )

    if first_page is None:
        return results

    first_page_bid = str(
        first_page.get(
            "bid_number",
            "",
        )
    ).strip()

    # Safety check.
    if (
        first_page_bid
        and
        first_page_bid.upper()
        != bid_number.upper()
    ):
        return results

    wrapped = {
        "chunk": first_page,
        "bid_number": (
            first_page_bid
            or bid_number
        ),
        "score": 0.0,
        "retrieval_mode": "FIRST_PAGE_ELIGIBILITY",
    }

    return [
        wrapped
    ] + results


def ensure_eligibility_evidence(
    results: List[Dict[str, Any]],
    bid_number: str,
) -> List[Dict[str, Any]]:
    """
    Recover eligibility-related chunks for the selected bid when semantic /
    category retrieval returns only a partial set. This is deliberately scoped
    to the selected bid and reads the same processed chunks.json used by the
    retriever.
    """
    chunks_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "chunks"
        / "chunks.json"
    )
    if not chunks_path.exists():
        return results

    terms = (
        "years of past experience required",
        "experience criteria",
        "relaxation from experience criteria",
        "minimum average annual turnover",
        "turnover eligibility criteria",
        "relaxation from turnover criteria",
        "mse relaxation",
        "startup relaxation",
        "relaxation for years of experience",
        "document required from seller",
        "supporting documents to prove",
        "eligibility criteria",
        "eligible to bid",
        "quality and technical specifications",
        "financial standing",
        "net worth",
        "registration / empanelment requirement",
        "purchase preference to micro and small enterprises",
        "if the bidder is a micro or small enterprise",
        "if the bidder is a dpiit registered startup",
        "bidder turnover",
        "oem average turnover",
        "estimated bid value indicated above",
        "past performance",
        "land border",
    )

    try:
        with chunks_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except Exception as exc:
        print(f"Warning: Could not expand eligibility evidence: {exc}")
        return results

    chunks = data if isinstance(data, list) else (
        data.get("chunks") or data.get("data") or []
        if isinstance(data, dict) else []
    )
    target_bid = str(bid_number or "").strip().upper()
    existing_ids = {
        get_chunk_id(result)
        for result in results
        if get_chunk_id(result)
    }

    expanded = list(results)
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        chunk_bid = str(chunk.get("bid_number") or "").strip().upper()
        if chunk_bid != target_bid:
            continue

        chunk_id = str(chunk.get("chunk_id") or "").strip()
        if not chunk_id or chunk_id in existing_ids:
            continue

        text = " ".join([
            str(chunk.get("text") or ""),
            str(chunk.get("embedding_text") or ""),
            " ".join(
                f"{item.get('field', '')} {item.get('value', '')}"
                for item in (chunk.get("structured_fields") or [])
                if isinstance(item, dict)
            ),
        ]).lower()

        if any(term in text for term in terms):
            expanded.append({
                "chunk": chunk,
                "chunk_id": chunk_id,
                "bid_number": target_bid,
                "score": 1.0,
                "retrieval_mode": "ELIGIBILITY_EVIDENCE_FALLBACK",
                "match_type": "eligibility_text_fallback",
            })
            existing_ids.add(chunk_id)

    return expanded


# ============================================================
# CONTEXT BUILDER
# ============================================================

def build_context(
    results: List[Dict[str, Any]],
) -> str:

    if not results:
        return ""

    blocks = []

    seen = set()

    for index, result in enumerate(
        results,
        start=1,
    ):

        chunk_id = get_chunk_id(
            result
        )

        if (
            chunk_id
            and
            chunk_id in seen
        ):
            continue

        if chunk_id:
            seen.add(
                chunk_id
            )

        chunk = get_chunk(
            result
        )

        bid = (
            result.get(
                "bid_number"
            )
            or
            chunk.get(
                "bid_number"
            )
            or
            ""
        )

        page_start = chunk.get(
            "page_start"
        )

        page_end = chunk.get(
            "page_end"
        )

        field = get_field(
            result
        )

        value = get_value(
            result
        )

        text = get_text(
            result
        )

        block = [
            f"SOURCE {index}",
            f"Bid Number: {bid}",
            f"Page: {page_start}-{page_end}",
        ]

        if field:

            block.append(
                f"FIELD: {field}"
            )

        if value:

            block.append(
                f"VALUE: {value}"
            )

        if text:

            block.append(
                f"TEXT: {text}"
            )

        blocks.append(
            "\n".join(block)
        )

    return (
        "\n\n---\n\n".join(blocks)
    )[:MAX_CONTEXT_CHARS]


# ============================================================
# QWEN PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a Tender Document Question Answering Assistant.

STRICT RULES:

1. Use ONLY the supplied tender context.
2. Do not use outside knowledge.
3. Never guess or invent information.
4. Preserve dates, numbers, amounts and units exactly.
5. Never mix different bid numbers.
6. Answer the user's question directly.
7. If the context genuinely does not contain the answer, say:
   "The information is not available in the retrieved tender documents."
8. Do not mention FAISS, embeddings, retrieval, RAG or internal implementation.
"""


# def generate_answer(
#     question: str,
#     context: str,
# ) -> str:

#     if not context:
#         return NOT_AVAILABLE

#     prompt = f"""
# QUESTION:
# {question}

# TENDER CONTEXT:
# {context}

# Answer the question using ONLY the tender context.
# """

#     try:

#         response = ollama.chat(
#             model=MODEL_NAME,
#             messages=[
#                 {
#                     "role": "system",
#                     "content": SYSTEM_PROMPT.strip(),
#                 },
#                 {
#                     "role": "user",
#                     "content": prompt,
#                 },
#             ],
#         )

#         answer = ""

#         if isinstance(
#             response,
#             dict,
#         ):

#             message = response.get(
#                 "message",
#                 {},
#             )

#             if isinstance(
#                 message,
#                 dict,
#             ):

#                 answer = message.get(
#                     "content",
#                     "",
#                 )

#         else:

#             message = getattr(
#                 response,
#                 "message",
#                 None,
#             )

#             if message:

#                 answer = getattr(
#                     message,
#                     "content",
#                     "",
#                 )

#         answer = clean_answer(
#             answer
#         )

#         if not answer:
#             return NOT_AVAILABLE

#         return answer

#     except Exception as exc:

#         print(
#             f"\nWarning: Qwen generation failed: {exc}"
#         )

#         return NOT_AVAILABLE

def generate_answer(
    question: str,
    context: str,
) -> str:

    if not context:
        logger.warning("Answer generation skipped because retrieved context is empty")
        return NOT_AVAILABLE

    logger.info(
        "Starting LLM answer generation | context_chars=%s",
        len(context),
    )

    prompt = f"""
QUESTION:
{question}

TENDER CONTEXT:
{context}

Answer the question using ONLY the tender context.
"""

    try:

        answer = _generate_model_text(
            prompt,
            system_instruction=SYSTEM_PROMPT.strip(),
        )

        answer = clean_answer(answer)

        if not answer:
            logger.warning("LLM returned an empty answer")
            return NOT_AVAILABLE

        logger.info("LLM answer generation completed successfully")
        return answer

    except Exception:
        # Keep the traceback in the application log without printing it to stdout.
        logger.exception("LLM answer generation failed")
        return NOT_AVAILABLE

# ============================================================
# SOURCE FORMAT
# ============================================================

def format_sources(
    results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    sources = []

    seen = set()

    for result in results:

        chunk = get_chunk(
            result
        )

        chunk_id = get_chunk_id(
            result
        )

        if (
            chunk_id
            and
            chunk_id in seen
        ):
            continue

        if chunk_id:
            seen.add(
                chunk_id
            )

        sources.append(
            {
                "bid": (
                    result.get(
                        "bid_number"
                    )
                    or
                    chunk.get(
                        "bid_number"
                    )
                ),
                "pages": (
                    f"{chunk.get('page_start')}"
                    "-"
                    f"{chunk.get('page_end')}"
                ),
                "field": get_field(
                    result
                ),
                "value": get_value(
                    result
                ),
                "chunk": chunk_id,
                "section": chunk.get(
                    "section_title"
                ),
                "subsection": chunk.get(
                    "subsection_title"
                ),
                "score": result.get(
                    "score"
                ),
            }
        )

    return sources


# ============================================================
# ANSWER QUESTION
# ============================================================

def is_tender_related_question(question: str) -> bool:
    """Conservatively reject clearly off-topic questions before retrieval."""
    q = normalize(question)
    tender_terms = (
        "tender", "bid", "bidder", "seller", "buyer", "gem/",
        "eligibility", "qualification", "turnover", "experience",
        "emd", "earnest money", "warranty", "delivery", "payment",
        "inspection", "certificate", "certification", "documents required",
        "documents to upload", "purchase preference", "local supplier",
        "reverse auction", "bid opening", "bid end", "closing date",
        "submission deadline", "beneficiary", "product", "item category",
        "department", "ministry", "organisation", "organization", "office",
        "technical clarification", "auto extension", "past experience",
        "contract", "geM", "performance security", "e-pbg", "mse", "startup",
    )
    return any(term in q for term in tender_terms)


def answer_question(
    question: str,
    selected_bid_number: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:

    question = str(question).strip()

    # Avoid logging the full question because it may contain user-provided data.
    logger.info("Processing tender question")

    # Detect the query type before requiring a bid number, so unrelated
    # questions such as weather receive the required NOT_AVAILABLE response.
    question_type = detect_query_type(question)

    if question_type is None and not is_tender_related_question(question):
        logger.info(
            "Question classified as unrelated to tender documents"
        )

        # First try deterministic local recall. This does not require an LLM call.
        local_answer = answer_from_local_memory(
            question,
            conversation_history,
        )

        if local_answer:
            # Preserve deterministic conversation-memory recall. For example,
            # if the user previously said "My name is Shruti", questions like
            # "What is my name?" can still be answered from conversation history.
            answer = local_answer
        elif is_plain_statement(question):
            # Preserve memory-buffer behavior: acknowledge personal facts or
            # statements so they can be recalled later from conversation history.
            answer = (
                "Got it! I'll use that information as context "
                "during this conversation."
            )
        else:
            # Do not use the general-purpose LLM to answer arbitrary knowledge
            # questions (e.g. "What is HTTP?"). TenderIQ is a tender-document
            # assistant; unrelated questions should be declined, while the two
            # memory paths above remain available.
            answer = (
                "This question is not related to the selected tender. "
                "I can answer questions using the tender documents or recall "
                "information you shared earlier in this conversation."
            )

        logger.info("General question processing completed")

        return {
            "success": bool(answer),
            "requires_bid_number": False,
            "query": question,
            "query_type": "general",
            "bid_number": detect_bid_number(question),
            "answer": answer,
            "results": [],
            "sources": [],
        }

    # Use the bid in the question if present; otherwise use the tender
    # selected in the UI/API request. Do not silently choose among all bids.
    bid_number = detect_bid_number(question)
    if not bid_number and selected_bid_number:
        selected_match = re.search(
            r"\bGEM/\d{4}/B/\d+\b",
            str(selected_bid_number).strip(),
            flags=re.IGNORECASE,
        )
        if selected_match:
            bid_number = selected_match.group(0).upper()

    if not bid_number:
        logger.warning(
            "Question cannot be processed because no tender/bid number was provided"
        )
        return {
            "success": False,
            "requires_bid_number": True,
            "query": question,
            "query_type": question_type or "missing_bid_number",
            "bid_number": None,
            "answer": (
                "Please select a tender or provide its bid number "
                "(for example, GEM/2026/B/8065620)."
            ),
            "results": [],
            "sources": [],
        }

    # ========================================================
    # RETRIEVE
    # ========================================================

    try:

        logger.info(
            "Starting retrieval | query_type=%s | bid_number=%s",
            question_type,
            bid_number,
        )
        results = retrieve(
            question,
            selected_bid_number=bid_number,
        )
        logger.info(
            "Retrieval completed | initial_result_count=%s",
            len(results) if isinstance(results, list) else "invalid_result_type",
        )

    except Exception:
        logger.exception(
            "Retrieval failed | query_type=%s | bid_number=%s",
            question_type,
            bid_number,
        )

        return {
            "success": False,
            "requires_bid_number": False,
            "query": question,
            "query_type": question_type,
            "bid_number": bid_number,
            "answer": NOT_AVAILABLE,
            "results": [],
            "sources": [],
        }

    if not isinstance(
        results,
        list,
    ):
        results = []

    # ========================================================
    # BID ISOLATION
    # ========================================================

    results = filter_results_by_bid(
        results,
        bid_number,
    )

    # ========================================================
    # IMPORTANT:
    # ALWAYS INCLUDE CHUNK 00000 FOR ELIGIBILITY
    # ========================================================

    if question_type == "eligibility":

        results = ensure_first_page_for_eligibility(
            results,
            bid_number,
        )
        results = ensure_eligibility_evidence(
            results,
            bid_number,
        )

    # ========================================================
    # NO RESULTS
    # ========================================================

    if not results:
        logger.warning(
            "No matching tender chunks found | query_type=%s | bid_number=%s",
            question_type,
            bid_number,
        )

        return {
            "success": False,
            "requires_bid_number": False,
            "query": question,
            "query_type": question_type,
            "bid_number": bid_number,
            "answer": NOT_AVAILABLE,
            "results": [],
            "sources": [],
        }

    # ========================================================
    # EXACT STRUCTURED ANSWERS
    # ========================================================

    exact_types = {
        "emd",
        "start_date",
        "bid_to_ra",
        "grievance_contact",
        "bid_opening",
        "bid_end",
        "bid_validity",
        "total_quantity",
        "bid_type",
        "ministry",
        "department",
        "organisation",
        "office",
        "item_category",
        "product",
        "auto_extension_count",
        "auto_extension_days",
        "technical_clarification",
    }

    if question_type in exact_types:

        answer = answer_exact(
            results,
            question_type,
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # BENEFICIARY
    # ========================================================

    if question_type == "beneficiary":

        answer = extract_beneficiary(
            results
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": (
                    f"The beneficiary is {answer}."
                ),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # ELIGIBILITY
    # ========================================================

    if question_type == "eligibility":

        try:
            answer = answer_eligibility(results)
        except Exception as exc:
            print(f"Eligibility answer extraction failed: {exc}")
            answer = None

        if answer:
            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(results),
            }

        return {
            "success": False,
            "requires_bid_number": False,
            "query": question,
            "query_type": question_type,
            "bid_number": bid_number,
            "answer": NOT_AVAILABLE,
            "results": results,
            "sources": format_sources(results),
        }

    # ========================================================
    # DOCUMENTS
    # ========================================================

    if question_type == "documents_required":

        answer = answer_documents(
            results
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # EXPERIENCE
    # ========================================================

    if question_type == "past_experience":

        answer = answer_experience(
            results
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # TURNOVER
    # ========================================================

    if question_type == "turnover":

        answer = answer_turnover(
            results
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # WARRANTY
    # ========================================================

    if question_type == "warranty":

        answer = answer_warranty(
            results
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # CERTIFICATES
    # ========================================================

    if question_type == "certificates":

        answer = answer_certificates(
            results
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # EMD EXEMPTION
    # ========================================================

    if question_type == "emd_exemption":

        answer = answer_emd_exemption(
            results
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # PURCHASE PREFERENCE
    # ========================================================

    if question_type == "purchase_preference":

        answer = answer_purchase_preference(
            results
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # ALLOWED SUPPLIERS
    # ========================================================

    if question_type == "allowed_suppliers":

        answer = answer_allowed_suppliers(
            results
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # AUTO EXTENSION
    # ========================================================

    if question_type in {
        "auto_extension_count",
        "auto_extension_days",
    }:

        answer = answer_auto_extension(
            results,
            question_type,
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # TECHNICAL CLARIFICATION
    # ========================================================

    if question_type == "technical_clarification":

        answer = answer_technical_clarification(
            results
        )

        if answer:

            return {
                "success": True,
                "requires_bid_number": False,
                "query": question,
                "query_type": question_type,
                "bid_number": bid_number,
                "answer": clean_answer(answer),
                "results": results,
                "sources": format_sources(
                    results
                ),
            }

    # ========================================================
    # GENERIC RAG
    # ========================================================

    context = build_context(
        results
    )

    answer = generate_answer(
        question,
        context,
    )

    if not answer or normalize(answer) in {
        "sorry, i couldn't process your question right now. please try again.",
        "i don't know",
        "i do not know",
        "not found",
    }:
        logger.warning(
            "LLM answer unavailable; returning standard tender-document fallback"
        )
        answer = NOT_AVAILABLE

    logger.info(
        "Question processing completed | query_type=%s | result_count=%s",
        question_type,
        len(results),
    )

    return {
        "success": True,
        "requires_bid_number": False,
        "query": question,
        "query_type": question_type,
        "bid_number": bid_number,
        "answer": clean_answer(answer),
        "results": results,
        "sources": format_sources(
            results
        ),
    }


# ============================================================
# DISPLAY
# ============================================================

def print_answer(
    result: Dict[str, Any],
) -> None:

    print()
    print("=" * 80)
    print("FINAL ANSWER")
    print("=" * 80)

    print(
        result.get(
            "answer",
            NOT_AVAILABLE,
        )
    )

    sources = result.get(
        "sources",
        [],
    )

    if not sources:
        return

    print()
    print("=" * 80)
    print("SOURCES")
    print("=" * 80)

    for index, source in enumerate(
        sources,
        1,
    ):

        print()
        print(
            f"[{index}]"
        )

        print(
            "Bid:",
            source.get(
                "bid"
            ),
        )

        print(
            "Pages:",
            source.get(
                "pages"
            ),
        )

        if source.get(
            "field"
        ):

            print(
                "Field:",
                source.get(
                    "field"
                ),
            )

        if source.get(
            "value"
        ):

            print(
                "Value:",
                source.get(
                    "value"
                ),
            )

        print(
            "Chunk:",
            source.get(
                "chunk"
            ),
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    #print("TENDER RAG - QWEN3-4B")
    print("TENDER RAG - GEMINI")
    print("=" * 80)

    while True:

        try:

            question = input(
                "\nQuestion: "
            ).strip()

        except (
            EOFError,
            KeyboardInterrupt,
        ):

            print(
                "\nExiting..."
            )

            break

        if not question:
            break

        result = answer_question(
            question
        )

        if result.get(
            "requires_bid_number",
            False,
        ):

            print()
            print(
                "CLARIFICATION REQUIRED"
            )

            print(
                result.get(
                    "answer"
                )
            )

            continue

        print_answer(
            result
        )


if __name__ == "__main__":
    main()