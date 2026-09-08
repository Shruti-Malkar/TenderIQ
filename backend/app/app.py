import sys
from pathlib import Path

import streamlit as st


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# BACKEND
# ============================================================

from src.generation.rag import answer_question


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="TenderIQ",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# TENDER DATA
# ============================================================

TENDERS = {
    "GEM/2026/B/7442665": {
        "name": "Development Of Laser Proximity Fuze (LPF) for Underwater Application",
        "ministry": "Ministry of Defence",
    },

    "GEM/2026/B/7473513": {
        "name": "DRONE BASED DUAL CHANNEL TELEMETRY SYSTEM",
        "ministry": "Ministry of Defence",
    },

    "GEM/2026/B/7525405": {
        "name": "Custom Bid for Services - Supply, Installation and commissioning of Machine Condition Monitoring System (MCMS)",
        "ministry": "Ministry of Petroleum and Natural Gas",
    },

    "GEM/2026/B/7611355": {
        "name": "Centralized Information Retention Retrieval and Control Unit System (CIRRCUS)",
        "ministry": "Ministry of Defence",
    },
}


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_tender" not in st.session_state:
    st.session_state.selected_tender = list(TENDERS.keys())[0]


# ============================================================
# CUSTOM CSS
# ============================================================

st.html(
    """
    <style>

    /* --------------------------------------------------------
       GLOBAL
    -------------------------------------------------------- */

    .stApp {
        background: #f6f8fc;
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 7rem;
        max-width: 1400px;
    }

    /* Remove unnecessary top spacing */
    header[data-testid="stHeader"] {
        background: transparent;
    }


    /* --------------------------------------------------------
       SIDEBAR
    -------------------------------------------------------- */

    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e5e7eb;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
    }

    .brand-container {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 4px 2px 22px 2px;
    }

    .brand-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: #f0eafa;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
    }

    .brand-title {
        font-size: 19px;
        font-weight: 750;
        color: #17233c;
        line-height: 1.1;
    }

    .brand-subtitle {
        font-size: 11px;
        color: #8490a6;
        margin-top: 5px;
    }

    .sidebar-divider {
        height: 1px;
        background: #e1e4e9;
        margin: 0 0 24px 0;
    }

    .sidebar-section-title {
        font-size: 15px;
        font-weight: 650;
        color: #17233c;
        margin: 18px 0 12px 0;
    }


    /* --------------------------------------------------------
       NEW CHAT BUTTON
    -------------------------------------------------------- */

    section[data-testid="stSidebar"] button {
        border-radius: 8px !important;
        border: 1px solid #d8dce4 !important;
        background: #ffffff !important;
        color: #24314b !important;
        font-size: 13px !important;
        min-height: 36px !important;
    }

    section[data-testid="stSidebar"] button:hover {
        border-color: #9ca7bb !important;
        background: #f8f9fc !important;
    }


    /* --------------------------------------------------------
       SELECT BOX
    -------------------------------------------------------- */

    div[data-testid="stSelectbox"] label {
        display: none;
    }

    div[data-testid="stSelectbox"] > div {
        border-radius: 8px;
    }


    /* --------------------------------------------------------
       SELECTED TENDER CARD
    -------------------------------------------------------- */

    .tender-card {
        border: 1px solid #e0e5ed;
        border-radius: 14px;
        background: #ffffff;
        padding: 16px 15px;
        margin-top: 16px;
        box-shadow: 0 1px 2px rgba(20, 30, 50, 0.02);
    }

    .tender-card-label {
        font-size: 9px;
        font-weight: 750;
        color: #7f8ca3;
        letter-spacing: 1px;
        margin-bottom: 8px;
    }

    .tender-card-bid {
        font-size: 13px;
        font-weight: 750;
        color: #14203a;
        margin-bottom: 8px;
    }

    .tender-card-name {
        font-size: 11px;
        line-height: 1.55;
        color: #65728a;
        margin-bottom: 9px;
    }

    .tender-card-ministry {
        font-size: 10px;
        color: #65728a;
    }


    /* --------------------------------------------------------
       QUICK QUESTIONS
    -------------------------------------------------------- */

    .quick-title {
        font-size: 15px;
        font-weight: 650;
        color: #17233c;
        margin: 10px 0 10px 0;
    }

    section[data-testid="stSidebar"] .quick-button button {
        font-size: 12px !important;
        min-height: 35px !important;
    }


    /* --------------------------------------------------------
       SIDEBAR FOOTER
    -------------------------------------------------------- */

    .sidebar-footer {
        text-align: center;
        color: #a0a8b7;
        font-size: 10px;
        padding: 22px 0 8px 0;
    }


    /* --------------------------------------------------------
       MAIN HEADER
    -------------------------------------------------------- */

    .hero {
        text-align: center;
        padding-top: 32px;
        padding-bottom: 34px;
    }

    .hero-icon {
        width: 42px;
        height: 42px;
        margin: 0 auto 16px auto;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 28px;
    }

    .hero-title {
        font-size: 29px;
        font-weight: 760;
        color: #101b32;
        margin-bottom: 8px;
    }

    .hero-subtitle {
        font-size: 13px;
        color: #66738b;
        margin-bottom: 14px;
    }

    .online-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: #e9fbf3;
        color: #079b67;
        border-radius: 18px;
        padding: 7px 14px;
        font-size: 10px;
        font-weight: 650;
    }

    .online-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #16c784;
    }


    /* --------------------------------------------------------
       CHAT AREA
    -------------------------------------------------------- */

    div[data-testid="stChatMessage"] {
        padding-top: 4px;
        padding-bottom: 4px;
    }

    div[data-testid="stChatMessageContent"] {
        font-size: 14px;
        color: #26334c;
    }

    /* User message */
    div[data-testid="stChatMessage"]:has(
        div[data-testid="chatAvatarIcon-user"]
    ) {
        background: #f8f9fc;
        border-radius: 14px;
        padding: 14px 16px;
        margin: 7px 0;
    }

    /* Assistant message */
    div[data-testid="stChatMessage"]:has(
        div[data-testid="chatAvatarIcon-assistant"]
    ) {
        padding: 8px 16px;
        margin: 4px 0 12px 0;
    }


    /* --------------------------------------------------------
       CHAT INPUT
    -------------------------------------------------------- */

    div[data-testid="stChatInput"] {
        border-radius: 12px;
    }

    div[data-testid="stChatInput"] textarea {
        font-size: 13px !important;
    }


    /* --------------------------------------------------------
       SCROLLBAR
    -------------------------------------------------------- */

    ::-webkit-scrollbar {
        width: 7px;
    }

    ::-webkit-scrollbar-track {
        background: transparent;
    }

    ::-webkit-scrollbar-thumb {
        background: #d5d9e2;
        border-radius: 10px;
    }

    </style>
    """
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    # Brand
    st.html(
        """
        <div class="brand-container">
            <div class="brand-icon">📄</div>
            <div>
                <div class="brand-title">TenderIQ</div>
                <div class="brand-subtitle">Tender Intelligence Assistant</div>
            </div>
        </div>
        """
    )

    st.html('<div class="sidebar-divider"></div>')

    # New chat
    if st.button(
        "＋ New Chat",
        use_container_width=True,
    ):
        st.session_state.messages = []
        st.rerun()

    st.html('<div class="sidebar-divider" style="margin-top:24px;"></div>')

    # Select tender
    st.html(
        """
        <div class="sidebar-section-title">
            🎯 Select Tender
        </div>
        """
    )

    tender_options = list(TENDERS.keys())

    selected = st.selectbox(
        "Tender",
        tender_options,
        index=tender_options.index(
            st.session_state.selected_tender
        ),
        label_visibility="collapsed",
    )

    st.session_state.selected_tender = selected

    tender = TENDERS[selected]

    # Selected tender card
    st.html(
        f"""
        <div class="tender-card">
            <div class="tender-card-label">
                SELECTED TENDER
            </div>

            <div class="tender-card-bid">
                {selected}
            </div>

            <div class="tender-card-name">
                {tender["name"]}
            </div>

            <div class="tender-card-ministry">
                🏛 {tender["ministry"]}
            </div>
        </div>
        """
    )

    st.html('<div class="sidebar-divider" style="margin-top:56px;"></div>')

    # Quick Questions
    st.html(
        """
        <div class="quick-title">
            ⚡ Quick Questions
        </div>
        """
    )

    quick_questions = [
        ("💰 EMD Amount", "What is the EMD amount?"),
        ("🗓 Bid Closing Date", "What is the bid closing date?"),
        ("📊 Minimum Turnover", "What is the minimum turnover?"),
        ("📋 Documents Required", "What documents are required?"),
        ("🎯 Eligibility", "What are the eligibility requirements?"),
        ("🧾 Past Experience", "What is the past experience requirement?"),
    ]

    for label, question in quick_questions:

        if st.button(
            label,
            key=f"quick_{label}",
            use_container_width=True,
        ):
            full_question = (
                f"{question} for {st.session_state.selected_tender}"
            )

            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": question,
                }
            )

            with st.spinner("Searching tender..."):

                try:
                    result = answer_question(
                        full_question
                    )

                    answer = result.get(
                        "answer",
                        "I couldn't find an answer in the tender document.",
                    )

                except Exception as exc:
                    answer = (
                        "Sorry, something went wrong while "
                        "processing your question."
                    )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )

            st.rerun()

    st.html('<div class="sidebar-divider" style="margin-top:24px;"></div>')

    # Clear conversation
    if st.button(
        "🗑 Clear Conversation",
        use_container_width=True,
    ):
        st.session_state.messages = []
        st.rerun()

    # Footer
    st.html(
        """
        <div class="sidebar-footer">
            TenderIQ • AI-powered tender analysis
        </div>
        """
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.html(
    """
    <div class="hero">

        <div class="hero-icon">
            📄
        </div>

        <div class="hero-title">
            Tender Intelligence Assistant
        </div>

        <div class="hero-subtitle">
            Ask questions and get answers directly from your tender documents
        </div>

        <div class="online-pill">
            <span class="online-dot"></span>
            AI Assistant Online
        </div>

    </div>
    """
)


# ============================================================
# CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    if message["role"] == "user":

        with st.chat_message(
            "user",
            avatar="🤖",
        ):
            st.write(
                message["content"]
            )

    else:

        with st.chat_message(
            "assistant",
            avatar="🤖",
        ):
            st.write(
                message["content"]
            )


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask something about the selected tender..."
)


# ============================================================
# PROCESS USER QUESTION
# ============================================================

if question:

    question = question.strip()

    if question:

        selected_tender = (
            st.session_state.selected_tender
        )

        # Show user question without bid number
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        # Automatically attach selected bid
        full_question = (
            f"{question} for {selected_tender}"
        )

        with st.spinner(
            "Analyzing tender document..."
        ):

            try:

                result = answer_question(
                    full_question
                )

                answer = result.get(
                    "answer",
                    "I couldn't find an answer in the tender document.",
                )

                if not answer:
                    answer = (
                        "I couldn't find an answer in the "
                        "selected tender document."
                    )

            except Exception as exc:

                answer = (
                    "Sorry, I couldn't process your question "
                    "right now. Please try again."
                )

        # Save assistant response
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

        st.rerun()