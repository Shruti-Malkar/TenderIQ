import sys
from pathlib import Path

import streamlit as st


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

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
# HELPER FUNCTIONS
# ============================================================

def tender_display(tender_id):
    """
    Returns the complete tender display text.
    """
    return f"{tender_id} — {TENDERS[tender_id]['name']}"


def change_tender(tender_id):
    """
    Changes the selected tender and clears the previous chat.
    """
    if tender_id != st.session_state.selected_tender:

        st.session_state.messages = []

        st.session_state.selected_tender = tender_id


def ask_tender_question(question, spinner_text="Analyzing tender document..."):
    """
    Sends the question to the RAG backend.
    """

    selected_tender = st.session_state.selected_tender

    full_question = f"{question} for {selected_tender}"

    with st.spinner(spinner_text):

        try:

            result = answer_question(full_question)

            answer = result.get(
                "answer",
                "I couldn't find an answer in the tender document.",
            )

            if not answer:
                answer = (
                    "I couldn't find an answer in the "
                    "selected tender document."
                )

        except Exception as e:

            answer = (
                "Sorry, I couldn't process your question "
                "right now. Please try again."
            )

    return answer


# ============================================================
# GLOBAL CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ========================================================
       GLOBAL
    ======================================================== */

    .stApp {
        background: #f6f8fc;
    }

    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 7rem;
        max-width: 1400px;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }


    /* ========================================================
       SIDEBAR
    ======================================================== */

    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e5e7eb;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
    }


    /* ========================================================
       BRAND
    ======================================================== */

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
        flex-shrink: 0;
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


    /* ========================================================
       SIDEBAR SECTION TITLE
    ======================================================== */

    .sidebar-section-title {
        font-size: 15px;
        font-weight: 650;
        color: #17233c;
        margin: 18px 0 12px 0;
    }


    /* ========================================================
       SIDEBAR BUTTONS
    ======================================================== */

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


    /* ========================================================
       CUSTOM TENDER SELECTOR
    ======================================================== */

    div[data-testid="stPopover"] {
        width: 100% !important;
    }

    div[data-testid="stPopover"] > button {
        width: 100% !important;
        min-height: 44px !important;

        border-radius: 9px !important;
        border: 1px solid #d8dce4 !important;

        background: #ffffff !important;
        color: #24314b !important;

        text-align: left !important;

        padding: 8px 12px !important;

        box-shadow: none !important;
    }

    div[data-testid="stPopover"] > button:hover {
        border-color: #9ca7bb !important;
        background: #f8f9fc !important;
    }

    div[data-testid="stPopover"] > button p {
        font-size: 12px !important;
        font-weight: 500 !important;

        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;

        margin: 0 !important;
    }


    /* ========================================================
       OPENED TENDER POPUP
    ======================================================== */

    div[data-testid="stPopoverBody"] {
        width: 760px !important;
        min-width: 760px !important;
        max-width: 760px !important;

        padding: 14px !important;
    }

    .stPopoverBody {
        width: 760px !important;
        min-width: 760px !important;
        max-width: 760px !important;

        padding: 14px !important;
    }


    /* ========================================================
       POPUP HEADER
    ======================================================== */

    .tender-popup-title {
        font-size: 12px;
        font-weight: 750;
        color: #65728a;
        letter-spacing: 0.3px;

        margin-bottom: 10px;
    }


    /* ========================================================
       TENDER OPTION BUTTONS
    ======================================================== */

    div[data-testid="stPopoverBody"] button {
        width: 100% !important;

        min-height: 46px !important;

        margin: 5px 0 !important;

        padding: 9px 13px !important;

        border-radius: 8px !important;

        border: 1px solid #e1e5ec !important;

        background: #ffffff !important;

        color: #24314b !important;

        text-align: left !important;

        box-shadow: none !important;
    }

    .stPopoverBody button {
        width: 100% !important;

        min-height: 46px !important;

        margin: 5px 0 !important;

        padding: 9px 13px !important;

        border-radius: 8px !important;

        border: 1px solid #e1e5ec !important;

        background: #ffffff !important;

        color: #24314b !important;

        text-align: left !important;

        box-shadow: none !important;
    }

    div[data-testid="stPopoverBody"] button:hover,
    .stPopoverBody button:hover {
        border-color: #aab3c2 !important;
        background: #f6f8fc !important;
    }

    div[data-testid="stPopoverBody"] button p,
    .stPopoverBody button p {
        margin: 0 !important;

        font-size: 13px !important;
        line-height: 1.35 !important;

        white-space: nowrap !important;
    }


    /* ========================================================
       LONG TENDER TEXT
    ======================================================== */

    div[data-testid="stPopoverBody"] button > div,
    .stPopoverBody button > div {
        overflow-x: auto !important;
        overflow-y: hidden !important;

        white-space: nowrap !important;

        scrollbar-width: thin;
    }

    div[data-testid="stPopoverBody"] button > div::-webkit-scrollbar,
    .stPopoverBody button > div::-webkit-scrollbar {
        height: 6px;
    }

    div[data-testid="stPopoverBody"] button > div::-webkit-scrollbar-track,
    .stPopoverBody button > div::-webkit-scrollbar-track {
        background: #f1f3f7;
    }

    div[data-testid="stPopoverBody"] button > div::-webkit-scrollbar-thumb,
    .stPopoverBody button > div::-webkit-scrollbar-thumb {
        background: #b4bac5;
        border-radius: 10px;
    }



    /* ========================================================
       QUICK QUESTIONS
    ======================================================== */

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


    /* ========================================================
       SIDEBAR FOOTER
    ======================================================== */

    .sidebar-footer {
        text-align: center;

        color: #a0a8b7;

        font-size: 10px;

        padding: 22px 0 8px 0;
    }


    /* ========================================================
       TOP BAR
    ======================================================== */

    .top-bar {
        width: 100%;

        display: flex;

        justify-content: flex-end;

        align-items: flex-start;

        padding: 4px 4px 0 4px;

        margin-bottom: 10px;
    }

    .app-heading {
        text-align: right;
    }

    .app-heading-title {
        font-size: 18px;

        font-weight: 750;

        color: #17233c;

        line-height: 1.2;
    }

    .app-heading-subtitle {
        font-size: 11px;

        color: #7c879b;

        margin-top: 5px;
    }


    /* ========================================================
       SELECTED TENDER MAIN HEADER
    ======================================================== */

    .selected-tender-header {
        text-align: center;

        padding: 42px 60px 28px 60px;
    }

    .selected-tender-icon {
        width: 44px;
        height: 44px;

        margin: 0 auto 13px auto;

        border-radius: 12px;

        background: #f0eafa;

        display: flex;

        align-items: center;

        justify-content: center;

        font-size: 23px;
    }

    .selected-tender-bid {
        font-size: 14px;

        font-weight: 750;

        color: #65728a;

        margin-bottom: 8px;

        letter-spacing: 0.2px;
    }

    .selected-tender-name {
        font-size: 25px;

        font-weight: 760;

        color: #101b32;

        line-height: 1.3;

        max-width: 850px;

        margin: 0 auto;
    }

    .selected-tender-ministry {
        font-size: 11px;

        color: #8490a6;

        margin-top: 10px;
    }


    /* ========================================================
       ONLINE PILL
    ======================================================== */

    .online-pill-container {
        text-align: center;

        margin-top: 14px;

        margin-bottom: 30px;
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


    /* ========================================================
       CHAT AREA
    ======================================================== */

    div[data-testid="stChatMessage"] {
        padding-top: 4px;

        padding-bottom: 4px;
    }

    div[data-testid="stChatMessageContent"] {
        font-size: 14px;

        color: #26334c;
    }


    /* ========================================================
       USER MESSAGE
    ======================================================== */

    div[data-testid="stChatMessage"]:has(
        div[data-testid="chatAvatarIcon-user"]
    ) {
        background: #f8f9fc;

        border-radius: 14px;

        padding: 14px 16px;

        margin: 7px 0;
    }


    /* ========================================================
       ASSISTANT MESSAGE
    ======================================================== */

    div[data-testid="stChatMessage"]:has(
        div[data-testid="chatAvatarIcon-assistant"]
    ) {
        padding: 8px 16px;

        margin: 4px 0 12px 0;
    }


    /* ========================================================
       CHAT INPUT
    ======================================================== */

    div[data-testid="stChatInput"] {
        border-radius: 12px;
    }

    div[data-testid="stChatInput"] textarea {
        font-size: 13px !important;
    }


    /* ========================================================
       GENERAL SCROLLBAR
    ======================================================== */

    ::-webkit-scrollbar {
        width: 7px;

        height: 7px;
    }

    ::-webkit-scrollbar-track {
        background: transparent;
    }

    ::-webkit-scrollbar-thumb {
        background: #d5d9e2;

        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:


    # ========================================================
    # BRAND
    # ========================================================

    st.html(
        """
        <div class="brand-container">

            <div class="brand-icon">
                📄
            </div>

            <div>

                <div class="brand-title">
                    TenderIQ
                </div>

                <div class="brand-subtitle">
                    Tender Intelligence Assistant
                </div>

            </div>

        </div>
        """
    )


    st.html(
        '<div class="sidebar-divider"></div>'
    )


    # ========================================================
    # NEW CHAT
    # ========================================================

    if st.button(
        "＋ New Chat",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()


    st.html(
        '<div class="sidebar-divider" style="margin-top:24px;"></div>'
    )


    # ========================================================
    # SELECT TENDER TITLE
    # ========================================================

    st.html(
        """
        <div class="sidebar-section-title">
            🎯 Select Tender
        </div>
        """
    )


    # ========================================================
    # TENDER SELECTOR
    # ========================================================

    tender_options = list(TENDERS.keys())

    selected = st.session_state.selected_tender


    # --------------------------------------------------------
    # CUSTOM POPOVER
    # --------------------------------------------------------

    with st.popover(
        tender_display(selected),
        width="stretch",
    ):

        st.markdown(
            """
            <div class="tender-popup-title">
                SELECT A TENDER
            </div>
            """,
            unsafe_allow_html=True,
        )


        for tender_id in tender_options:

            button_label = tender_display(tender_id)

            if st.button(
                button_label,
                key=f"tender_option_{tender_id}",
                use_container_width=True,
            ):

                change_tender(tender_id)

                st.rerun()


    # ========================================================
    # CURRENT TENDER
    # ========================================================

    selected = st.session_state.selected_tender

    tender = TENDERS[selected]


    st.html(
        '<div class="sidebar-divider" style="margin-top:56px;"></div>'
    )


    # ========================================================
    # QUICK QUESTIONS
    # ========================================================

    st.html(
        """
        <div class="quick-title">
            ⚡ Quick Questions
        </div>
        """
    )


    quick_questions = [

        (
            "💰 EMD Amount",
            "What is the EMD amount?"
        ),

        (
            "🗓 Bid Closing Date",
            "What is the bid closing date?"
        ),

        (
            "📊 Minimum Turnover",
            "What is the minimum turnover?"
        ),

        (
            "📋 Documents Required",
            "What documents are required?"
        ),

        (
            "🎯 Eligibility",
            "What are the eligibility requirements?"
        ),

        (
            "🧾 Past Experience",
            "What is the past experience requirement?"
        ),

    ]


    # ========================================================
    # QUICK QUESTION BUTTONS
    # ========================================================

    for label, question in quick_questions:

        if st.button(
            label,
            key=f"quick_{label}",
            use_container_width=True,
        ):

            # Save user question
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": question,
                }
            )


            # Generate answer
            answer = ask_tender_question(
                question,
                "Searching tender..."
            )


            # Save assistant response
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )


            st.rerun()


    st.html(
        '<div class="sidebar-divider" style="margin-top:24px;"></div>'
    )


    # ========================================================
    # CLEAR CONVERSATION
    # ========================================================

    if st.button(
        "🗑 Clear Conversation",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()


    # ========================================================
    # FOOTER
    # ========================================================

    st.html(
        """
        <div class="sidebar-footer">
            TenderIQ • AI-powered tender analysis
        </div>
        """
    )


# ============================================================
# MAIN TOP BAR
# ============================================================

st.html(
    """
    <div class="top-bar">

        <div class="app-heading">

            <div class="app-heading-title">
                Tender Intelligence Assistant
            </div>

            <div class="app-heading-subtitle">
                Ask questions and get answers directly from your
                tender documents
            </div>

        </div>

    </div>
    """
)


# ============================================================
# MAIN SELECTED TENDER HEADER
# ============================================================

selected_tender = st.session_state.selected_tender

selected_tender_data = TENDERS[selected_tender]


st.html(
    f"""
    <div class="selected-tender-header">

        <div class="selected-tender-icon">
            📄
        </div>

        <div class="selected-tender-bid">
            {selected_tender}
        </div>

        <div class="selected-tender-name">
            {selected_tender_data["name"]}
        </div>

        <div class="selected-tender-ministry">
            🏛 {selected_tender_data["ministry"]}
        </div>

    </div>


    <div class="online-pill-container">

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


        # ====================================================
        # SAVE USER QUESTION
        # ====================================================

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )


        # ====================================================
        # ATTACH SELECTED TENDER
        # ====================================================

        full_question = (
            f"{question} for {selected_tender}"
        )


        # ====================================================
        # GENERATE ANSWER
        # ====================================================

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


            except Exception as e:

                answer = (
                    "Sorry, I couldn't process your question "
                    "right now. Please try again."
                )


        # ====================================================
        # SAVE ASSISTANT RESPONSE
        # ====================================================

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )


        # ====================================================
        # REFRESH UI
        # ====================================================

        st.rerun()