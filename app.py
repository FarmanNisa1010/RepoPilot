"""RepoPilot AI — GitHub Repository Analyst Agent. Run with `streamlit run app.py`."""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

import plotly.express as px
import streamlit as st

from agent import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODEL_FALLBACKS,
    GeminiServiceError,
    ask_repository_analyst,
    validate_gemini_api_key,
)
from github_client import GitHubClient, GitHubAPIError
from memory_store import MongoMemoryError, MongoMemoryStore
from tools import ActivityLog, build_repository_tools, execute_repository_tools


st.set_page_config(
    page_title="RepoPilot AI | GitHub Repository Analyst",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_OPTIONS = [DEFAULT_GEMINI_MODEL, *GEMINI_MODEL_FALLBACKS]

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
      .stApp { background: radial-gradient(ellipse at 20% 0%, rgba(35,134,54,.10), transparent 34%), #0d1117; color: #e6edf3; }
      [data-testid="stSidebar"] { background: #010409; border-right: 1px solid #30363d; }
      [data-testid="stHeader"] { background: rgba(13,17,23,.75); }
      .rp-hero { border: 1px solid #30363d; border-radius: 16px; padding: 24px 26px; margin: 4px 0 22px; background: linear-gradient(135deg, rgba(35,134,54,.15), rgba(22,27,34,.94) 55%); }
      .rp-kicker { color: #3fb950; letter-spacing: .12em; text-transform: uppercase; font-size: 11px; font-weight: 800; }
      .rp-title { font-size: clamp(27px, 4vw, 39px); line-height: 1.15; font-weight: 800; margin: 7px 0 8px; color: #f0f6fc; }
      .rp-subtitle { color: #8b949e; font-size: 14px; max-width: 780px; }
      .rp-pill { display: inline-block; border: 1px solid #30363d; color: #8b949e; background: #161b22; border-radius: 999px; padding: 5px 10px; margin: 12px 6px 0 0; font: 11px 'DM Mono', monospace; }
      .rp-section { color: #f0f6fc; font-size: 18px; font-weight: 700; margin: 10px 0 12px; }
      .rp-muted { color: #8b949e; font-size: 12px; }
      .rp-card { background: #161b22; border: 1px solid #30363d; border-radius: 13px; padding: 14px 16px; min-height: 96px; }
      .rp-card-label { color: #8b949e; font-size: 11px; text-transform: uppercase; letter-spacing: .08em; }
      .rp-card-value { color: #f0f6fc; font-size: 25px; font-weight: 800; margin-top: 8px; }
      .rp-card-note { color: #8b949e; font-size: 11px; margin-top: 1px; }
      .rp-panel { background: #161b22; border: 1px solid #30363d; border-radius: 13px; padding: 16px; }
      .rp-status { color: #3fb950; font: 11px 'DM Mono', monospace; }
      .rp-mono { font-family: 'DM Mono', monospace; }
      div.stButton > button { border-radius: 9px; font-weight: 650; }
      div.stButton > button[kind="primary"] { background: #238636; border: 1px solid #2ea043; }
      div.stTextInput input { background: #0d1117; border-color: #30363d; }
      div[data-testid="stMetric"] { background: #161b22; border: 1px solid #30363d; padding: 13px 15px; border-radius: 12px; }
      div[data-testid="stMetricLabel"] { color: #8b949e; }
      div[data-testid="stMetricValue"] { color: #f0f6fc; }
      .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #30363d; }
      .stTabs [data-baseweb="tab"] { height: 45px; background: transparent; color: #8b949e; }
      .stTabs [aria-selected="true"] { color: #f0f6fc !important; border-bottom-color: #3fb950 !important; }
      a { color: #58a6ff !important; }
      hr { border-color: #30363d; }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    defaults: dict[str, Any] = {
        "repo_input": "",
        "repo_data": None,
        "repo_tools": None,
        "analysis_report": "",
        "analysis_error": "",
        "messages": [],
        "activity_log": ActivityLog(),
        "gemini_key": "",
        "validated_key_hash": "",
        "validated_model": "",
        "mongo_store": None,
        "mongo_profile_id": "",
        "mongo_history": [],
        "mongo_connected": False,
        "mongo_enabled": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def key_fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest() if value else ""


def human_number(value: int) -> str:
    return f"{value:,}"


def reset_chat() -> None:
    st.session_state.messages = []


def clear_analysis() -> None:
    st.session_state.repo_input = ""
    st.session_state.repo_data = None
    st.session_state.repo_tools = None
    st.session_state.analysis_report = ""
    st.session_state.analysis_error = ""
    st.session_state.messages = []
    st.session_state.activity_log.clear()


def get_connected_memory() -> MongoMemoryStore | None:
    if st.session_state.mongo_connected:
        return st.session_state.mongo_store
    return None


init_state()

# ------------------------------- Sidebar ----------------------------------
with st.sidebar:
    st.markdown("## 🤖 RepoPilot AI")
    st.caption("GitHub Repository Analyst Agent")
    st.divider()

    st.markdown("**Gemini configuration**")
    gemini_key = st.text_input(
        "Gemini API key",
        type="password",
        key="gemini_key",
        placeholder="Paste your Google AI Studio key",
        help="Your key is used for this session only and is never written to project files or MongoDB.",
    )
    selected_model = st.selectbox(
        "Default model",
        options=MODEL_OPTIONS,
        index=MODEL_OPTIONS.index(DEFAULT_GEMINI_MODEL),
        format_func=lambda value: value.replace("gemini/", ""),
        help="If a model is busy or unavailable, RepoPilot tries the supported fallback models automatically.",
    )
    if st.button("Validate Gemini key", use_container_width=True):
        if not gemini_key.strip():
            st.session_state.validated_key_hash = ""
            st.session_state.validated_model = ""
            st.error("Enter your Gemini API key first.")
        else:
            with st.spinner("Checking Gemini connection..."):
                valid, message = validate_gemini_api_key(gemini_key, selected_model)
            if valid:
                st.session_state.validated_key_hash = key_fingerprint(gemini_key)
                st.session_state.validated_model = selected_model
                st.success(message)
            else:
                st.session_state.validated_key_hash = ""
                st.session_state.validated_model = ""
                st.error(message)

    api_ready = (
        bool(gemini_key.strip())
        and st.session_state.validated_key_hash == key_fingerprint(gemini_key)
        and st.session_state.validated_model == selected_model
    )
    if api_ready:
        st.markdown('<span class="rp-status">● GEMINI VALIDATED</span>', unsafe_allow_html=True)
    else:
        st.caption("Validate the key for the selected model before running the agent.")

    st.divider()
    st.markdown("**Workspace**")
    workspace_col1, workspace_col2 = st.columns(2)
    with workspace_col1:
        if st.button("＋ New Chat", use_container_width=True):
            reset_chat()
            st.rerun()
    with workspace_col2:
        if st.button("Clear Analysis", use_container_width=True):
            clear_analysis()
            st.rerun()

    st.divider()
    st.markdown("**Optional long-term memory**")
    st.checkbox("Enable MongoDB Atlas", key="mongo_enabled")
    if st.session_state.mongo_enabled:
        mongo_uri = st.text_input(
            "MongoDB Atlas connection URI",
            type="password",
            key="mongo_uri",
            placeholder="mongodb+srv://...",
        )
        if not st.session_state.mongo_profile_id:
            if st.button("Generate private profile ID", use_container_width=True):
                st.session_state.mongo_profile_id = uuid.uuid4().hex + uuid.uuid4().hex[:8]
                st.rerun()
        profile_id = st.text_input(
            "Memory profile ID",
            key="mongo_profile_id",
            placeholder="Generate or paste your private ID",
            help="Keep this random ID private. Use the same ID on future visits to retrieve your saved repository history.",
        )
        if st.button("Connect MongoDB", use_container_width=True):
            try:
                store = MongoMemoryStore(mongo_uri)
                profile = store.load_profile(profile_id)
                st.session_state.mongo_store = store
                st.session_state.mongo_connected = True
                st.session_state.mongo_history = profile.get("repositories", [])
                st.success("MongoDB Atlas connected. Long-term memory is enabled.")
            except MongoMemoryError as exc:
                st.session_state.mongo_connected = False
                st.session_state.mongo_store = None
                st.error(str(exc))
        if st.session_state.mongo_connected:
            st.markdown('<span class="rp-status">● MONGODB CONNECTED</span>', unsafe_allow_html=True)
            st.caption(f"{len(st.session_state.mongo_history)} saved repository record(s)")
            for saved in st.session_state.mongo_history[-5:]:
                saved_url = saved.get("url", "")
                if saved_url:
                    st.markdown(f"- [{saved.get('name') or saved_url}]({saved_url})")
        else:
            st.caption("The app works normally without MongoDB. Only repository URLs and selected preferences are saved.")

    st.divider()
    st.caption("GitHub public API · No GitHub token required")
    st.caption("Unauthenticated GitHub REST requests are rate-limited to 60 per hour per IP.")

# ------------------------------- Main UI ----------------------------------
st.markdown(
    """
    <div class="rp-hero">
      <div class="rp-kicker">Repository intelligence workspace</div>
      <div class="rp-title">Understand any public GitHub repository.</div>
      <div class="rp-subtitle">Analyze project metadata, programming-language usage and README documentation, then ask technical follow-up questions with one CrewAI analyst agent.</div>
      <span class="rp-pill">PYTHON 3.12</span><span class="rp-pill">CREWAI + GEMINI</span><span class="rp-pill">GITHUB REST API</span><span class="rp-pill">OPTIONAL MONGODB</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("repository_form", clear_on_submit=False):
    repo_col, button_col = st.columns([5, 1.4], vertical_alignment="bottom")
    with repo_col:
        st.text_input(
            "GitHub repository URL",
            key="repo_input",
            placeholder="https://github.com/psf/requests",
            help="Use the root URL of a public repository. No GitHub token is required.",
        )
    with button_col:
        analyze_clicked = st.form_submit_button("Analyze Repository", type="primary", use_container_width=True)

if analyze_clicked:
    submitted_url = st.session_state.repo_input.strip()
    if not submitted_url:
        st.error("Enter a public GitHub repository URL.")
    elif not api_ready:
        st.error("Validate your Gemini API key for the selected model in the sidebar first.")
    else:
        st.session_state.activity_log.clear()
        st.session_state.repo_data = None
        st.session_state.repo_tools = None
        st.session_state.analysis_report = ""
        st.session_state.analysis_error = ""
        st.session_state.messages = []
        try:
            client = GitHubClient()
            canonical_url = client.canonical_url(submitted_url)
            repo_tools = build_repository_tools(client, st.session_state.activity_log)
            with st.spinner("Fetching repository metadata, languages and README from GitHub..."):
                repo_bundle = execute_repository_tools(canonical_url, repo_tools)
            st.session_state.repo_data = repo_bundle
            st.session_state.repo_tools = repo_tools
            st.session_state.repo_input = canonical_url
            st.session_state.messages = []
            st.session_state.analysis_report = ""
            st.session_state.analysis_error = ""

            with st.spinner("RepositoryAnalystAgent is preparing the technical analysis..."):
                answer, used_model = ask_repository_analyst(
                    question="Perform a comprehensive technical analysis of this repository and summarize its README.",
                    repository_data=repo_bundle,
                    api_key=gemini_key,
                    tools=repo_tools,
                    primary_model=selected_model,
                )
            st.session_state.analysis_report = answer
            st.session_state.used_model = used_model

            memory_store = get_connected_memory()
            if memory_store:
                try:
                    memory_store.save_repository(st.session_state.mongo_profile_id, repo_bundle.get("repository", {}))
                    memory_store.save_preferences(
                        st.session_state.mongo_profile_id,
                        {"preferred_model": selected_model, "response_style": "clear technical explanations"},
                    )
                    st.session_state.mongo_history = memory_store.load_profile(st.session_state.mongo_profile_id).get("repositories", [])
                except MongoMemoryError as exc:
                    st.warning(f"Analysis completed, but MongoDB memory could not be updated: {exc}")
        except (ValueError, GitHubAPIError, RuntimeError) as exc:
            st.session_state.analysis_error = str(exc)
        except Exception:
            st.session_state.analysis_error = "The analysis could not be completed. Check the GitHub URL, Gemini key and deployment logs."

if st.session_state.analysis_error:
    st.error(st.session_state.analysis_error)

repo_bundle = st.session_state.repo_data
if not repo_bundle:
    st.markdown(
        """
        <div class="rp-panel" style="margin-top:18px; text-align:center; padding:34px 18px;">
          <div style="font-size:34px;">⌘</div>
          <div style="font-size:18px; font-weight:750; color:#f0f6fc; margin:8px 0;">Ready to inspect a repository</div>
          <div class="rp-muted">Paste a public GitHub URL above and select <b>Analyze Repository</b>.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

repository = repo_bundle.get("repository", {})
languages_data = repo_bundle.get("languages", {})
readme_data = repo_bundle.get("readme", {})
language_rows = languages_data.get("languages", []) if isinstance(languages_data, dict) else []

st.markdown("<div class='rp-section'>Repository overview</div>", unsafe_allow_html=True)
st.markdown(
    f"[{repository.get('name', 'GitHub repository')}]({repository.get('url', '#')})  ·  Owner: **{repository.get('owner', 'Unknown')}**  ·  Default branch: `{repository.get('default_branch', 'main')}`",
)
if repository.get("description"):
    st.caption(repository.get("description"))

metric_columns = st.columns(4)
metric_data = [
    ("Stars", human_number(repository.get("stars", 0)), "Repository popularity"),
    ("Forks", human_number(repository.get("forks", 0)), "Community copies"),
    ("Open issues", human_number(repository.get("open_issues", 0)), "Issues + pull requests"),
    ("Languages", human_number(len(language_rows)), "Detected by GitHub"),
]
for column, (label, value, note) in zip(metric_columns, metric_data):
    with column:
        st.markdown(
            f"<div class='rp-card'><div class='rp-card-label'>{label}</div><div class='rp-card-value'>{value}</div><div class='rp-card-note'>{note}</div></div>",
            unsafe_allow_html=True,
        )

st.write("")
tab_overview, tab_analysis, tab_readme, tab_chat, tab_activity = st.tabs(
    ["Overview", "Technical analysis", "README", "Ask the agent", "Agent activity"]
)

with tab_overview:
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown("<div class='rp-section'>Programming languages</div>", unsafe_allow_html=True)
        if language_rows:
            chart_rows = [row for row in language_rows if row.get("bytes", 0) > 0]
            if chart_rows:
                figure = px.pie(
                    chart_rows,
                    values="bytes",
                    names="language",
                    hole=0.55,
                    hover_data={"percentage": ":.2f", "bytes": ":,"},
                )
                figure.update_traces(textposition="inside", textinfo="percent+label")
                figure.update_layout(
                    height=340,
                    margin=dict(l=8, r=8, t=10, b=8),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#c9d1d9",
                    legend=dict(orientation="h", y=-0.12),
                )
                st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})
                st.caption("GitHub reports language byte counts; percentages are based on bytes, not lines of code.")
            else:
                st.info("GitHub did not report language usage for this repository.")
        elif languages_data.get("error"):
            st.warning(languages_data["error"])
        else:
            st.info("No programming languages were reported by GitHub.")

    with right:
        st.markdown("<div class='rp-section'>Repository details</div>", unsafe_allow_html=True)
        st.markdown("<div class='rp-panel'>", unsafe_allow_html=True)
        st.markdown(f"**Owner**  \n[{repository.get('owner', 'Unknown')}]({repository.get('owner_url', '#')})")
        st.markdown(f"**License**  \n{repository.get('license', 'Not specified')}")
        st.markdown(f"**Visibility**  \n{repository.get('visibility', 'public')}")
        st.markdown(f"**Created**  \n{(repository.get('created_at') or 'Unknown')[:10]}")
        st.markdown(f"**Last updated**  \n{(repository.get('updated_at') or 'Unknown')[:10]}")
        st.markdown(f"**Watchers**  \n{human_number(repository.get('watchers', 0))}")
        st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.analysis_error:
        st.warning("GitHub data was fetched, but the AI analysis did not complete. Check the error above and try again.")
    elif st.session_state.analysis_report:
        with st.expander("AI analysis at a glance", expanded=True):
            st.markdown(st.session_state.analysis_report[:1800] + ("…" if len(st.session_state.analysis_report) > 1800 else ""))

with tab_analysis:
    st.markdown("<div class='rp-section'>RepositoryAnalystAgent report</div>", unsafe_allow_html=True)
    if st.session_state.analysis_report:
        st.markdown(st.session_state.analysis_report)
        used_model = st.session_state.get("used_model", selected_model)
        st.caption(f"Generated with {used_model.replace('gemini/', '')} via CrewAI.")
    else:
        st.info("The GitHub data is available. Validate Gemini in the sidebar and run Analyze Repository to generate the technical explanation.")

with tab_readme:
    st.markdown("<div class='rp-section'>Repository documentation</div>", unsafe_allow_html=True)
    if readme_data.get("available"):
        st.caption(f"{readme_data.get('filename', 'README')} · {readme_data.get('original_characters', 0):,} characters")
        with st.expander("View fetched README Markdown", expanded=False):
            st.code(readme_data.get("content", ""), language="markdown")
        st.markdown(readme_data.get("content", ""))
    elif readme_data.get("error"):
        st.warning(readme_data["error"])
    else:
        st.info(readme_data.get("message", "No README was found for this repository."))

with tab_chat:
    st.markdown("<div class='rp-section'>Ask RepositoryAnalystAgent</div>", unsafe_allow_html=True)
    st.caption("Ask about the repository's purpose, README setup steps, language mix or metadata. Source-code files are not downloaded by this version.")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    chat_prompt = st.chat_input("Ask a technical question about this repository...")
    if chat_prompt:
        previous_history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": chat_prompt})
        with st.chat_message("user"):
            st.markdown(chat_prompt)
        with st.chat_message("assistant"):
            if not api_ready:
                assistant_reply = "Please validate your Gemini API key for the selected model in the sidebar, then send your question again."
                st.warning(assistant_reply)
            else:
                with st.spinner("RepositoryAnalystAgent is thinking..."):
                    try:
                        assistant_reply, chat_model = ask_repository_analyst(
                            question=chat_prompt,
                            repository_data=repo_bundle,
                            api_key=gemini_key,
                            tools=st.session_state.repo_tools or [],
                            conversation_history=previous_history,
                            primary_model=selected_model,
                        )
                        st.session_state.used_model = chat_model
                        st.markdown(assistant_reply)
                    except GeminiServiceError as exc:
                        assistant_reply = str(exc)
                        st.error(assistant_reply)
                    except Exception:
                        assistant_reply = "The agent could not complete this response. Please retry in a moment."
                        st.error(assistant_reply)
            st.session_state.messages.append({"role": "assistant", "content": assistant_reply})

with tab_activity:
    st.markdown("<div class='rp-section'>Agent activity</div>", unsafe_allow_html=True)
    st.caption("Each entry below corresponds to an actual execution of a GitHub-backed CrewAI tool.")
    activity_items = st.session_state.activity_log.snapshot()
    if activity_items:
        for item in reversed(activity_items):
            status = "✅ Success" if item["success"] else "⚠️ Error"
            with st.expander(f"{status} · {item['tool']} · {item['timestamp']}", expanded=False):
                st.write(item["detail"])
    else:
        st.info("No tool calls have been recorded yet.")
    st.divider()
    st.markdown("**Available tools**")
    st.write("- Repository Info Tool — live repository metadata")
    st.write("- Language Analyzer Tool — GitHub language byte counts and percentages")
    st.write("- README Reader Tool — fetches and Base64-decodes the repository README")

st.markdown("<hr><div class='rp-muted'>RepoPilot AI · Public repository analysis · Built with Streamlit, CrewAI, Gemini and GitHub REST API</div>", unsafe_allow_html=True)
