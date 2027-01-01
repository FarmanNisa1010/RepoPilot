"""RepoPilot AI â€” GitHub Repository Analyst Agent. Run with `streamlit run app.py`."""

from __future__ import annotations

import hashlib
import logging
import re
import traceback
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
    page_icon="ðŸ¤–",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_OPTIONS = [DEFAULT_GEMINI_MODEL, *GEMINI_MODEL_FALLBACKS]

def get_theme_palette() -> dict[str, str]:
    """Read the active Streamlit theme for components that need explicit colors."""
    theme_base = str(st.get_option("theme.base") or "light").lower()
    dark_mode = theme_base == "dark"
    return {
        "text": st.get_option("theme.textColor") or ("#e6edf3" if dark_mode else "#24292f"),
        "muted": "#9da7b3" if dark_mode else "#656d76",
    }


THEME_PALETTE = get_theme_palette()

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800&display=swap');

      :root {
        --rp-border: rgba(127, 127, 127, .25);
        --rp-accent: var(--primary-color, #238636);
      }

      html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
      .stApp {
        background: radial-gradient(ellipse at 20% 0%, rgba(35, 134, 54, .07), transparent 36%),
                    var(--background-color, #ffffff);
        color: var(--text-color, #24292f);
      }
      [data-testid="stAppViewContainer"] { background: transparent; }
      [data-testid="stSidebar"] {
        background: var(--secondary-background-color, var(--background-color, #ffffff));
        border-right: 1px solid var(--rp-border);
      }
      [data-testid="stHeader"] { background: var(--background-color, #ffffff); }

      .rp-hero {
        border: 1px solid var(--rp-border);
        border-radius: 16px;
        padding: 24px 26px;
        margin: 4px 0 22px;
        background: linear-gradient(135deg, rgba(35, 134, 54, .08),
                    var(--secondary-background-color, var(--background-color, #ffffff)) 58%);
      }
      .rp-kicker {
        color: var(--rp-accent);
        letter-spacing: .12em;
        text-transform: uppercase;
        font-size: 11px;
        font-weight: 800;
      }
      .rp-title {
        font-size: clamp(27px, 4vw, 39px);
        line-height: 1.15;
        font-weight: 800;
        margin: 7px 0 8px;
        color: var(--text-color, #24292f);
      }
      .rp-subtitle, .rp-muted {
        color: var(--text-color, #24292f);
        opacity: .72;
      }
      .rp-subtitle { font-size: 14px; max-width: 780px; }
      .rp-muted { font-size: 12px; }
      .rp-pill {
        display: inline-block;
        border: 1px solid var(--rp-border);
        color: var(--text-color, #24292f);
        opacity: .82;
        background: var(--secondary-background-color, #f6f8fa);
        border-radius: 999px;
        padding: 5px 10px;
        margin: 12px 6px 0 0;
        font: 11px 'DM Mono', monospace;
      }
      .rp-section {
        color: var(--text-color, #24292f);
        font-size: 18px;
        font-weight: 700;
        margin: 10px 0 12px;
      }
      .rp-card, .rp-panel {
        background: var(--secondary-background-color, #f6f8fa);
        color: var(--text-color, #24292f);
        border: 1px solid var(--rp-border);
        border-radius: 13px;
      }
      .rp-card { padding: 14px 16px; min-height: 96px; }
      .rp-card-label, .rp-card-note {
        color: var(--text-color, #24292f);
        opacity: .7;
      }
      .rp-card-label { font-size: 11px; text-transform: uppercase; letter-spacing: .08em; }
      .rp-card-value {
        color: var(--text-color, #24292f);
        font-size: 25px;
        font-weight: 800;
        margin-top: 8px;
      }
      .rp-card-note { font-size: 11px; margin-top: 1px; }
      .rp-panel { padding: 16px; }
      .rp-status { color: var(--rp-accent); font: 11px 'DM Mono', monospace; }
      .rp-mono { font-family: 'DM Mono', monospace; }

      div.stButton > button { border-radius: 9px; font-weight: 650; }
      div.stTextInput input, div[data-baseweb="select"] > div {
        border-color: var(--rp-border);
      }
      div[data-testid="stMetric"] {
        background: var(--secondary-background-color, #f6f8fa);
        border: 1px solid var(--rp-border);
        padding: 13px 15px;
        border-radius: 12px;
      }
      div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"] {
        color: var(--text-color, #24292f);
      }
      .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid var(--rp-border);
      }
      .stTabs [data-baseweb="tab"] {
        height: 45px;
        background: transparent;
        color: var(--text-color, #24292f);
        opacity: .75;
      }
      .stTabs [aria-selected="true"] {
        color: var(--text-color, #24292f) !important;
        opacity: 1;
        border-bottom-color: var(--rp-accent) !important;
      }
      [data-testid="stChatMessage"] {
        background: var(--secondary-background-color, #f6f8fa);
        border: 1px solid var(--rp-border);
        border-radius: 12px;
      }
      a { color: var(--primary-color, #0969da) !important; }
      hr { border-color: var(--rp-border); }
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
        "analysis_debug": "",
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


def redact_diagnostic(value: str) -> str:
    """Keep useful deployment diagnostics while removing secrets."""
    message = str(value or "")
    secrets = (
        st.session_state.get("gemini_key", ""),
        st.session_state.get("github_token", ""),
        st.session_state.get("mongo_uri", ""),
    )
    for secret in secrets:
        if secret:
            message = message.replace(secret, "[REDACTED]")
    message = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED_GEMINI_KEY]", message)
    message = re.sub(r"(?i)(Bearer\s+)[^\s,;]+", r"\1[REDACTED]", message)
    return message[-6000:]


def reset_chat() -> None:
    st.session_state.messages = []


def clear_analysis() -> None:
    st.session_state.repo_input = ""
    st.session_state.repo_data = None
    st.session_state.repo_tools = None
    st.session_state.analysis_report = ""
    st.session_state.analysis_error = ""
    st.session_state.analysis_debug = ""
    st.session_state.messages = []
    st.session_state.activity_log.clear()


def get_connected_memory() -> MongoMemoryStore | None:
    if st.session_state.mongo_connected:
        return st.session_state.mongo_store
    return None


init_state()

# ------------------------------- Sidebar ----------------------------------
with st.sidebar:
    st.markdown("## ðŸ¤– RepoPilot AI")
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
        st.markdown('<span class="rp-status">â— GEMINI VALIDATED</span>', unsafe_allow_html=True)
    else:
        st.caption("Validate the key for the selected model before running the agent.")

    st.divider()
    st.markdown("**GitHub API configuration**")
    github_token = st.text_input(
        "Optional GitHub personal access token",
        type="password",
        key="github_token",
        placeholder="Leave blank for public anonymous access",
        help=(
            "Optional. Anonymous public API access is limited to 60 requests/hour per IP. "
            "An authenticated token generally raises this to 5,000 requests/hour. "
            "The token is used only for this session and is not saved to project files."
        ),
    )
    if github_token.strip():
        st.caption("GitHub authentication enabled for this session.")
    else:
        st.caption("No token required for public repositories; requests are cached for 15 minutes.")

    st.divider()
    st.markdown("**Workspace**")
    workspace_col1, workspace_col2 = st.columns(2)
    with workspace_col1:
        if st.button("ï¼‹ New Chat", use_container_width=True):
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
            st.markdown('<span class="rp-status">â— MONGODB CONNECTED</span>', unsafe_allow_html=True)
            st.caption(f"{len(st.session_state.mongo_history)} saved repository record(s)")
            for saved in st.session_state.mongo_history[-5:]:
                saved_url = saved.get("url", "")
                if saved_url:
                    st.markdown(f"- [{saved.get('name') or saved_url}]({saved_url})")
        else:
            st.caption("The app works normally without MongoDB. Only repository URLs and selected preferences are saved.")

    st.divider()
    st.caption("GitHub public API Â· Token optional")
    st.caption("Anonymous limit: 60 requests/hour/IP. Authenticated limit: generally 5,000/hour.")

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
            help="Use the root URL of a public repository. A GitHub token is optional; caching reduces repeat API calls.",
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
        st.session_state.analysis_debug = ""
        st.session_state.messages = []
        try:
            client = GitHubClient(token=github_token.strip() or None)
            canonical_url = client.canonical_url(submitted_url)
            repo_tools = build_repository_tools(client, st.session_state.activity_log)
            with st.spinner("Fetching repository metadata, languages and README from GitHub..."):
                repo_bundle = execute_repository_tools(canonical_url, repo_tools)
            st.session_state.repo_data = repo_bundle
            st.session_state.repo_tools = repo_tools
            # Do not assign to the repo_input widget state after its widget exists.
            # Keep the normalized URL separately for display/history if needed.
            st.session_state.last_canonical_url = canonical_url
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
            st.session_state.analysis_debug = f"{type(exc).__name__}: {redact_diagnostic(str(exc))}"
        except Exception as exc:
            safe_message = redact_diagnostic(str(exc)) or "No exception message was provided."
            safe_traceback = redact_diagnostic(traceback.format_exc())
            st.session_state.analysis_error = f"Unexpected {type(exc).__name__}: {safe_message}"
            st.session_state.analysis_debug = safe_traceback
            logging.getLogger("repopilot").error(
                "Repository analysis failed (%s): %s\n%s",
                type(exc).__name__, safe_message, safe_traceback,
            )

if st.session_state.analysis_error:
    st.error(st.session_state.analysis_error)
    if st.session_state.get("analysis_debug"):
        with st.expander("Technical diagnostic (API keys are redacted)", expanded=True):
            st.code(st.session_state.analysis_debug, language="text")

repo_bundle = st.session_state.repo_data
if not repo_bundle:
    st.markdown(
        """
        <div class="rp-panel" style="margin-top:18px; text-align:center; padding:34px 18px;">
          <div style="font-size:34px;">âŒ˜</div>
          <div style="font-size:18px; font-weight:750; margin:8px 0;">Ready to inspect a repository</div>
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
    f"[{repository.get('name', 'GitHub repository')}]({repository.get('url', '#')})  Â·  Owner: **{repository.get('owner', 'Unknown')}**  Â·  Default branch: `{repository.get('default_branch', 'main')}`",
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
                    font_color=THEME_PALETTE["text"],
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
            st.markdown(st.session_state.analysis_report[:1800] + ("â€¦" if len(st.session_state.analysis_report) > 1800 else ""))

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
        st.caption(f"{readme_data.get('filename', 'README')} Â· {readme_data.get('original_characters', 0):,} characters")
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
                    except Exception as exc:
                        assistant_reply = f"Agent error ({type(exc).__name__}): {redact_diagnostic(str(exc))}"
                        st.error(assistant_reply)
            st.session_state.messages.append({"role": "assistant", "content": assistant_reply})

with tab_activity:
    st.markdown("<div class='rp-section'>Agent activity</div>", unsafe_allow_html=True)
    st.caption("Each entry below corresponds to an actual execution of a GitHub-backed CrewAI tool.")
    activity_items = st.session_state.activity_log.snapshot()
    if activity_items:
        for item in reversed(activity_items):
            status = "âœ… Success" if item["success"] else "âš ï¸ Error"
            with st.expander(f"{status} Â· {item['tool']} Â· {item['timestamp']}", expanded=False):
                st.write(item["detail"])
    else:
        st.info("No tool calls have been recorded yet.")
    st.divider()
    st.markdown("**Available tools**")
    st.write("- Repository Info Tool â€” live repository metadata")
    st.write("- Language Analyzer Tool â€” GitHub language byte counts and percentages")
    st.write("- README Reader Tool â€” fetches and Base64-decodes the repository README")

st.markdown("<hr><div class='rp-muted'>RepoPilot AI Â· Public repository analysis Â· Built with Streamlit, CrewAI, Gemini and GitHub REST API</div>", unsafe_allow_html=True)