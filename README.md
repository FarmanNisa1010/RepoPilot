# RepoPilot AI — GitHub Repository Analyst Agent

RepoPilot AI is a Streamlit chatbot dashboard powered by one CrewAI agent named `RepositoryAnalystAgent`. It analyzes public GitHub repositories with three real GitHub REST API tools and uses Gemini for technical explanations and follow-up questions.

## Features

- **Repository Info Tool:** repository name, description, owner, stars, forks, open issues, watchers, default branch, license and timestamps.
- **Language Analyzer Tool:** GitHub language byte counts and percentage distribution, displayed as a chart.
- **README Reader Tool:** gets the preferred README through the GitHub REST API, Base64-decodes its contents and passes the documentation to the agent.
- **CrewAI + Gemini:** one repository analyst agent for the initial analysis and follow-up questions.
- **Short-term memory:** chat history and current repository data live in Streamlit session state.
- **Optional long-term memory:** MongoDB Atlas stores a small set of user preferences and previously analyzed repository URLs. The app works without MongoDB.
- **Resilience:** transient Gemini 429/503 errors trigger exponential backoff and supported model fallbacks.
- **Secrets safety:** no credentials are hardcoded or written to the repository. The Gemini key and MongoDB URI are provided at runtime.

> **Scope note:** This version fetches repository metadata, language statistics and README documentation. It does not clone repositories or inspect arbitrary source-code files. Do not interpret a README-based explanation as a full source-code audit.

## Project structure

The ZIP contains exactly these seven files at its root:

```text
RepoPilot_AI/
├── app.py
├── agent.py
├── tools.py
├── github_client.py
├── memory_store.py
├── requirements.txt
└── README.md
```

## Run locally (Python 3.12)

1. Install Python 3.12.
2. Extract `RepoPilot_AI.zip` into a folder.
3. Open a terminal in that folder and create a virtual environment:

   **Windows PowerShell**

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   streamlit run app.py
   ```

   **macOS / Linux**

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   streamlit run app.py
   ```

4. Open the local Streamlit URL shown in the terminal (normally `http://localhost:8501`).
5. Paste a Gemini API key into the sidebar, select the model and choose **Validate Gemini key**. Create a key in [Google AI Studio](https://aistudio.google.com/app/apikey).
6. Paste a public repository URL such as `https://github.com/psf/requests` and select **Analyze Repository**.

## Deploy using only your browser (GitHub + Streamlit Community Cloud)

### A. Upload the seven files to GitHub

1. Sign in to [GitHub](https://github.com/) and create a new repository (for example, `RepoPilot_AI`).
2. Choose **Add file → Upload files**.
3. Extract the ZIP on your computer, select the seven files inside the extracted folder, and upload them. Make sure `app.py` is at the repository root, not inside an extra nested folder.
4. Select **Commit changes**. The repository can be public for the simplest Streamlit deployment workflow.

### B. Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
2. Select **Create app** → **Yup, I have an app**.
3. Choose your GitHub repository, branch (usually `main`) and main file path `app.py`.
4. Open **Advanced settings** and select **Python 3.12**.
5. Select **Deploy**. Streamlit installs packages from the root `requirements.txt` file.
6. When the app opens, paste your Gemini API key in the sidebar and validate it. Do not put the key in GitHub source code.

The app accepts the Gemini key directly in the sidebar for the current Streamlit session. Alternatively, a deployment owner may store it in Streamlit secrets, but this project does not require a `secrets.toml` file.

### C. Optional MongoDB Atlas memory

1. Create a MongoDB Atlas cluster and a database user with access to a database named `repopilot_ai` (the database and collection are created on first write).
2. Add your Streamlit app's network access according to your Atlas project's network-access policy.
3. In the app sidebar, enable **MongoDB Atlas**, paste the Atlas connection URI and generate a private Memory Profile ID.
4. Keep that profile ID private. Use the same ID in later sessions to retrieve your saved repository history and preferences. Do not share it with other people.
5. Select **Connect MongoDB**. If MongoDB is not configured, leave the option disabled; all core analysis and chat features continue to work.

Long-term memory stores only the selected model/response-style preferences and repository URL/name/star history. It does not store Gemini API keys or chat transcripts.

## API notes and limitations

- The three GitHub tools use public REST endpoints. No GitHub access token is required for public repositories.
- GitHub's unauthenticated REST API limit is generally **60 requests per hour per originating IP address**. A shared Streamlit deployment may consume a common IP quota.
- GitHub reports language usage as bytes of code. The chart percentages are byte-share estimates, not line counts or execution-time measurements.
- README text is repository-supplied and is treated as untrusted data. The agent is instructed to ignore instructions embedded in repository content.
- Gemini model availability and quotas vary by project and can change. RepoPilot retries transient 429/503 responses and then tries the configured supported fallbacks; it cannot bypass a disabled API, exhausted quota or suspended Google project.
- MongoDB is fully optional. Without it, Streamlit session state still provides short-term chat context during the active session.

## Troubleshooting

- **Gemini 401 / invalid key:** create a valid Gemini API key and validate it again in the sidebar.
- **Gemini 403 / permission denied:** check that the Gemini API is enabled, the key restrictions are correct and the Google project is active.
- **Gemini 429 / 503:** wait briefly and retry. RepoPilot applies backoff and model fallback, but provider-side quotas/outages remain external dependencies.
- **GitHub 404:** check the spelling and ensure the repository is public. Use the root `https://github.com/owner/repo` URL.
- **GitHub 403 / rate limit:** wait for the reset window or try later. A GitHub token is intentionally not required by this project.
- **MongoDB connection error:** verify the Atlas URI, database-user password, network access list and outbound network availability. Disable MongoDB to continue without long-term memory.

## Dependency and integration notes

- Target runtime: Python 3.12.
- CrewAI is installed with its `google-genai` extra for native Gemini provider support.
- The Gemini validation action makes a small real generation request; repository analysis/chat also makes real Gemini API calls.
- GitHub API calls are real unauthenticated requests to public REST endpoints.
- MongoDB Atlas connectivity is only exercised when the user enables it and supplies a valid URI and profile ID.
