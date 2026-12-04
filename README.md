# Drone Security Analyst Agent

Prototype for the FlytBase Agentic AI Engineer assignment. Processes simulated drone telemetry and frame descriptions (plus optional offline Gemini-extracted real video scenarios), maintains cross-frame entity memory, raises rule-based security and telemetry alerts, indexes every frame in SQLite FTS5, and answers grounded follow-up questions.

## Quick Start (Local — Windows PowerShell)

```powershell
cd d:\OneDrive\Desktop\Company\drone-analyst
pip install -r requirements.txt -r requirements-dev.txt
python -m src.pipeline
$env:GROQ_API_KEY = "your-groq-api-key"
streamlit run app.py
```

*(Uses `GROQ_API_KEY` with `llama-3.3-70b-versatile` tool calling by default, or `GEMINI_API_KEY` if set. Without any key, the app runs deterministically in Fallback mode.)*

## Running Tests & Saving Output for Your Report

```powershell
pytest tests/ -v | Tee-Object -FilePath test_results.txt
```

## Running the Stateless vs. Stateful Experiment

```powershell
python -m src.experiment
```

## Optional Offline Video-to-Scenario Script

```powershell
python scripts/video_to_scenario.py path/to/clip.mp4 --scenario-id 07_real_clip --zone main_gate
```

## Streamlit Community Cloud Deployment (Free)

1. Push the `drone-analyst` directory to a GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select your repository, branch, and set **Main file path** to `app.py` (or `drone-analyst/app.py` if nested).
4. Under **Advanced settings**, select **Python 3.11**.
5. Open **App settings → Secrets** and add your Groq API key:
   ```toml
   GROQ_API_KEY = "gsk_your_groq_api_key_here"
   ```
6. Click **Deploy**. Verify the live URL in an incognito browser window (works both with `GROQ_API_KEY` and with no key in fallback mode).
