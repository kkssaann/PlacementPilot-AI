# PlacementPilot AI

An educational, free-first **AI job discovery, resume analysis, skill matching, and application tracking** project.

## Working features in this version

1. Fetch and filter live jobs from selected **Greenhouse** company boards (Lynx Analytics, Razorpay, Sigmoid) and **Lever** (Appen).
2. Upload a **text-based PDF resume** and review extracted text locally using PyMuPDF.
3. Send reviewed text to **Groq** for a structured student profile; **Pydantic** validates the format.
4. Retrieve a selected job's full description and extract job requirements using Groq.
5. Compare explicitly extracted technical skills with Python and show verified/unverified requirements. Experience and education remain separate manual checks.
6. Save jobs and update application status in a **local SQLite** database.

**Not built yet:** Adzuna, full eligibility verification, RAG, LangGraph, MCP, FastAPI, authentication, and production deployment. Those will be added to this same project progressively, without day-specific scripts.

## Folder structure

```text
ai-placement/
├── app.py                       # Streamlit UI
├── placementpilot/
│   ├── __init__.py
│   ├── config.py                # Settings and public board IDs
│   ├── models.py                # Pydantic classes
│   ├── job_sources.py           # Greenhouse/Lever integrations
│   ├── resume.py                # Local PDF extraction
│   ├── ai_service.py            # Groq calls
│   ├── matching.py              # Skill matching rules
│   └── database.py              # Local saved-job tracker
├── tests/                       # Unit tests, no live API calls
├── data/                        # Auto-created local SQLite database
├── notebooks/                   # Future .ipynb experiments
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup in VS Code (Windows / PowerShell)

From the project folder:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace `your_groq_api_key_here` with your Groq key (get one at https://console.groq.com/keys). **Never post the key or commit `.env`.**

Start the application:

```powershell
python -m streamlit run app.py
```

Your browser should open `http://localhost:8501`.

Run tests:

```powershell
python -m pytest -q
```

If PowerShell blocks activation, you can instead run `.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.venv\Scripts\python.exe -m streamlit run app.py` without activating.

## Recommended workflow

1. Open **Find Jobs**; filter roles and cities and select a job for matching.
2. Open **Resume Analyzer**; upload a **redacted/sample** text-based PDF, review the text, then click **Analyze Resume with AI**.
3. Open **Match a Job**; select a real vacancy and click **Analyze Job & Match Skills**.
4. Use **Saved Jobs** to track opportunities locally.

## Important limitations

- Greenhouse and Lever expose **company-specific job boards**, not all jobs on the internet. Postings change. Greenhouse/Lever calls can fail; the app shows available results and warnings. No auto-apply function exists.
- Groq has free-tier quotas; requests may rate-limit and might cost money if you upgrade your plan. The code makes an LLM call **only** when you click an analysis button.
- The input to Groq is capped at 16,000 characters; longer descriptions/resumes are truncated. Groq extracts information but may make factual mistakes: manually verify extracted data and any eligibility conditions.
- `matching.py` implements simple, conservative skill-name/alias matching. It doesn't infer skills from a person's background without explicit extracted evidence. "Not verified" does **not** mean the person does not know the skill. The percentage is *not* a hiring prediction.
- The PDF is read locally, but clicking **Analyze Resume with AI** sends the reviewed text to Groq. Avoid uploading real contact information when testing. Check provider privacy policies before using real resumes.
- SQLite tracker is **local-only**, has no per-user accounts or security, and must **not** be deployed as a multi-user service as is. For public deployment, we will add authentication, user-scoped storage, and persistent hosting.
- OCR for scanned PDFs and retrieval/agent features will be added later when needed.

## Dependencies

Python 3.11+ recommended. Streamlit, Requests, PyMuPDF, BeautifulSoup, Groq SDK, Pydantic, python-dotenv, pytest.

Official API documentation:
- Greenhouse: https://docs.greenhouse.io/job-board
- Lever: https://github.com/lever/postings-api
- Groq structured outputs: https://console.groq.com/docs/structured-outputs

## Step 1 upgrade: automatic multi-job recommendations

The sidebar now has **AI Recommendations**, in addition to **Match a Job**.

1. Analyze a sample/redacted resume once in **Resume Analyzer**.
2. Open **AI Recommendations**. Choose role and location filters.
3. Set the maximum descriptions to screen (12 by default), and how many top jobs receive full Groq requirement analysis (4 by default).
4. Click **Find & Rank Jobs**. Verified/unverified skills, a technical coverage score, and separate experience and education requirements appear for detailed matches.
5. Expand the other sections to see screened but unscored jobs and additional listings that have not yet been screened. No job silently receives a fabricated score.

Job descriptions and Groq requirement extractions are cached in Streamlit to reduce repeated API calls. Resume text is not in the shared cache. The preliminary skill-mention screen is just a heuristic, not verification of mandatory requirements. Result scores are for **technical skills only**, never hiring probability. In this prototype, the detailed AI analysis is intentionally capped to protect free-tier usage. A full automatic ranking of all company listings would require more requests and robust batching/background processing.

## Step 2 — Local Embeddings + ChromaDB Knowledge Search

The **Knowledge Search** sidebar page indexes selected live job descriptions and optional non-sensitive placement-policy PDFs into a local Chroma database using LangChain's Chroma integration and a local Sentence Transformers embedding model (`all-MiniLM-L6-v2`). PDFs retain a source filename and page number in each search result. No paid embedding API is required. First use downloads the model. The index persists under `data/chroma/` and is excluded by `.gitignore`.

**This is semantic retrieval, not generation.** Step 3 will connect the retrieved passages to a Groq-powered RAG answer with citations. Never index sensitive documents in this prototype; the local database is not encrypted or access-controlled.

See `STEP2_SETUP.md` for installation and testing steps.
