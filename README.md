# PlacementPilot AI

An AI-powered placement assistant built with **Python, Streamlit, Groq, LangChain, ChromaDB and SQLite**.

PlacementPilot AI helps students discover job opportunities, analyze resumes, match skills with job requirements, and track applications.

## Features

- **Job Discovery:** Fetch jobs from Greenhouse and Lever company boards.
- **Resume Analysis:** Extract and analyze text from PDF resumes using Groq.
- **Skill Matching:** Compare candidate skills with job requirements.
- **AI Recommendations:** Find and rank relevant job opportunities.
- **Knowledge Search:** Search job descriptions and placement documents using local embeddings and ChromaDB.
- **Application Tracking:** Save jobs and track application status using SQLite.

## Tech Stack

- **Language:** Python
- **Frontend:** Streamlit
- **Backend/API:** Python, FastAPI (planned)
- **AI/LLM:** Groq
- **RAG & Retrieval:** LangChain, ChromaDB, Sentence Transformers
- **Database:** SQLite
- **Validation:** Pydantic
- **Testing:** Pytest

## Project Setup

Clone the repository:

```bash
git clone https://github.com/kkssaann/PlacementPilot-AI.git
cd PlacementPilot-AI
```

Create and activate a virtual environment (Windows):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure your Groq API key in a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Run the application:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Run Tests

```bash
pytest -q
```

## Project Structure

```text
ai-placement/
├── api/
├── data/
├── eval_cases/
├── notebooks/
├── placementpilot/
├── tests/
├── app.py
├── requirements.txt
├── .env.example
└── README.md
```

## Current Limitations

- Job listings are limited to selected Greenhouse and Lever boards.
- Resume analysis sends reviewed text to Groq when requested.
- Skill matching uses conservative skill-name and alias matching.
- SQLite storage is local and intended for a single-user prototype.
- Advanced agent workflows, authentication and production deployment are future improvements.

**Note:** This is an educational project under active development. AI-generated results should always be manually verified.