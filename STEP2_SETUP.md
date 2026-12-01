# PlacementPilot AI — Step 2: Local Embeddings + ChromaDB

## Replace/add these files in your existing `D:\KSAN\ai-placement`

**Replace**
- `app.py`
- `requirements.txt`
- `.gitignore` (adds `data/chroma/` to ignore local indexed data)

**Add**
- `placementpilot/embeddings.py`
- `placementpilot/rag.py`
- `tests/test_rag.py`

Do **not** delete other files. In particular, keep `.env`, `placementpilot/ai_service.py` (including the previously applied Groq JSON fix), `placementpilot/database.py`, and the local SQLite database.

## Setup (Windows PowerShell, VS Code terminal)

```powershell
cd D:\KSAN\ai-placement
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

If Windows has issues installing heavy machine-learning dependencies on Python 3.13, use Python 3.11 in a clean `.venv` for this project. The `sentence-transformers` package also installs PyTorch and related model dependencies.

## How to try the feature

1. Select **Knowledge Search** in the Streamlit sidebar.
2. Leave the role filter as **AI** and leave location blank. Click **Index matching jobs** (default: 5 jobs). This fetches descriptions from the already configured Greenhouse and Lever company boards, splits the text, creates embeddings locally, and writes chunks to `data/chroma/`.
3. Enter a semantic question such as **Which jobs involve RAG and vector databases?**, then click **Search knowledge**.
4. Optional: upload a **public or synthetic placement-policy PDF**, and click **Index PDF**. Search for its policy details. The search results show document name and page number for PDF passages.

## Important notes

- Initial model download requires internet; embeddings run locally on CPU afterward. No new embedding API key is needed.
- This is *retrieval only*: Step 3 will add a LangChain + Groq RAG assistant that generates answers grounded in retrieved passages with citations.
- The Chroma index is **local and persistent**. It includes the full text of indexed documents and must be treated as private local data. Do not index sensitive resumes or student records. The folder is `.gitignore`d.
- When job details change, click **Index matching jobs** again to update the selected postings. Deleted/offline jobs are not automatically purged from the local index yet.
- Tests use fake in-memory stores and do not make Groq calls, download an embedding model, or access job APIs. Local model installation, indexing, and similarity search must be verified on your PC.
