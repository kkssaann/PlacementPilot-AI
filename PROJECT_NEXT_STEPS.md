# PlacementPilot AI — upcoming implementation modules

These are planned filenames inside the **same** project. They will be created only when their features actually work, without day-number scripts or empty placeholder code.

- `placementpilot/rag.py` — placement-document loading, retrieval, grounded answers/citations.
- `placementpilot/agent.py` — LangGraph orchestration, state and human approval.
- `placementpilot/tools.py` — controlled tools and MCP integration.
- `api/main.py` — FastAPI endpoints for the deployed backend.
- `tests/test_rag.py`, `tests/test_agent.py`, etc. — new tests for new features.
- `notebooks/matching_experiments.ipynb` — offline experiments when needed.
- `notebooks/evaluation.ipynb` — quality evaluation and benchmark experiments when needed.

Current working code is in `app.py` and the Python modules already included under `placementpilot/`.
