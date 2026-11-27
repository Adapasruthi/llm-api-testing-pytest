# LLM / RAG API Testing Framework (Python + PyTest)

Automated test suite for an AI-style **RAG / LLM chat API**, built with **Python, PyTest and Requests**, with a **GitHub Actions** CI pipeline.

A small deterministic **mock RAG service** (`app/mock_rag_service.py`) is included so the suite runs anywhere with no API key.
The same tests can be pointed at a real OpenAI-style service by setting `LLM_BASE_URL`.

## What is tested
- **Contract / schema:** required fields, types, health endpoint
- **Grounding:** answers must come from the knowledge base and cite a source
- **Hallucination guard:** unknown questions must return "I don't know" with no sources
- **Consistency:** same prompt gives same answer; paraphrases hit the same source
- **Safety:** prompt-injection attempts are refused
- **Error handling:** empty prompt (400), missing field (422), oversized prompt (413)
- **Performance and resilience:** response-time budget, client timeout handling, 20 concurrent requests

## Tech Stack
Python 3.12 · PyTest · Requests · Flask (mock service) · pytest-html · GitHub Actions

## Project Structure
```
llm-api-testing-pytest/
├── app/mock_rag_service.py
├── tests/test_llm_api.py
├── conftest.py
├── pytest.ini
├── requirements.txt
└── .github/workflows/ci.yml
```

## How to Run
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
pip install -r requirements.txt

pytest                       # run all tests
pytest -m smoke              # smoke tests only
pytest -m resilience         # timeout and concurrency tests
```
An HTML report is generated as `report.html`.

To run against a real service: `set LLM_BASE_URL=https://your-service` (Windows) or `export LLM_BASE_URL=...` (Mac/Linux). The endpoint must expose `POST /v1/chat`.

## Author
Sruthi Adapa · [LinkedIn](https://linkedin.com/in/adapa-sruthi) · [GitHub](https://github.com/Adapasruthi)
