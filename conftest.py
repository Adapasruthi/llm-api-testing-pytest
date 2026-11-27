import os
import threading

import pytest
import requests
from werkzeug.serving import make_server

from app.mock_rag_service import create_app


@pytest.fixture(scope="session")
def base_url():
    """Use LLM_BASE_URL if set (real service), else start the local mock service."""
    external = os.getenv("LLM_BASE_URL")
    if external:
        yield external.rstrip("/")
        return
    server = make_server("127.0.0.1", 0, create_app())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="session")
def api():
    session = requests.Session()
    yield session
    session.close()


@pytest.fixture
def ask(api, base_url):
    """Helper: send a prompt and return the raw response."""
    def _ask(prompt, timeout=10, **kwargs):
        return api.post(f"{base_url}/v1/chat", json={"prompt": prompt}, timeout=timeout, **kwargs)
    return _ask
