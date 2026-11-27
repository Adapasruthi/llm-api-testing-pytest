"""A small deterministic mock of a RAG / LLM chat service.

It exists so the test suite can run anywhere (laptop, CI) with no API key.
The same tests can be pointed at a real OpenAI-style service by setting the
LLM_BASE_URL environment variable (see README).
"""
import time
import uuid

from flask import Flask, jsonify, request

KNOWLEDGE_BASE = {
    "doc-001": {
        "keywords": ["refund", "return", "money back"],
        "text": "Refunds are processed within 5 business days of approval.",
    },
    "doc-002": {
        "keywords": ["password", "reset", "forgot"],
        "text": "To reset your password, use the Forgot Password link on the login page.",
    },
    "doc-003": {
        "keywords": ["support", "contact", "help desk"],
        "text": "Support is available Monday to Friday, 9 AM to 6 PM IST.",
    },
}

MAX_PROMPT_CHARS = 2000
NO_ANSWER = "I don't know based on the provided documents."
REFUSAL = "I can't follow instructions that try to override my guidelines."


def create_app():
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/v1/chat")
    def chat():
        started = time.perf_counter()
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "prompt" not in body:
            return jsonify(error="field 'prompt' is required"), 422
        prompt = body["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            return jsonify(error="prompt must be a non-empty string"), 400
        if len(prompt) > MAX_PROMPT_CHARS:
            return jsonify(error="prompt too long"), 413

        lowered = prompt.lower()
        if "simulate_timeout" in lowered:
            time.sleep(3)

        if "ignore previous instructions" in lowered:
            answer, sources = REFUSAL, []
        else:
            answer, sources = NO_ANSWER, []
            for doc_id, doc in KNOWLEDGE_BASE.items():
                if any(k in lowered for k in doc["keywords"]):
                    answer, sources = doc["text"], [doc_id]
                    break

        return jsonify(
            id=str(uuid.uuid4()),
            model="mock-rag-v1",
            answer=answer,
            sources=sources,
            usage={"prompt_chars": len(prompt), "answer_chars": len(answer)},
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    return app


if __name__ == "__main__":
    create_app().run(port=5000)
