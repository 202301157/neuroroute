import base64
import importlib.util
import io
import os
from unittest.mock import patch

from PIL import Image

from app.engine.components import analyze_image, run_calculator, search_docs, transcribe_audio
from app.engine.executor import execute_neuroroute
from app.engine.router import plan_route
from app.main import RouteRequest, route_query, triage_preview


def test_semantic_rag_uploaded_doc() -> None:
    sample_doc = (
        "Section 1: Office Wi-Fi & Hardware.\n"
        "Employees receive a $1,500 stipend for ergonomic desks and laptops.\n\n"
        "Section 2: Parental & Medical Leave.\n"
        "Full-time staff are entitled to 16 weeks of paid parental leave and flexible return-to-work hours.\n\n"
        "Section 3: Travel Reimbursement.\n"
        "Meals during business trips are reimbursed up to $75 per day with itemized receipts."
    )
    # Paraphrased query without exact words "parental" or "leave"
    res = search_docs(
        "How many weeks off do new parents get after having a baby?",
        document_text=sample_doc,
        document_name="employee_handbook.pdf",
        top_k=2,
    )
    assert "employee_handbook.pdf" in res["component"]
    assert "16 weeks of paid parental leave" in res["output"], f"Unexpected RAG output: {res['output']}"
    print("[PASS] Semantic RAG retrieved correct uploaded document chunk via meaning.")


def test_ast_and_word_math_calculator() -> None:
    cases = [
        ("Calculate 15% discount on $450 and add $35 shipping fee.", "417.50"),
        ("Compute the total price for 3 items at $45 each with 8% sales tax", "145.80"),
        ("Add 18% gratuity to a $142.50 dinner bill and split it 5 ways", "33.63"),
        ("Calculate compound interest on $5,000 for 3 years at 6% annual rate", "5,955.08"),
        ("Calculate the monthly amortized cost of a $12,000 server over 36 months at 5% apr", "359.65"),
        ("Compute 480 divided by 12 multiplied by 1.15", "46"),
        ("Compute 22% of 1500 minus 45", "285"),
        ("If a jacket is $120 and on sale for 30% off, what do I pay?", "84.00"),
    ]
    for query, expected_substr in cases:
        res = run_calculator(query)
        assert expected_substr in res["output"], f"Math failed for {query!r}: got {res['output']!r}"
        assert res["cost_usd"] == 0.0
    print(f"[PASS] AST + Word-Math Solver passed {len(cases)}/{len(cases)} financial & arithmetic cases.")


def test_multimodal_routing_and_executor_trace_sync() -> None:
    # Create a tiny valid in-memory PNG
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 120, 220)).save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    aud_b64 = base64.b64encode(b"RIFF....WAVEfmt ").decode("utf-8")

    # 1. Triage endpoint check with multimodal flags
    triage_res = triage_preview(
        RouteRequest(
            query="What is shown in this receipt and what is the total?",
            image_base64=img_b64,
            image_mime_type="image/png",
            audio_base64=aud_b64,
            audio_filename="note.wav",
        )
    )
    assert triage_res.needs_vision is True
    assert triage_res.needs_audio is True
    assert triage_res.complexity in ("moderate", "high_risk")

    # 2. Plan route check
    decision = plan_route(
        query="Summarize this PDF and compute 15% discount on $450 and add $35 shipping fee",
        document_text="Annual Plan Contract: Base rate is $450. Shipping is $35.",
        document_name="contract.pdf",
        has_image=True,
        has_audio=True,
    )
    for expected_step in ("audio_transcription", "vision_processing", "rag_retrieval", "calculator"):
        assert expected_step in decision.planned_steps, f"Missing {expected_step} in {decision.planned_steps}"

    # 3. End-to-end executor trace sync check (mocking external LLM/STT HTTP calls)
    class _MockMsg:
        def __init__(self, content: str):
            self.content = content

    class _MockChoice:
        def __init__(self, content: str):
            self.message = _MockMsg(content)

    class _MockCompletion:
        def __init__(self, content: str):
            self.choices = [_MockChoice(content)]
            self._hidden_params = {"response_cost": 0.0001}

    class _MockTranscript:
        text = "What is the refund policy on annual subscriptions and 15% discount on $450 plus $35?"
        _hidden_params = {"response_cost": 0.00005}

    def fake_completion(model, messages, **kwargs):
        if isinstance(messages[0].get("content"), list):
            return _MockCompletion("Invoice receipt shows $450 subtotal and $35 shipping.")
        sys_msg = messages[0].get("content", "") if messages[0]["role"] == "system" else ""
        if "Quality Auditor" in sys_msg:
            return _MockCompletion('{"confidence_score": 0.72, "critique": "Verify edge case."}')
        return _MockCompletion("Final verified answer with document and math context.")

    with (
        patch("app.engine.components.completion", side_effect=fake_completion),
        patch("app.engine.components.transcription", return_value=_MockTranscript()),
        patch("app.engine.executor.completion", side_effect=fake_completion),
    ):
        result = route_query(
            RouteRequest(
                query="",
                document_text="Refund Policy: Annual subscriptions receive a full refund within 14 days.",
                document_name="policy.pdf",
                image_base64=img_b64,
                image_mime_type="image/png",
                audio_base64=aud_b64,
                audio_filename="voice.wav",
            )
        )

    step_names = [s["step"] for s in result["trace"]]
    for required in (
        "local_ml_triage",
        "audio_transcription",
        "vision_processing",
        "rag_retrieval",
        "calculator",
        "primary_generation",
        "verifier_audit",
        "escalation_120b",
    ):
        assert required in step_names, f"Missing trace step {required!r} in {step_names}"

    # 4. Verify frontend generate_fsm_graph renders all synced steps without error
    frontend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "app.py"))
    spec = importlib.util.spec_from_file_location("frontend_app", frontend_path)
    assert spec is not None and spec.loader is not None
    with open(frontend_path, "r", encoding="utf-8-sig") as f:
        src = f.read()
    # Extract and test generate_fsm_graph in isolation without starting Streamlit UI
    ns = {}
    exec(src.split("# ----------------- SIDEBAR -----------------")[0], ns)
    dot = ns["generate_fsm_graph"](result)
    for node_id in ("audio [", "vision [", "rag [", "calc [", "primary [", "verifier [", "escalate ["):
        assert node_id in dot, f"FSM DOT missing node {node_id!r}"

    print("[PASS] Multimodal routing, document upload, executor trace sync, and FSM DOT rendering all passed.")


if __name__ == "__main__":
    test_semantic_rag_uploaded_doc()
    test_ast_and_word_math_calculator()
    test_multimodal_routing_and_executor_trace_sync()
    print("\nALL COMPONENT & END-TO-END TESTS PASSED!")
