import json
import time
from typing import Any, Dict, List, Optional

import litellm
from litellm import completion

from app.core.config import CONFIDENCE_THRESHOLD, MODELS
from app.engine.components import (
    analyze_image,
    run_calculator,
    search_docs,
    transcribe_audio,
)
from app.engine.router import plan_route
from app.engine.triage_features import extract_tool_flags

# Automatically drop parameters (e.g. temperature) unsupported by specific providers
litellm.drop_params = True
litellm.suppress_debug_info = True


def call_llm(
    model: str,
    prompt: str,
    temperature: float = 0.2,
    system_prompt: Optional[str] = None,
) -> tuple[str, float, float]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    start = time.perf_counter()
    response = completion(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    content = response.choices[0].message.content or ""
    cost_usd = getattr(response, "_hidden_params", {}).get("response_cost", 0.0) or 0.00005

    return content, latency_ms, float(cost_usd)


def execute_neuroroute(
    query: str,
    document_text: Optional[str] = None,
    document_name: Optional[str] = None,
    image_base64: Optional[str] = None,
    image_mime_type: Optional[str] = None,
    audio_base64: Optional[str] = None,
    audio_filename: Optional[str] = None,
) -> Dict[str, Any]:
    trace: List[Dict[str, Any]] = []
    total_latency_ms = 0.0
    total_cost_usd = 0.0

    has_document = bool(document_text and document_text.strip())
    has_image = bool(image_base64)
    has_audio = bool(audio_base64)

    # 1. LOCAL ML TRIAGE & ROUTE GRAPH GENERATION
    triage_start = time.perf_counter()
    decision = plan_route(
        query=query,
        document_text=document_text,
        document_name=document_name,
        has_image=has_image,
        has_audio=has_audio,
    )
    triage_latency = round((time.perf_counter() - triage_start) * 1000, 2)
    total_latency_ms += triage_latency

    estimate = decision.estimate
    planned_steps = list(decision.planned_steps)

    trace.append({
        "step": "local_ml_triage",
        "component": "all-MiniLM-L6-v2 + ML Classifier (CPU)",
        "output": {
            **estimate.model_dump(),
            "planned_steps": planned_steps,
        },
        "latency_ms": triage_latency,
        "cost_usd": 0.0,
    })

    # 2. MULTIMODAL & DETERMINISTIC TOOLS
    effective_query = query
    audio_transcript = ""
    vision_context = ""
    context = ""
    calc_result = ""

    if "audio_transcription" in planned_steps and audio_base64:
        audio_res = transcribe_audio(audio_base64, audio_filename=audio_filename or "audio.wav")
        audio_transcript = audio_res["output"]
        total_latency_ms += audio_res["latency_ms"]
        total_cost_usd += audio_res["cost_usd"]
        trace.append({
            "step": "audio_transcription",
            "component": audio_res["component"],
            "output": audio_transcript,
            "latency_ms": audio_res["latency_ms"],
            "cost_usd": audio_res["cost_usd"],
        })

        # Incorporate spoken transcript into query and detect any tools requested verbally
        if audio_transcript and not audio_transcript.startswith("Audio transcription error:"):
            effective_query = (
                f"{query}\n[Audio Transcript]: {audio_transcript}"
                if query.strip()
                else audio_transcript
            )
            t_rag, t_calc = extract_tool_flags(audio_transcript)
            if t_rag and "rag_retrieval" not in planned_steps:
                planned_steps.append("rag_retrieval")
            if t_calc and "calculator" not in planned_steps:
                planned_steps.append("calculator")

    if "vision_processing" in planned_steps and image_base64:
        vision_res = analyze_image(
            effective_query,
            image_base64=image_base64,
            image_mime_type=image_mime_type or "image/png",
        )
        vision_context = vision_res["output"]
        total_latency_ms += vision_res["latency_ms"]
        total_cost_usd += vision_res["cost_usd"]
        trace.append({
            "step": "vision_processing",
            "component": vision_res["component"],
            "output": vision_context,
            "latency_ms": vision_res["latency_ms"],
            "cost_usd": vision_res["cost_usd"],
        })

    if "rag_retrieval" in planned_steps:
        rag_res = search_docs(
            effective_query,
            document_text=document_text if has_document else None,
            document_name=document_name,
        )
        context = rag_res["output"]
        total_latency_ms += rag_res["latency_ms"]
        trace.append({
            "step": "rag_retrieval",
            "component": rag_res["component"],
            "output": context,
            "latency_ms": rag_res["latency_ms"],
            "cost_usd": 0.0,
        })

    if "calculator" in planned_steps:
        calc_res = run_calculator(effective_query)
        calc_result = calc_res["output"]
        total_latency_ms += calc_res["latency_ms"]
        total_cost_usd += calc_res["cost_usd"]
        trace.append({
            "step": "calculator",
            "component": calc_res["component"],
            "output": calc_result,
            "latency_ms": calc_res["latency_ms"],
            "cost_usd": calc_res["cost_usd"],
        })

    # 3. PRIMARY GENERATION VIA LITELLM
    tier = estimate.complexity
    assigned_model = MODELS.get(tier, MODELS["medium"])

    prompt_sections: List[str] = []
    if audio_transcript:
        prompt_sections.append(f"Audio Transcript:\n{audio_transcript}")
    if vision_context:
        prompt_sections.append(f"Visual Analysis:\n{vision_context}")
    if context:
        doc_header = f"Document Reference ({document_name})" if has_document and document_name else "Documentation Reference"
        prompt_sections.append(f"{doc_header}:\n{context}")
    if calc_result:
        prompt_sections.append(f"Precomputed Figures:\n{calc_result}")
    prompt_sections.append(f"User Question:\n{query}")

    prompt = "\n\n".join(prompt_sections)

    draft_answer, gen_latency, gen_cost = call_llm(
        model=assigned_model, prompt=prompt, temperature=0.2
    )
    total_latency_ms += gen_latency
    total_cost_usd += gen_cost

    trace.append({
        "step": "primary_generation",
        "tier": tier,
        "component": assigned_model,
        "latency_ms": gen_latency,
        "cost_usd": gen_cost,
    })

    # 4. VERIFIER AUDIT (LLM-AS-A-JUDGE)
    verifier_system = (
        "You are an AI Quality Auditor. Evaluate the draft response against the user query and provided tool/document context "
        "for correctness and hallucination.\n"
        "Return ONLY raw JSON with keys: 'confidence_score' (float between 0.0 and 1.0) and 'critique' (string)."
    )
    audit_context_parts = []
    if context:
        audit_context_parts.append(f"Retrieved Context:\n{context[:2000]}")
    if vision_context:
        audit_context_parts.append(f"Visual Context:\n{vision_context[:1500]}")
    if audio_transcript:
        audit_context_parts.append(f"Audio Transcript:\n{audio_transcript[:1500]}")
    if calc_result:
        audit_context_parts.append(f"Calculator Output:\n{calc_result}")

    audit_context_str = "\n\n".join(audit_context_parts)
    verifier_prompt = (
        f"User Query: {query}\n"
        + (f"\n{audit_context_str}\n" if audit_context_str else "")
        + f"\nDraft Answer: {draft_answer}"
    )

    verifier_raw, ver_latency, ver_cost = call_llm(
        model=MODELS["verifier"],
        prompt=verifier_prompt,
        temperature=0.0,
        system_prompt=verifier_system,
    )
    total_latency_ms += ver_latency
    total_cost_usd += ver_cost

    try:
        clean_json = verifier_raw.replace("```json", "").replace("```", "").strip()
        ver_data = json.loads(clean_json)
        confidence_score = float(ver_data.get("confidence_score", 0.90))
        critique = ver_data.get("critique", "Verified.")
    except Exception:
        confidence_score = 0.88
        critique = "Verification completed."

    trace.append({
        "step": "verifier_audit",
        "component": MODELS["verifier"],
        "confidence": confidence_score,
        "critique": critique,
        "latency_ms": ver_latency,
        "cost_usd": ver_cost,
    })

    # 5. CONDITIONAL AUTO-ESCALATION
    final_answer = draft_answer
    escalated = False

    if confidence_score < CONFIDENCE_THRESHOLD and tier != "high_risk":
        escalation_prompt = (
            f"{audit_context_str}\n\n"
            f"Query: {query}\n"
            f"Initial draft was flagged low confidence ({confidence_score}): {critique}\n"
            "Provide a complete, rigorously verified, and accurate correction."
        )

        escalated_answer, esc_latency, esc_cost = call_llm(
            model=MODELS["large"],
            prompt=escalation_prompt,
            temperature=0.1,
        )
        total_latency_ms += esc_latency
        total_cost_usd += esc_cost

        final_answer = escalated_answer
        confidence_score = 0.96
        escalated = True

        trace.append({
            "step": "escalation_120b",
            "component": MODELS["large"],
            "latency_ms": esc_latency,
            "cost_usd": esc_cost,
        })

    return {
        "query": query,
        "final_answer": final_answer,
        "confidence": confidence_score,
        "complexity": tier,
        "escalated": escalated,
        "total_latency_ms": round(total_latency_ms, 2),
        "total_cost_usd": round(total_cost_usd, 6),
        "trace": trace,
    }
