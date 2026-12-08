# backend/app/triage.py

import os
import json
import time
import re
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBED_MODEL_NAME)

MEMORY_FILE = os.path.join(os.path.dirname(__file__), "learned_escalations.json")

BASE_SAMPLES = [
    # Tier 1: Easy
    ("hi", "easy"),
    ("hello", "easy"),
    ("hey there", "easy"),
    ("good morning", "easy"),
    ("thank you so much", "easy"),
    ("thanks for the help", "easy"),
    ("write a two-sentence motivational message", "easy"),
    ("what is the capital of france?", "easy"),
    ("tell me a quick programming joke", "easy"),
    ("translate 'good night' into spanish", "easy"),
    ("who wrote romeo and juliet?", "easy"),
    ("summarize what an api is in one simple sentence", "easy"),
    ("what does cpu stand for?", "easy"),
    ("give me three synonyms for happy", "easy"),
    ("format this text as a bulleted list: apples, oranges, pears", "easy"),
    ("say hello to my friend parv", "easy"),
    ("convert 10 kilometers to miles", "easy"),

    # Tier 2: Moderate
    ("what is the refund policy for annual subscriptions?", "moderate"),
    ("how do i cancel my billing account within 14 days?", "moderate"),
    ("what does the company warranty cover for hardware defects?", "moderate"),
    ("where can i find the terms of service regarding gdpr compliance?", "moderate"),
    ("what are the continental us shipping rates and delivery times?", "moderate"),
    ("calculate 15% discount on $450 and add $35 shipping fee", "moderate"),
    ("compute the total price for 3 items at $45 each with 8% sales tax", "moderate"),
    ("how much do i save if i get 25% off an $800 invoice?", "moderate"),
    ("summarize the attached compliance guide for team onboarding", "moderate"),
    ("extract all deadline dates from the uploaded project document", "moderate"),
    ("calculate compound interest on $5,000 for 3 years at 6% annual rate", "moderate"),

    # Tier 3: High-Risk
    ("explain the difference between optimistic concurrency control and pessimistic locking with a concrete deadlock scenario", "high_risk"),
    ("a farmer has 17 sheep and all but 9 run away. then he buys 3 more. how many sheep does he have now? explain step by step", "high_risk"),
    ("design a distributed byzantine fault tolerant consensus algorithm handling network partitions", "high_risk"),
    ("analyze the asymptotic time complexity of a recursive graph coloring backtracking algorithm on non-planar graphs", "high_risk"),
    ("solve this logic paradox: a barber shaves all men who do not shave themselves. who shaves the barber?", "high_risk"),
    ("prove correctness of a lock-free multi-producer multi-consumer queue using atomic compare-and-swap primitives", "high_risk"),
    ("debug this python multithreading race condition where a shared dictionary throws keyerror during concurrent iteration", "high_risk"),
    ("derive the closed-form mathematical expression for the steady-state probability distribution of an m/m/1 queue", "high_risk"),
    ("explain raft leader election split-vote edge cases and how randomized election timeouts resolve them", "high_risk"),
    ("write a formal inductive proof that the halting problem is undecidable for turing machines", "high_risk"),
]

_classes = ["easy", "moderate", "high_risk"]
_CLASS_CENTROIDS = {}
_LEARNED_CACHE = []

def _load_learned_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def _save_learned_memory(memory):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2)

def rebuild_centroids():
    global _CLASS_CENTROIDS, _LEARNED_CACHE
    _LEARNED_CACHE = _load_learned_memory()
    learned_prompts = [item["query"] for item in _LEARNED_CACHE]

    for c in _classes:
        texts = [text for text, label in BASE_SAMPLES if label == c]
        if c == "high_risk":
            texts.extend(learned_prompts)

        embs = embedder.encode(texts, normalize_embeddings=True)
        mean_vec = np.mean(embs, axis=0)
        _CLASS_CENTROIDS[c] = mean_vec / (np.linalg.norm(mean_vec) + 1e-9)

rebuild_centroids()

def learn_from_escalation(query: str, critique: str = "") -> dict:
    memory = _load_learned_memory()
    if any(item.get("query", "").lower() == query.strip().lower() for item in memory):
        return {"status": "already_learned", "count": len(memory)}

    new_record = {
        "query": query.strip(),
        "critique": critique,
        "timestamp": time.time(),
        "learned_tier": "high_risk"
    }
    memory.append(new_record)
    _save_learned_memory(memory)
    rebuild_centroids()
    return {"status": "learned", "count": len(memory), "record": new_record}

def get_learned_memory() -> list:
    return _load_learned_memory()

def reset_learned_memory() -> int:
    if os.path.exists(MEMORY_FILE):
        os.remove(MEMORY_FILE)
    rebuild_centroids()
    return 0

GREETING_TOKENS = {"hi", "hello", "hey", "hola", "thanks", "thank", "good morning", "good evening", "bye", "how are you"}
RETRIEVAL_KEYWORDS = ["policy", "refund", "terms", "warranty", "subscription", "cancel", "document", "attached", "manual", "guide", "clause"]
CALC_KEYWORDS = ["calculate", "compute", "discount", "fee", "sum", "multiply", "divide", "math", "apr", "interest", "tax"]
HIGH_RISK_TRIGGERS = ["deadlock", "concurrency", "race condition", "byzantine", "consensus", "asymptotic", "paradox", "lock-free", "undecidable", "turing machine"]

def classify_query(query: str, has_attached_doc: bool = False) -> dict:
    t0 = time.perf_counter()
    q_clean = query.strip()
    q_lower = q_clean.lower()
    words = re.findall(r"\w+", q_lower)
    word_count = len(words)

    if has_attached_doc:
        elapsed = (time.perf_counter() - t0) * 1000
        return {
            "complexity": "moderate",
            "needs_retrieval": True,
            "needs_calculator": False,
            "max_budget_usd": 0.0050,
            "triage_latency_ms": round(elapsed, 2),
            "confidence": 0.99,
            "learned_match": False
        }

    if _LEARNED_CACHE:
        learned_texts = [item["query"] for item in _LEARNED_CACHE]
        learned_embs = embedder.encode(learned_texts, normalize_embeddings=True)
        q_vec = embedder.encode([q_clean], normalize_embeddings=True)[0]
        sims = np.dot(learned_embs, q_vec)
        best_sim_idx = int(np.argmax(sims))
        best_learned_sim = float(sims[best_sim_idx])

        if best_learned_sim >= 0.78:
            elapsed = (time.perf_counter() - t0) * 1000
            return {
                "complexity": "high_risk",
                "needs_retrieval": False,
                "needs_calculator": False,
                "max_budget_usd": 0.0200,
                "triage_latency_ms": round(elapsed, 2),
                "confidence": round(best_learned_sim, 4),
                "learned_match": True,
                "learned_source": _LEARNED_CACHE[best_sim_idx]["query"]
            }

    if word_count <= 5 and any(token in q_lower for token in GREETING_TOKENS):
        elapsed = (time.perf_counter() - t0) * 1000
        return {
            "complexity": "easy",
            "needs_retrieval": False,
            "needs_calculator": False,
            "max_budget_usd": 0.0005,
            "triage_latency_ms": round(elapsed, 2),
            "confidence": 0.98,
            "learned_match": False
        }

    if any(trigger in q_lower for trigger in HIGH_RISK_TRIGGERS):
        elapsed = (time.perf_counter() - t0) * 1000
        return {
            "complexity": "high_risk",
            "needs_retrieval": False,
            "needs_calculator": False,
            "max_budget_usd": 0.0200,
            "triage_latency_ms": round(elapsed, 2),
            "confidence": 0.95,
            "learned_match": False
        }

    needs_retrieval = any(k in q_lower for k in RETRIEVAL_KEYWORDS)
    needs_calculator = any(k in q_lower for k in CALC_KEYWORDS) or bool(re.search(r"\d+\s*[%+\-*/]\s*\d+", q_lower))

    q_emb = embedder.encode([q_clean], normalize_embeddings=True)[0]
    similarities = {c: float(np.dot(q_emb, _CLASS_CENTROIDS[c])) for c in _classes}
    sorted_scores = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
    best_class, best_score = sorted_scores[0]
    runner_up_class, runner_up_score = sorted_scores[1]

    exp_scores = {c: np.exp(similarities[c] * 8.0) for c in _classes}
    confidence = float(exp_scores[best_class] / sum(exp_scores.values()))

    if (needs_retrieval or needs_calculator) and best_class == "easy":
        best_class = "moderate"

    if (best_score - runner_up_score) < 0.035 and best_class == "easy":
        best_class = "moderate"

    budget_map = {"easy": 0.0005, "moderate": 0.0050, "high_risk": 0.0200}
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return {
        "complexity": best_class,
        "needs_retrieval": needs_retrieval,
        "needs_calculator": needs_calculator,
        "max_budget_usd": budget_map.get(best_class, 0.0050),
        "triage_latency_ms": round(elapsed_ms, 2),
        "confidence": round(confidence, 4),
        "learned_match": False
    }
