import time
from app.engine.estimator import estimate_complexity

TEST_CASES = [
    # Easy
    ("hi", "easy", False, False),
    ("Hello, can you write a two-sentence motivational message?", "easy", False, False),
    ("What is the capital of Australia?", "easy", False, False),
    ("Translate good evening into German", "easy", False, False),
    ("Give me three synonyms for resilient", "easy", False, False),
    ("Who invented the telephone?", "easy", False, False),
    # Moderate (RAG / Math / Standard tasks)
    ("What is the refund policy for annual subscriptions?", "moderate", True, False),
    ("Calculate 15% discount on $450 and add $35 shipping fee.", "moderate", False, True),
    ("Summarize the attached PDF document", "moderate", True, False),
    ("Write a Python script to reverse a linked list", "moderate", False, False),
    ("How does our SLA handle enterprise incident response?", "moderate", True, False),
    ("Compute 22% of 1500 minus 45", "moderate", False, True),
    ("Draft a weekly sprint summary email for stakeholders", "moderate", False, False),
    # High-Risk (Concurrency / Riddles / Proofs / Security / Architecture)
    (
        "Explain the difference between optimistic concurrency control and pessimistic locking with a concrete deadlock scenario.",
        "high_risk",
        False,
        False,
    ),
    (
        "A farmer has 17 sheep and all but 9 run away. Then he buys 3 more. How many sheep does he have now? explain step by step",
        "high_risk",
        False,
        False,
    ),
    (
        "Compare microservices vs monolith architecture for high-throughput fintech systems",
        "high_risk",
        False,
        False,
    ),
    (
        "If a clock shows 3:15, what is the exact angle between the hour and minute hands?",
        "high_risk",
        False,
        False,
    ),
    (
        "Prove that there are infinitely many prime numbers by contradiction",
        "high_risk",
        False,
        False,
    ),
    (
        "Diagnose a deadlock caused by lock ordering inversion across two database transactions",
        "high_risk",
        False,
        False,
    ),
    (
        "Audit an authentication service for JWT algorithm confusion and signature bypass vulnerabilities",
        "high_risk",
        False,
        False,
    ),
    (
        "Explain the birthday paradox probability with 23 people in a room",
        "high_risk",
        False,
        False,
    ),
    (
        "Find the SQL injection and auth bypass flaws in this login handler",
        "high_risk",
        False,
        False,
    ),
    (
        "Can you summarize what Kubernetes does in one simple sentence?",
        "easy",
        False,
        False,
    ),
    (
        "Calculate 18% tip on a $95 meal",
        "moderate",
        False,
        True,
    ),
    (
        "What is our encryption standard for inference logs?",
        "moderate",
        True,
        False,
    ),
    # Paraphrased / keyword-free generalization cases
    (
        "My app freezes when two threads update the same user balance simultaneously",
        "high_risk",
        False,
        False,
    ),
    (
        "What happens when a coordinator crashes mid-commit across two databases?",
        "high_risk",
        False,
        False,
    ),
    (
        "Why do I double my odds of winning by switching doors in that game show?",
        "high_risk",
        False,
        False,
    ),
    (
        "How can an attacker forge a session token when the server trusts the header algorithm?",
        "high_risk",
        False,
        False,
    ),
    (
        "Explain why recursive backtracking blows up exponentially on large graphs",
        "high_risk",
        False,
        False,
    ),
    (
        "Can two goroutines starve each other without crashing?",
        "high_risk",
        False,
        False,
    ),
    (
        "Explain why CAP theorem prevents both strong consistency and availability during a split",
        "high_risk",
        False,
        False,
    ),
    (
        "What is the difference between a process and a thread?",
        "moderate",
        False,
        False,
    ),
    (
        "How do I get my money back if I bought a yearly plan ten days ago?",
        "moderate",
        True,
        False,
    ),
    (
        "If a jacket is $120 and on sale for 30% off, what do I pay?",
        "moderate",
        False,
        True,
    ),
    (
        "Does your service store my prompt history on OpenAI or third-party servers?",
        "moderate",
        True,
        False,
    ),
    (
        "Draft a polite follow-up email after a product demo",
        "moderate",
        False,
        False,
    ),
    (
        "How many corners does a cube have?",
        "easy",
        False,
        False,
    ),
    (
        "Write a short poem about a sleepy cat",
        "easy",
        False,
        False,
    ),
    (
        "Hey, could you help me phrase a birthday wish nicely?",
        "easy",
        False,
        False,
    ),
]


def run_benchmark() -> None:
    # Warmup embedding & classifier pipeline
    _ = estimate_complexity("warmup")

    passed = 0
    latencies = []

    for query, exp_tier, exp_rag, exp_calc in TEST_CASES:
        t0 = time.perf_counter()
        res = estimate_complexity(query)
        dt_ms = (time.perf_counter() - t0) * 1000
        latencies.append(dt_ms)

        ok = (
            res.complexity == exp_tier
            and res.needs_retrieval == exp_rag
            and res.needs_calculator == exp_calc
        )
        if ok:
            passed += 1

        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {query[:52]:52s} | "
            f"tier={res.complexity:9s} (exp {exp_tier:9s}) | "
            f"rag={str(res.needs_retrieval):5s}({str(exp_rag):5s}) | "
            f"calc={str(res.needs_calculator):5s}({str(exp_calc):5s}) | "
            f"{dt_ms:5.1f}ms | {res.reasoning}"
        )

    avg_ms = sum(latencies) / len(latencies)
    print(f"\nSummary: {passed}/{len(TEST_CASES)} passed | Avg latency: {avg_ms:.2f} ms")
    assert passed == len(TEST_CASES), f"{len(TEST_CASES) - passed} benchmark case(s) failed!"


if __name__ == "__main__":
    run_benchmark()
