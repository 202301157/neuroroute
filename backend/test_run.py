from app.engine.executor import execute_neuroroute

query = "What is the refund policy for annual subscriptions?"
res = execute_neuroroute(query)

print("\n=== PIPELINE REPORT ===")
print("Assigned Tier: ", res["complexity"])
print("Total Latency: ", f"{res['total_latency_ms']} ms")
print("Total Cost:    ", f"${res['total_cost_usd']}")
print("Confidence:    ", res["confidence"])
print("Escalated:     ", res["escalated"])

print("\nFinal Answer:")
print(res["final_answer"])

print("\nExecution Trace:")
for step in res["trace"]:
    step_name = step.get("step")
    comp = step.get("component")
    lat = step.get("latency_ms", 0)
    cost = step.get("cost_usd", 0.0)
    print(f"  -> {step_name} via {comp} ({lat}ms, ${cost})")
