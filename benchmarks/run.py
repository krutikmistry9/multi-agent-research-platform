"""Run paid/API-consuming evaluation only when explicitly invoked."""
import csv
import json
import time
from pathlib import Path
from backend.orchestrator import ResearchOrchestrator

questions = json.loads((Path(__file__).parent / "questions.json").read_text())
agent = ResearchOrchestrator()
rows = []
for example in questions:
    start = time.perf_counter()
    try:
        result = agent.research(example["query"], save_session=False)
        audit = result.get("evidence_audit", {})
        rows.append({"query": example["query"], "mode": "multi_agent",
                     "latency_s": round(time.perf_counter()-start,2),
                     "support_ratio_llm_judge": audit.get("supported_ratio"),
                     "claims_audited": len(audit.get("claims", [])),
                     "sources": len(result.get("sources", [])), "error": ""})
    except Exception as e:
        rows.append({"query": example["query"], "mode": "multi_agent", "error": str(e)[:200]})
with open(Path(__file__).parent / "results.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=["query","mode","latency_s","support_ratio_llm_judge","claims_audited","sources","error"])
    writer.writeheader()
    writer.writerows(rows)
print("Wrote benchmarks/results.csv; label-based retrieval and citation accuracy require human-annotated gold evidence.")
