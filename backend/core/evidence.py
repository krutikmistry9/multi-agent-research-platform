"""Claim-level source-grounded auditing. LLM judgments are not proof of truth."""
import json
import re
from typing import Any, Dict, List

class EvidenceAuditor:
    def __init__(self, llm):
        self.llm = llm

    def audit(self, report: str, sources: List[Dict[str, Any]], max_claims: int = 12):
        evidence = []
        for i, src in enumerate(sources[:15]):
            snippet = src.get("content") or src.get("snippet") or ""
            evidence.append({"id": i + 1, "title": src.get("title") or src.get("source", "Source"),
                             "url": src.get("url", ""), "passage": str(snippet)[:1500]})
        if not evidence:
            return {"claims": [], "supported_ratio": 0.0, "warning": "No source passages available for verification"}
        prompt = f"""Audit the report against ONLY the supplied evidence passages. Extract up to {max_claims} substantive factual claims. For each classify status as supported, contradicted, or insufficient_evidence. A citation is valid only if its passage directly supports the claim. Return ONLY a JSON object with a claims array; each entry has claim, status, evidence_ids (integer list), rationale. Do not assume that an unverified statement is true.
REPORT:
{report[:13000]}
EVIDENCE:
{json.dumps(evidence, ensure_ascii=False)[:18000]}"""
        try:
            raw = self.llm.invoke([prompt]).content
            match = re.search(r"\{.*\}", str(raw), re.S)
            parsed = json.loads(match.group(0) if match else raw)
            claims = parsed.get("claims", [])[:max_claims]
            valid = {x["id"] for x in evidence}
            clean = []
            for claim in claims:
                status = claim.get("status", "insufficient_evidence")
                if status not in ("supported", "contradicted", "insufficient_evidence"):
                    status = "insufficient_evidence"
                ids = [int(x) for x in claim.get("evidence_ids", []) if str(x).isdigit() and int(x) in valid]
                if status == "supported" and not ids:
                    status = "insufficient_evidence"
                clean.append({"claim": str(claim.get("claim", "")), "status": status,
                              "evidence_ids": ids, "rationale": str(claim.get("rationale", ""))})
            ratio = sum(c["status"] == "supported" for c in clean) / len(clean) if clean else 0.0
            return {"claims": clean, "supported_ratio": round(ratio, 3), "evidence": evidence,
                    "warning": "Automated evidence judgments require human review."}
        except Exception as exc:
            return {"claims": [], "supported_ratio": 0.0, "warning": f"Evidence audit unavailable: {type(exc).__name__}"}
