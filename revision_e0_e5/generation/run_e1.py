import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from llama_cpp import Llama

ROOT = Path(os.environ.get("TRIZ_E1_WORKDIR", Path(__file__).resolve().parent)).resolve()
SETUP = ROOT / "E1E2_setup" / "02_FROZEN_INPUTS_TEMPLATES"
PRIVATE = ROOT / "E1E2_setup" / "04_COORDINATOR_PRIVATE_DO_NOT_SEND_TO_EVALUATORS"
OUT = ROOT / "E1E2_run_v2"
RAW = OUT / "raw"
OUT.mkdir(exist_ok=True)
RAW.mkdir(exist_ok=True)
MODEL = ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"

MODEL_REPO_COMMIT = "7dabda4d13d513e3e842b20f0d435c732f172cbe"
PARAMS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 3000,
    "context": 8192,
    "threads": 4,
    "gpu_layers": 0,
    "retry_policy": "No retries or repairs; preserve failed/invalid calls as failures",
    "seed_rule": "20261123 + preregistered Run_Sequence",
}

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

benchmark_path = SETUP / "Frozen26_Benchmark.csv"
evidence_path = SETUP / "Frozen4833_Confirmatory_Top10_260.csv"
run_path = SETUP / "E1_Run_Order_52.csv"
ratings_path = SETUP / "E1_Blinded_Expert_Candidate_Ratings_BLANK_520.csv"
mapping_path = PRIVATE / "E1_PRIVATE_Candidate_ID_Map_260.csv"

benchmark = rows(benchmark_path)
evidence = rows(evidence_path)
run_order = sorted(rows(run_path), key=lambda r: int(r["Run_Sequence"]))
blind_map = {(r["Run_ID"], int(r["Generation_Candidate_ID"].rsplit("C", 1)[1])): r["Blinded_Candidate_ID"] for r in rows(mapping_path)}

assert len(benchmark) == 26 and len(evidence) == 260 and len(run_order) == 52
assert len({r["problem_id"] for r in benchmark}) == 26
for tc in [r["problem_id"] for r in benchmark]:
    subset = [r for r in evidence if r["problem_id"] == tc]
    assert len(subset) == 10 and sorted(int(r["rank"]) for r in subset) == list(range(1, 11))

schema = {
    "type": "object",
    "properties": {
        "private_rationale": {"type": "string"},
        "candidates": {
            "type": "array", "minItems": 5, "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "concept": {"type": "string"},
                    "physical_mechanism": {"type": "string"},
                    "implementation": {"type": "string"},
                    "source_id": {"type": "string"},
                    "evidence_excerpt": {"type": "string"},
                    "assumptions": {"type": "string"},
                    "critical_validation": {"type": "string"}
                },
                "required": ["concept", "physical_mechanism", "implementation", "source_id", "evidence_excerpt", "assumptions", "critical_validation"],
                "additionalProperties": False
            }
        }
    },
    "required": ["private_rationale", "candidates"],
    "additionalProperties": False
}

common_system = (
    "You are an engineering design assistant working on precision livestock farming. "
    "Use only the supplied problem and evidence packet. Do not browse or add outside facts. "
    "Return exactly five distinct, physically plausible concepts in the required JSON schema. "
    "Each concept must have a different operative physical mechanism, not merely a different name. "
    "Cite only exact source identifiers from the packet. Copy a short exact supporting excerpt when it directly supports the proposed mechanism. "
    "If no excerpt directly supports it, use source_id='NONE' and say in evidence_excerpt that the proposal is an engineering inference without direct support in the packet. "
    "Do not claim a source supports an inference. State assumptions and one critical validation step. "
    "Keep each field concise and actionable. The private_rationale field is a short method-fidelity note, not hidden chain-of-thought; do not include it in candidate cards."
)

TRIZ_ADD = (
    "\n\nTRIZ condition: First identify the improving and worsening parameter and formulate the technical contradiction. "
    "Use a suitable inventive principle or principles to guide each mechanism-distinct candidate, and briefly state in private_rationale which principles/process steps were applied. "
    "The public candidate fields must remain in the shared neutral schema. Avoid assigning a principle label as a substitute for a physical mechanism."
)
NEUTRAL_ADD = (
    "\n\nEngineering condition: Analyze the system constraints, causal mechanism, available resources, and deployment trade-offs. "
    "Generate mechanism-distinct concepts from this engineering analysis and briefly summarize that basis in private_rationale. "
    "Do not use a named problem-solving framework or principle taxonomy."
)

def packet_text(problem, ev_rows):
    lines = [f"Problem ID: {problem['problem_id']}", f"Technical trade-off: {problem['problem_statement']}", "", "Frozen evidence packet (rank order, unchanged):"]
    for r in sorted(ev_rows, key=lambda x: int(x["rank"])):
        lines.append(f"[{r['rank']}] source_id={r['identifier']} | type={r['document_type']} | title={r['title']} | year={r['year']}")
        lines.append(f"Evidence excerpt: {r['evidence_span']}")
    lines += ["", "Return one JSON object with private_rationale and exactly five candidates."]
    return "\n".join(lines)

model_sha = sha(MODEL)
config_path = OUT / "E1_LOCKED_CONFIGURATION.json"
prompt_lock = {
    "study": "E1 prospective TRIZ vs neutral engineering-RAG generation comparison",
    "date_utc": datetime.now(timezone.utc).isoformat(),
    "model_repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
    "model_repo_commit": MODEL_REPO_COMMIT,
    "model_file": str(MODEL.relative_to(ROOT)),
    "model_file_sha256": model_sha,
    "runtime": "llama-cpp-python 0.3.38; CPU only; llama.cpp backend",
    "shared_system_prompt": common_system,
    "triz_treatment_addition": TRIZ_ADD,
    "neutral_treatment_addition": NEUTRAL_ADD,
    "parameters": PARAMS,
    "input_sha256": {
        "Frozen26_Benchmark.csv": sha(benchmark_path),
        "Frozen4833_Confirmatory_Top10_260.csv": sha(evidence_path),
        "E1_Run_Order_52.csv": sha(run_path),
    },
    "design_note": "Version 2 corrects the llama-cpp-python response_format argument after the excluded technical pilot showed that the v1 wrapper did not activate JSON-schema constraints. Scientific prompts, model, packets, run order, sampling settings, and seeds are unchanged. Output cap is 3000 tokens per run; equal across arms. No retry or repair in v2.",
    "version": "E1 v2 confirmatory run",
}
config_path.write_text(json.dumps(prompt_lock, ensure_ascii=False, indent=2), encoding="utf-8")

llm = Llama(model_path=str(MODEL), n_ctx=PARAMS["context"], n_threads=PARAMS["threads"], n_gpu_layers=0, verbose=False)

run_records = []
candidate_records = []
blind_cards = []

for run in run_order:
    tc = run["TC"]
    arm = run["Arm_Internal"]
    problem = next(r for r in benchmark if r["problem_id"] == tc)
    ev_rows = [r for r in evidence if r["problem_id"] == tc]
    user_prompt = packet_text(problem, ev_rows) + (TRIZ_ADD if arm == "TRIZ" else NEUTRAL_ADD)
    seed = 20261123 + int(run["Run_Sequence"])
    raw_path = RAW / f"{int(run['Run_Sequence']):02d}_{run['Run_ID']}.json"
    start = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    error = ""
    response = None
    content = ""
    parsed = None
    if raw_path.exists():
        raw_obj = json.loads(raw_path.read_text(encoding="utf-8"))
        response = raw_obj.get("response")
        content = raw_obj.get("response_text", "")
        error = raw_obj.get("error", "")
        start = raw_obj.get("started_utc", start)
        elapsed = raw_obj.get("elapsed_seconds", 0)
        finish_reason = raw_obj.get("finish_reason", "")
        usage = raw_obj.get("usage", {})
        if not error:
            try:
                parsed = json.loads(content)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
    else:
        try:
            response = llm.create_chat_completion(
                messages=[{"role": "system", "content": common_system}, {"role": "user", "content": user_prompt}],
                temperature=PARAMS["temperature"], top_p=PARAMS["top_p"], max_tokens=PARAMS["max_tokens"], seed=seed,
                response_format={"type": "json_object", "schema": schema},
            )
            content = response["choices"][0]["message"]["content"] or ""
            parsed = json.loads(content)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        elapsed = round(time.monotonic() - t0, 3)
        finish_reason = response["choices"][0].get("finish_reason", "") if response else ""
        usage = response.get("usage", {}) if response else {}
        raw_obj = {
            "run_sequence": int(run["Run_Sequence"]), "run_id": run["Run_ID"], "tc": tc, "arm_internal": arm,
            "seed": seed, "started_utc": start, "elapsed_seconds": elapsed, "finish_reason": finish_reason,
            "usage": usage, "error": error, "prompt": user_prompt, "response_text": content,
            "response": response,
        }
        raw_path.write_text(json.dumps(raw_obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    valid = not error and isinstance(parsed, dict) and isinstance(parsed.get("candidates"), list) and len(parsed["candidates"]) == 5
    allowed = {r["identifier"] for r in ev_rows}
    invented = []
    if valid:
        for i, c in enumerate(parsed["candidates"], 1):
            sid = c.get("source_id", "")
            if sid not in allowed and sid not in ("NONE", ""):
                invented.append(f"candidate {i}: {sid}")
        for i, c in enumerate(parsed["candidates"], 1):
            cid = f"{run['Run_ID']}_C{i:02d}"
            record = {
                "Run_ID": run["Run_ID"], "TC": tc, "Arm_Internal": arm, "Candidate_ID": cid,
                "Concept": c["concept"], "Physical_Mechanism": c["physical_mechanism"],
                "Implementation": c["implementation"], "Evidence_Source_ID": c["source_id"],
                "Evidence_Excerpt": c["evidence_excerpt"], "Assumptions": c["assumptions"],
                "Critical_Validation": c["critical_validation"],
                "Process_Fidelity_Private": parsed.get("private_rationale", ""),
                "Raw_Generation_File": str(raw_path.relative_to(ROOT)), "Generation_Status": "COMPLETE",
                "Citation_ID_Check": "PASS" if c["source_id"] in allowed or c["source_id"] in ("NONE", "") else "FAIL",
            }
            candidate_records.append(record)
            maprow = next((bid for (rid, slot), bid in blind_map.items() if rid == run["Run_ID"] and slot == i), None)
            if maprow:
                blind_cards.append({
                    "Blinded_Candidate_ID": maprow, "TC": tc, "Concept": c["concept"],
                    "Physical_Mechanism": c["physical_mechanism"], "Implementation": c["implementation"],
                    "Evidence_Source_ID": c["source_id"], "Evidence_Excerpt": c["evidence_excerpt"],
                    "Assumptions": c["assumptions"], "Critical_Validation": c["critical_validation"],
                    "Status": "READY_FOR_BLINDED_RATING",
                })
    status = "COMPLETE" if valid and not invented else ("COMPLETE_WITH_CITATION_ID_ERRORS" if valid else "FAILED_NO_RETRY")
    run_records.append({
        "Run_Sequence": run["Run_Sequence"], "Run_ID": run["Run_ID"], "TC": tc, "Arm_Internal": arm,
        "Seed": seed, "Model_Repo_Commit": MODEL_REPO_COMMIT, "Model_File_SHA256": model_sha,
        "Temperature": PARAMS["temperature"], "Top_P": PARAMS["top_p"], "Context": PARAMS["context"],
        "Max_Tokens": PARAMS["max_tokens"], "Threads": PARAMS["threads"], "GPU_Layers": 0,
        "Finish_Reason": finish_reason, "Prompt_Tokens": usage.get("prompt_tokens", ""),
        "Completion_Tokens": usage.get("completion_tokens", ""), "Elapsed_Seconds": elapsed,
        "Candidate_Count": len(parsed.get("candidates", [])) if isinstance(parsed, dict) else 0,
        "Citation_ID_Errors": " | ".join(invented), "Status": status, "Error": error,
        "Raw_Response": str(raw_path.relative_to(ROOT)),
    })
    with open(OUT / "E1_Run_Results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(run_records[0])); w.writeheader(); w.writerows(run_records)
    if candidate_records:
        with open(OUT / "E1_Generated_Candidates_PRIVATE.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(candidate_records[0])); w.writeheader(); w.writerows(candidate_records)
    if blind_cards:
        with open(OUT / "E1_Blinded_Candidate_Cards_FOR_Expert_1_Expert_2.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(blind_cards[0])); w.writeheader(); w.writerows(blind_cards)
    print(json.dumps({"sequence": run["Run_Sequence"], "run_id": run["Run_ID"], "status": status, "candidates": len(parsed.get("candidates", [])) if isinstance(parsed, dict) else 0, "elapsed_seconds": elapsed, "citation_errors": invented, "error": error}, ensure_ascii=False), flush=True)

manifest = {
    "study": "E1 prospective generation stage",
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "model_repo_commit": MODEL_REPO_COMMIT,
    "model_file_sha256": model_sha,
    "runtime": "llama-cpp-python 0.3.38; CPU-only",
    "python": sys.version,
    "platform": platform.platform(),
    "configuration_file": str(config_path.relative_to(ROOT)),
    "runs_total": len(run_records),
    "runs_complete": sum(r["Status"] == "COMPLETE" for r in run_records),
    "runs_complete_with_citation_errors": sum(r["Status"] == "COMPLETE_WITH_CITATION_ID_ERRORS" for r in run_records),
    "runs_failed": sum(r["Status"] == "FAILED_NO_RETRY" for r in run_records),
    "candidate_records": len(candidate_records),
    "blinded_cards": len(blind_cards),
    "evaluators_designated_by_user": ["Expert_1", "Expert_2"],
    "optional_historical_E2": "NOT_RUN; requires Andrea's explicit decision per protocol",
    "status": "COMPLETE" if len(run_records) == 52 and all(r["Status"] == "COMPLETE" for r in run_records) else "PARTIAL_OR_ERRORS",
}
(OUT / "E1_RUN_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print("FINAL " + json.dumps(manifest, ensure_ascii=False), flush=True)
