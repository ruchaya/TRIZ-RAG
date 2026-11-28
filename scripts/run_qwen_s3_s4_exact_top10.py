from __future__ import annotations
import argparse, json, os, re, subprocess, time, hashlib
from pathlib import Path
from collections import defaultdict

TRIZ_METHODS = [
    "Ideal Final Result",
    "Contradiction Analysis",
    "Substance-Field Analysis",
    "ARIZ",
    "Laws of Technical Systems Evolution",
]

def load_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def load_packet(path: Path):
    rows=json.loads(path.read_text(encoding="utf-8"))
    by=defaultdict(list)
    for r in rows:
        by[r["tc"]].append(r)
    for tc in by:
        by[tc]=sorted(by[tc], key=lambda x:int(x["rank"]))
        if len(by[tc]) != 10:
            raise ValueError(f"{tc}: expected exactly 10 evidence records, got {len(by[tc])}")
    if len(by) != 26:
        raise ValueError(f"Expected 26 TC packets, got {len(by)}")
    return by

def packet_text(rows):
    return "\n\n".join(
        f'[{r["rank"]}] [{r["identifier"]}] ({r["type"]}) {r["title"]}\n{r["evidence_span"]}'
        for r in rows
    )

def packet_hash(rows):
    s=json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",",":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def build_body(system: str, tc: str, problem: str, rows):
    packet=packet_text(rows)
    common = f"""You are solving a Precision Livestock Farming engineering contradiction.
Problem ID: {tc}
Technical contradiction: {problem}

Use ONLY the ten retrieved evidence records below as documentary evidence. You may make engineering inferences, but you must label them as inference and never imply that a source directly reports a mechanism unless the supplied fragment states it. Never invent identifiers, titles, quotations, or source content.

ARCHIVED TOP-10 EVIDENCE PACKET:
{packet}
"""
    if system == "S3":
        task = """
TASK — S3 Local LLM + evidence:
Generate exactly five distinct, technically plausible engineering solution concepts for the contradiction. Do not use or name TRIZ methods as a reasoning scaffold. Each concept should be implementation-oriented and grounded where possible in the supplied evidence packet.

Return ONLY a valid JSON array of exactly five objects with these keys:
solution_id, mechanism, implementation, cited_identifiers, evidence_status, engineering_inference, validation_test.
- solution_id must be 1..5.
- cited_identifiers must be a JSON array containing only identifiers present in the packet; it may be empty when no record supports the concept.
- evidence_status must be one of: directly_supported, partially_supported, unsupported_by_packet.
- engineering_inference must explicitly distinguish the proposed adaptation from what the cited fragment states.
"""
    elif system == "S4":
        task = """
TASK — S4 Local TRIZ-RAG + Local LLM:
Generate exactly five distinct solution concepts, one for each TRIZ method in this fixed order:
1. Ideal Final Result
2. Contradiction Analysis
3. Substance-Field Analysis
4. ARIZ
5. Laws of Technical Systems Evolution

For each concept, use the named method explicitly and adapt only mechanisms that are compatible with the supplied evidence packet. The TRIZ method may guide engineering inference, but it must not be presented as source evidence.

Return ONLY a valid JSON array of exactly five objects with these keys:
solution_id, triz_method, triz_reasoning, mechanism, implementation, cited_identifiers, evidence_status, engineering_inference, validation_test.
- solution_id must be 1..5.
- triz_method must exactly match the corresponding method name above.
- cited_identifiers must contain only identifiers present in the packet; it may be empty.
- evidence_status must be one of: directly_supported, partially_supported, unsupported_by_packet.
- engineering_inference must explicitly separate the proposed synthesis from the source evidence.
"""
    else:
        raise ValueError(system)
    return common + task

def extract_json_array(raw: str):
    raw=raw.strip()
    # Remove fenced wrappers first.
    raw=re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw=re.sub(r"\s*```$", "", raw)
    # Direct parse.
    try:
        obj=json.loads(raw)
        if isinstance(obj,list): return obj
    except Exception:
        pass
    # Best-effort extraction of first balanced array.
    start=raw.find("[")
    if start < 0: return None
    depth=0; in_str=False; esc=False
    for i,ch in enumerate(raw[start:], start=start):
        if in_str:
            if esc: esc=False
            elif ch=="\\": esc=True
            elif ch=='"': in_str=False
        else:
            if ch=='"': in_str=True
            elif ch=='[': depth+=1
            elif ch==']':
                depth-=1
                if depth==0:
                    frag=raw[start:i+1]
                    try:
                        obj=json.loads(frag)
                        return obj if isinstance(obj,list) else None
                    except Exception:
                        return None
    return None

def run_one(args, system, tc, problem, rows, replicate):
    body=build_body(system,tc,problem,rows)
    prompt=(
        "<|im_start|>system\n"
        "You are a cautious engineering assistant. Follow the output schema exactly. Do not invent citations."
        "<|im_end|>\n<|im_start|>user\n" + body +
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    seed=args.seed_base + replicate - 1
    cmd=[
        str(args.llama_bin), "-m", str(args.model),
        "-n", str(args.max_tokens),
        "-s", str(seed),
        "--temp", str(args.temperature),
        "--top-p", str(args.top_p),
        "-c", str(args.context),
        "-t", str(args.threads),
    ]
    if args.gpu_layers is not None:
        cmd += ["-ngl", str(args.gpu_layers)]
    cmd += [prompt]
    t0=time.monotonic()
    p=subprocess.run(cmd,capture_output=True,text=True)
    elapsed=time.monotonic()-t0
    stdout=p.stdout
    raw=stdout.split("<|im_start|>assistant\n",1)[-1]
    for marker in ["main: decoded", "llama_perf_context_print:", "\n> "]:
        raw=raw.split(marker,1)[0]
    raw=raw.strip()
    parsed=extract_json_array(raw)
    valid = isinstance(parsed,list) and len(parsed)==5
    allowed={r['identifier'] for r in rows}
    citation_errors=[]
    if valid:
        for idx,obj in enumerate(parsed,1):
            ids=obj.get("cited_identifiers",[]) if isinstance(obj,dict) else []
            if not isinstance(ids,list):
                citation_errors.append(f"solution {idx}: cited_identifiers not list")
            else:
                bad=[x for x in ids if x not in allowed]
                if bad: citation_errors.append(f"solution {idx}: invented identifiers {bad}")
    return {
        "tc":tc,"system":system,"replicate_label":replicate,"llama_seed":seed,
        "model":args.model.name,"runtime":"llama.cpp CPU-only","gpu_layers":args.gpu_layers,
        "packet_sha256":packet_hash(rows),"evidence_records":len(rows),
        "prompt":body,"raw_output":raw,"parsed_solutions":parsed,
        "json_valid_five":valid,"citation_guard_errors":citation_errors,
        "returncode":p.returncode,"elapsed_seconds":round(elapsed,3),"stderr_tail":p.stderr[-2000:],
        "command":cmd[:-1] + ["<PROMPT_OMITTED_FROM_COMMAND_LOG>"],
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--llama-bin", type=Path, required=True)
    ap.add_argument("--packet", type=Path, default=Path("S2_archived_top10_evidence_packet.json"))
    ap.add_argument("--problems", type=Path, default=Path("problems_v1.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--systems", nargs="+", default=["S3","S4"], choices=["S3","S4"])
    ap.add_argument("--replicates", nargs="+", type=int, default=[1,2,3])
    ap.add_argument("--seed-base", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=max(1,(os.cpu_count() or 4)//2))
    ap.add_argument("--gpu-layers", type=int, default=0)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    packets=load_packet(args.packet)
    probs={x["problem_id"]:x["cleaned_wording"] for x in load_jsonl(args.problems)}
    if set(probs)!=set(packets):
        raise RuntimeError(f"Problem IDs differ. problems-only={set(probs)-set(packets)} packet-only={set(packets)-set(probs)}")
    total=len(probs)*len(args.systems)*len(args.replicates)
    done=0
    for system in args.systems:
        for tc in sorted(probs):
            for rep in args.replicates:
                out=args.out/f"{system}_{tc}_rep{rep}.json"
                if out.exists():
                    done+=1; print(f"SKIP {done}/{total} {out.name}",flush=True); continue
                r=run_one(args,system,tc,probs[tc],packets[tc],rep)
                out.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
                done+=1
                print(f"{done}/{total} {system} {tc} rep={rep} {r['elapsed_seconds']}s rc={r['returncode']} json5={r['json_valid_five']} cite_errs={len(r['citation_guard_errors'])}",flush=True)

if __name__ == "__main__": main()
