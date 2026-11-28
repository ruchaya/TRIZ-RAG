from __future__ import annotations
import argparse, json
from pathlib import Path
from local_triz.ingest.build_corpus import build
from local_triz.pipeline.solve import solve, write_run
from local_triz.retrieval.hybrid import HybridRetriever

ROOT=Path(__file__).resolve().parents[2]
def benchmark(problem_id: str) -> dict:
    for line in (ROOT/'data/benchmarks/problems_v1.jsonl').read_text(encoding='utf-8').splitlines():
        p=json.loads(line)
        if p['problem_id']==problem_id:return p
    raise SystemExit(f'Unknown benchmark problem: {problem_id}')
def main() -> None:
    p=argparse.ArgumentParser(prog='local-triz'); sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('build')
    s=sub.add_parser('solve'); s.add_argument('--problem-id',default='TC-14'); s.add_argument('--text'); s.add_argument('--top-k',type=int,default=10)
    b=sub.add_parser('batch'); b.add_argument('--top-k',type=int,default=10)
    v=sub.add_parser('validate-citations'); v.add_argument('card')
    a=p.parse_args()
    raw,processed,outputs=ROOT/'data/raw',ROOT/'data/processed',ROOT/'outputs'
    if a.cmd=='build': print(json.dumps(build(raw,processed),ensure_ascii=False,indent=2)); return
    if a.cmd=='validate-citations':
        card=json.loads(Path(a.card).read_text(encoding='utf-8')); bad=[e for e in card['evidence'] if not e['identifier'] or not e['quote']]
        print(json.dumps({'valid':not bad,'invalid_evidence_count':len(bad),'evidence_count':len(card['evidence'])},indent=2)); return
    r=HybridRetriever.load(processed)
    problems=[benchmark(a.problem_id)] if a.cmd=='solve' and not a.text else ([{'problem_id':'EXPLORATORY','original_wording':a.text,'benchmark_inclusion':False}] if a.cmd=='solve' else [json.loads(x) for x in (ROOT/'data/benchmarks/problems_v1.jsonl').read_text(encoding='utf-8').splitlines()])
    for item in problems:
        card,trace=solve(item['problem_id'],item['original_wording'],r,a.top_k); write_run(card,trace,outputs); print(f'Wrote {item["problem_id"]}: {card.evidence_status}, {len(card.evidence)} evidence records')
if __name__=='__main__': main()
