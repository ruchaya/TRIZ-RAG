import csv, hashlib, json, time, os
from datetime import datetime, timezone
from pathlib import Path
from llama_cpp import Llama

ROOT=Path(os.environ.get("TRIZ_E1_WORKDIR", Path(__file__).resolve().parent)).resolve()
OUT=ROOT/'E1E2_run_v2'
SETUP=ROOT/'E1E2_setup'/'02_FROZEN_INPUTS_TEMPLATES'
MODEL=ROOT/'models'/'qwen2.5-3b-instruct-q4_k_m.gguf'
REC=OUT/'recovery'
RAW=REC/'raw'
RAW.mkdir(parents=True,exist_ok=True)

def readcsv(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def writecsv(p,rs):
    p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)

config=json.loads((OUT/'E1_LOCKED_CONFIGURATION.json').read_text(encoding='utf-8'))
results=readcsv(OUT/'E1_Run_Results.csv')
targets=[r for r in results if r['Status']!='COMPLETE']
benchmark=readcsv(SETUP/'Frozen26_Benchmark.csv')
evidence=readcsv(SETUP/'Frozen4833_Confirmatory_Top10_260.csv')
assert len(targets)==7

llm=Llama(model_path=str(MODEL),n_ctx=8192,n_threads=4,n_gpu_layers=0,verbose=False)
run_rows=[]
candidate_rows=[]
for original in targets:
    seq=int(original['Run_Sequence']); run_id=original['Run_ID']; tc=original['TC']; arm=original['Arm_Internal']
    original_raw=OUT/'raw'/f'{seq:02d}_{run_id}.json'
    orig=json.loads(original_raw.read_text(encoding='utf-8'))
    user_prompt=orig['prompt']
    allowed=sorted({r['identifier'] for r in evidence if r['problem_id']==tc})
    schema={
      'type':'object',
      'properties':{
        'private_rationale':{'type':'string'},
        'candidates':{'type':'array','minItems':5,'maxItems':5,'items':{
          'type':'object','properties':{
            'concept':{'type':'string'},'physical_mechanism':{'type':'string'},'implementation':{'type':'string'},
            'source_id':{'type':'string','enum':allowed+['NONE']},'evidence_excerpt':{'type':'string'},
            'assumptions':{'type':'string'},'critical_validation':{'type':'string'}
          },'required':['concept','physical_mechanism','implementation','source_id','evidence_excerpt','assumptions','critical_validation'],
          'additionalProperties':False
        }}
      },'required':['private_rationale','candidates'],'additionalProperties':False
    }
    seed=20261223+seq
    start=datetime.now(timezone.utc).isoformat();t0=time.monotonic();response=None;content='';parsed=None;error=''
    try:
        response=llm.create_chat_completion(
          messages=[{'role':'system','content':config['shared_system_prompt']},{'role':'user','content':user_prompt}],
          temperature=0.7,top_p=0.9,max_tokens=3000,seed=seed,
          response_format={'type':'json_object','schema':schema}
        )
        content=response['choices'][0]['message']['content'] or ''
        parsed=json.loads(content)
    except Exception as e:
        error=f'{type(e).__name__}: {e}'
    elapsed=round(time.monotonic()-t0,3)
    finish=response['choices'][0].get('finish_reason','') if response else ''
    usage=response.get('usage',{}) if response else {}
    raw_path=RAW/f'{seq:02d}_{run_id}_RETRY.json'
    raw_obj={'retry_of_sequence':seq,'run_id':run_id,'tc':tc,'arm_internal':arm,'seed':seed,'started_utc':start,
      'elapsed_seconds':elapsed,'finish_reason':finish,'usage':usage,'error':error,'user_prompt':user_prompt,
      'system_prompt':config['shared_system_prompt'],'allowed_source_ids':allowed,'response_text':content,'response':response}
    raw_path.write_text(json.dumps(raw_obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    valid=not error and isinstance(parsed,dict) and isinstance(parsed.get('candidates'),list) and len(parsed['candidates'])==5
    bad=[]
    if valid:
        for i,c in enumerate(parsed['candidates'],1):
            if c.get('source_id') not in allowed+['NONE']:
                bad.append(f"candidate {i}: {c.get('source_id')}")
        for i,c in enumerate(parsed['candidates'],1):
            candidate_rows.append({
              'Run_Sequence':seq,'Run_ID':run_id,'TC':tc,'Arm_Internal':arm,'Candidate_ID':f'{run_id}_C{i:02d}',
              'Concept':c['concept'],'Physical_Mechanism':c['physical_mechanism'],'Implementation':c['implementation'],
              'Evidence_Source_ID':c['source_id'],'Evidence_Excerpt':c['evidence_excerpt'],'Assumptions':c['assumptions'],
              'Critical_Validation':c['critical_validation'],'Process_Fidelity_Private':parsed.get('private_rationale',''),
              'Recovery_Seed':seed,'Recovery_Raw_File':str(raw_path.relative_to(ROOT)),
              'Citation_ID_Check':'PASS' if c['source_id'] in allowed+['NONE'] else 'FAIL'
            })
    status='RECOVERED' if valid and not bad else ('RECOVERED_WITH_ID_ERROR' if valid else 'RETRY_FAILED')
    run_rows.append({'Original_Run_Sequence':seq,'Run_ID':run_id,'TC':tc,'Arm_Internal':arm,'Original_Status':original['Status'],
      'Retry_Seed':seed,'Temperature':0.7,'Top_P':0.9,'Max_Tokens':3000,'Context':8192,'Threads':4,
      'Finish_Reason':finish,'Prompt_Tokens':usage.get('prompt_tokens',''),'Completion_Tokens':usage.get('completion_tokens',''),
      'Elapsed_Seconds':elapsed,'Candidate_Count':len(parsed.get('candidates',[])) if isinstance(parsed,dict) else 0,
      'Invalid_Source_IDs':' | '.join(bad),'Status':status,'Error':error,'Raw_Response':str(raw_path.relative_to(ROOT)),
      'Original_Raw_SHA256':sha(original_raw)})
    writecsv(REC/'E1_RECOVERY_RUNS.csv',run_rows)
    if candidate_rows: writecsv(REC/'E1_Recovery_Candidates_PRIVATE.csv',candidate_rows)
    print(json.dumps({'seq':seq,'run_id':run_id,'status':status,'n':len(parsed.get('candidates',[])) if isinstance(parsed,dict) else 0,'bad':bad,'error':error}),flush=True)

manifest={'type':'post-hoc recovery; not part of original confirmatory run','created_utc':datetime.now(timezone.utc).isoformat(),
 'targets':len(targets),'recovered':sum(r['Status']=='RECOVERED' for r in run_rows),
 'recovered_with_id_error':sum(r['Status']=='RECOVERED_WITH_ID_ERROR' for r in run_rows),
 'retry_failed':sum(r['Status']=='RETRY_FAILED' for r in run_rows),'recovery_candidate_rows':len(candidate_rows),
 'seed_rule':'20261223 + original randomized run sequence','same_model_sha256':config['model_file_sha256'],
 'constraint':'For each target problem, source_id was schema-constrained to the 10 frozen source IDs plus NONE. One recovery attempt per target; no second retry.',
 'original_clean_runs_modified':0}
(REC/'E1_RECOVERY_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('FINAL '+json.dumps(manifest,ensure_ascii=False),flush=True)
