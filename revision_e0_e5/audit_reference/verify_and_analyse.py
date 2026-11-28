from pathlib import Path
import csv,json,hashlib,collections,statistics,math,re
from scipy.stats import binomtest
import tempfile,zipfile
ROOT=Path(__file__).resolve().parents[2]
TMP=tempfile.TemporaryDirectory(); W=Path(TMP.name)
for name,dest in [('E1_Generation_Coordinator_Archive_v2.zip','e1'),('E2_Coordinator_Private_Stage2.zip','e2')]:
 with zipfile.ZipFile(ROOT/'supplement'/name) as z:z.extractall(W/dest)
B=W/'e1'; V=B/'E1E2_run_v2'; S=B/'E1E2_setup/02_FROZEN_INPUTS_TEMPLATES'; K=B/'E1E2_setup/04_COORDINATOR_PRIVATE_DO_NOT_SEND_TO_EVALUATORS'; E=W/'e2'; O=ROOT/'analysis/E1_verified';O.mkdir(exist_ok=True)
R=ROOT/'analysis/inputs/E1_analysis_views_260.csv'; P=ROOT/'analysis/inputs/paired_preferences.csv'; E2=O/'E2_matched_52_both_stages.csv'
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
def write(n,r):
 if not r:return
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def counter(r,k):return dict(collections.Counter(x[k] for x in r))
conf=json.loads((V/'E1_LOCKED_CONFIGURATION.json').read_text()); print('INPUT HASHES',[(k,sha(S/k)==v) for k,v in conf['input_sha256'].items()]);
run=read(V/'E1_Run_Results.csv'); retry=read(V/'recovery/E1_RECOVERY_RUNS.csv'); ret={x['Run_ID']:x for x in retry}; orig={x['Run_ID']:x for x in run}; alloc={x['TC']:x for x in read(K/'E1_PRIVATE_Blinded_Arm_Allocation_26.csv')}; maps=read(K/'E1_PRIVATE_Candidate_ID_Map_260.csv'); gen=read(V/'E1_Generated_Candidates_PRIVATE.csv'); blind=read(V/'E1_Blinded_Candidate_Cards_FOR_Expert_1_Expert_2.csv'); rated=read(R); prefs=read(P); top=read(S/'Frozen4833_Confirmatory_Top10_260.csv'); packet=collections.defaultdict(set)
for x in top:packet[x['problem_id']].add(x['identifier'])
print('COUNTS',len(run),len(retry),len(gen),len(blind),len(rated),len(maps),len(prefs),counter(run,'Status'),counter(gen,'Generation_Basis'));print('RUN ARM STATUS',collections.Counter((x['Arm_Internal'],x['Status']) for x in run)); print('RETRY TCS',sorted({x['TC'] for x in retry}));print('ALLOCATION',collections.Counter(x['Arm_at_X_PRIVATE'] for x in alloc.values()))
rawchecks=[]; rawobjs={}; org_errors=[]; common=collections.defaultdict(list)
for x in run:
 path=B/x['Raw_Response']; d=json.loads(path.read_text()); expected_seq=int(x['Run_Sequence']); prompt=d['prompt']; suffix=conf['triz_treatment_addition' if x['Arm_Internal']=='TRIZ' else 'neutral_treatment_addition']; assert prompt.endswith(suffix); common[x['TC']].append(prompt[:-len(suffix)]); expected=[y['identifier'] for y in sorted([y for y in top if y['problem_id']==x['TC']],key=lambda y:int(y['rank']))]; found=re.findall(r'^\[\d+\] source_id=(.*?) \| type=',prompt,re.M); assert found==expected,(x['TC'],found,expected)
 try: cs=json.loads(d['response_text'])['candidates']; n=len(cs); err=[c['source_id'] for c in cs if c['source_id'] not in packet[x['TC']]|{'NONE'}]
 except Exception:cs=[];n=0;err=[]
 org_errors.extend(err); assert d['run_id']==x['Run_ID'] and d['arm_internal']==x['Arm_Internal'] and d['seed']==int(x['Seed']) and n==int(x['Candidate_Count']); assert int(x['Seed'])==20261123+expected_seq; assert x['Model_File_SHA256']==conf['model_file_sha256']; assert (not err)==(x['Status']!='COMPLETE_WITH_CITATION_ID_ERRORS');
 if x['Run_ID'] in ret:
  y=ret[x['Run_ID']]; rp=B/y['Raw_Response']; rd=json.loads(rp.read_text()); assert sha(path)==y['Original_Raw_SHA256']; assert rd['run_id']==x['Run_ID'] and rd['seed']==20261223+expected_seq; assert rd['user_prompt']==prompt; assert rd['system_prompt']==conf['shared_system_prompt']; assert set(rd['allowed_source_ids'])==packet[x['TC']]; rawobjs[x['Run_ID']]=json.loads(rd['response_text']);
 else:rawobjs[x['Run_ID']]=json.loads(d['response_text'])
 rawchecks.append(dict(Run_ID=x['Run_ID'],TC=x['TC'],arm=x['Arm_Internal'],original_status=x['Status'],original_candidate_count=n,invalid_original_ids=len(err),recovered=x['Run_ID'] in ret,original_raw_sha256=sha(path),final_raw_sha256=sha(B/(ret[x['Run_ID']]['Raw_Response'] if x['Run_ID'] in ret else x['Raw_Response']))))
assert len(common)==26 and all(len(v)==2 and v[0]==v[1] for v in common.values()); print('Identical common prompts: 26/26'); print('ORIGINAL BAD IDS',len(org_errors));write('E1_run_audit_52.csv',rawchecks)
G={x['Candidate_ID']:x for x in gen}; bl={x['Blinded_Candidate_ID']:x for x in blind}; ra={x['ID']:x for x in rated}; assert len(G)==len(bl)==len(ra)==len(maps)==260; assert set(bl)==set(ra)=={x['Blinded_Candidate_ID'] for x in maps}; fields={'Concept':'concept','Physical_Mechanism':'physical_mechanism','Implementation':'implementation','Evidence_Source_ID':'source_id','Evidence_Excerpt':'evidence_excerpt','Assumptions':'assumptions','Critical_Validation':'critical_validation'}; mism=[]; rows=[]
for m in maps:
 id=m['Blinded_Candidate_ID']; g=G[m['Generation_Candidate_ID']]; b=bl[id]; r=ra[id]; arm=m['Arm_Internal_PRIVATE']; assert arm==g['Arm_Internal']==alloc[m['TC']][f"Arm_at_{m['Blind_Set']}_PRIVATE"]; assert g['Run_ID']==m['Run_ID']; assert b['TC']==r['TC']==g['TC']==m['TC']; assert b['Blind_Set']==r['blind_set']==m['Blind_Set']; raw=rawobjs[g['Run_ID']]['candidates'][int(g['Candidate_ID'][-2:])-1];
 for k,v in fields.items():
  if g[k]!=b[k] or g[k]!=str(raw[v]):mism.append((id,k,'raw/gen/blind',g[k][:100],str(raw[v])[:100]))
 for a,c in [('concept','Concept'),('source_id','Evidence_Source_ID'),('excerpt_Expert_2','Evidence_Excerpt'),('excerpt_Expert_1','Evidence_Excerpt')]:
  if r[a]!=b[c]:mism.append((id,a,'ratings vs blind',r[a][:100],b[c][:100]))
 assert g['Evidence_Source_ID'] in packet[g['TC']]|{'NONE'}
 rows.append({**r,'arm':arm,'run_id':g['Run_ID'],'generation_basis':g['Generation_Basis'],'raw_generation_file':g['Raw_Generation_File']})
print('MISMATCH',len(mism),mism[:15]);write('E1_mapping_mismatches.csv',[dict(ID=x[0],field=x[1],comparison=x[2],value1=x[3],value2=x[4]) for x in mism]);
assert not mism, 'Mismatch in final generation, blinded or rated fields'
# verify E2 exact keys
m2={(x['evaluator'],x['case_id']):x for x in read(E/'COORDINATOR_PRIVATE_ID_MAP.csv')}; e2=read(E2); c2=[]
for r in e2:
 for who,col in [('Expert_1','Expert_1_ID'),('Expert_2','Expert_2_ID')]:
  m=m2[who,r[col]]; c2.append(dict(evaluator=who,case_id=r[col],solution_id=r['Solution_ID'],TC_match=m['TC']==r['TC'],solution_match=m['Solution_ID']==r['Solution_ID'],source_match=m['Source_ID']==r['source_identifier'],status_match=m['Original_Evidence_Status']==r['original_evidence_status']))
print('E2 MAP',len(c2),{k:sum(x[k] for x in c2) for k in ['TC_match','solution_match','source_match','status_match']});write('E2_key_validation_104.csv',c2)
assert len(c2)==104 and all(all(x[k] for k in ['TC_match','solution_match','source_match','status_match']) for x in c2)
# compute only after core fields match
write('E1_unblinded_260.csv',rows)
recovered={x['TC'] for x in retry}; pair=[]
for p in prefs:
 tc=p['TC']; a=alloc[tc]; rr={k:a[f'Arm_at_{p[k].upper()}_PRIVATE'] if p[k].upper() in ['X','Y'] else 'TIE' for k in ['Expert_1','Expert_2']}; result=rr['Expert_1'] if rr['Expert_1']==rr['Expert_2'] else 'NONCONSENSUS';pair.append(dict(TC=tc,TRIZ_set='X' if a['Arm_at_X_PRIVATE']=='TRIZ' else 'Y',Expert_1=rr['Expert_1'],Expert_2=rr['Expert_2'],joint=result,contains_recovery=tc in recovered))
write('E1_TC_preferences_unblinded_26.csv',pair)
summary=[]
for label,ss in [('final_recovered_26',pair),('both_original_clean', [x for x in pair if not x['contains_recovery']])]:
 for who in ['joint','Expert_1','Expert_2']:
  c=collections.Counter(x[who] for x in ss); w,l=c['TRIZ'],c['Neutral_RAG'];n=w+l; b=binomtest(w,n) if n else None; ci=b.proportion_ci(method='exact') if b else None;summary.append(dict(subset=label,assessor=who,n_TC=len(ss),TRIZ=w,Neutral_RAG=l,tie=c['TIE'],nonconsensus=c['NONCONSENSUS'],n_decisive=n,TRIZ_win_fraction=w/n if n else '',exact_p=b.pvalue if b else '',exact_CI_low=ci.low if b else '',exact_CI_high=ci.high if b else ''))
print('PREFERENCES',summary);write('E1_preference_summary.csv',summary)
cols=['Technical_Plausibility_1_5','Farm_Feasibility_1_5','Preliminary_Novelty_1_5','Safety_Risk_1_5','Mechanism_Support_0_2','PLF_Transfer_Support_0_2','Mechanism_no_source_index','Mechanism_packet_gated_index','PLF_Transfer_packet_gated_index']; dif=[];sec=[]
for tc in sorted(alloc):
 for col in cols:
  means={a:statistics.mean(int(x[f'{who}_{col}']) for x in rows if x['TC']==tc and x['arm']==a for who in ['Expert_1','Expert_2']) for a in ['TRIZ','Neutral_RAG']};dif.append(dict(TC=tc,contains_recovery=tc in recovered,criterion=col,TRIZ_mean=means['TRIZ'],Neutral_RAG_mean=means['Neutral_RAG'],difference=means['TRIZ']-means['Neutral_RAG']))
for label,ss in [('final_recovered_26',dif),('both_original_clean',[x for x in dif if not x['contains_recovery']])]:
 for col in cols:
  a=[x for x in ss if x['criterion']==col];sec.append(dict(subset=label,criterion=col,n_TC=len(a),TRIZ_mean=statistics.mean(x['TRIZ_mean'] for x in a),Neutral_RAG_mean=statistics.mean(x['Neutral_RAG_mean'] for x in a),mean_difference=statistics.mean(x['difference'] for x in a),n_TRIZ_higher=sum(x['difference']>1e-9 for x in a),n_neutral_higher=sum(x['difference']<-1e-9 for x in a),n_equal=sum(abs(x['difference'])<=1e-9 for x in a)))
write('E1_TC_secondary_234.csv',dif);write('E1_secondary_summary.csv',sec);print('SECONDARY',sec[:9]);print('SOURCE',collections.Counter((x['arm'],x['documentary_disposition']) for x in rows)); print('RUN ARCHIVE HASH',sha(ROOT/'supplement/E1_Generation_Coordinator_Archive_v2.zip'))
