from pathlib import Path
import csv, collections as C, re, statistics as S, zipfile, io, hashlib, json, sys
P=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data'); O=Path(__file__).parent
N=['E1_Candidate_Ratings_Expert_12.csv','E1_Candidate_Ratings_Expert_2(1).csv','E1_Paired_Set_Preference_Expert_12.csv','E1_Paired_Set_Preference_Expert_2(1).csv','E2_STAGE1_BLINDED_RATINGS_Expert_1(1).csv','E2_STAGE1_BLINDED_RATINGS_Expert_2(1).csv']
def read(n):
 with (P/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,rows):
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  if not rows:return
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def inner(s):return next(csv.reader([s]))
def outer(n):
 with (P/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f,delimiter=';'))
oldb={r['Blinded_Candidate_ID']:r for r in read('E1_Candidate_Ratings_Expert_2.csv')}; olda={r['Blinded_Candidate_ID']:r for r in read('E1E2_Ratings_Audit_2026-11-25/E1_Expert_1_reparsed_no_imputation.csv')}
log=[]
def parse_candidates(n):
 r=outer(n);h=inner(r[0][0]);assert len(h)==18; out=[]
 for pos,row in enumerate(r[1:],2):
  v=inner(row[0]); assert len(v)>=12; id=v[1]; ref=oldb[id]; t=';'.join(row[1:]).rstrip(';'); d=dict(zip(h,v+['']*(18-len(v))));
  if len(v)<17:
   m=list(re.finditer(r',([012]),([012]),',t));assert len(m)==1,(id,t);m=m[0];d[h[14]],d[h[15]]=m.group(1,2)
   prefix=t[:m.start()].removesuffix('"'); rest=t[m.end():];
   if len(v)==14:
    d[h[13]]=v[13]+';'+prefix
   elif len(v)==12:
    marker=',NONE,';assert marker in prefix; note,ex=prefix.split(marker,1);d[h[11]]=v[11]+';'+note;d[h[12]]='NONE';d[h[13]]=ex.strip('"')
   else:raise ValueError((id,len(v)))
   # Preserve recovered excerpt only when exact match to prior source; internal quote escaping may be affected by outer CSV.
   d[h[16]]=rest
   action='RECOVERED_EXPLICIT_SCORE_PAIR_FROM_OUTER_TAIL'
  else:
   action='INNER_NUMERIC_FIELDS_INTACT'
   if t:d[h[16]]+=';'+t;action+=';NOTE_TAIL_PRESENT'
  assert all(d[k]==ref[k] for k in h[1:7]),id
  assert d[h[12]]==ref[h[12]],(id,d[h[12]],ref[h[12]])
  if d[h[13]]!=ref[h[13]]:
   log.append(dict(file=n,row=pos,ID=id,action='EXCERPT_RECONSTRUCTION_DIFFERS_FROM_PRIOR',inner_fields=len(v),mechanism=d[h[14]],transfer=d[h[15]],raw_tail=t))
  if len(v)<17 or t:log.append(dict(file=n,row=pos,ID=id,action=action,inner_fields=len(v),mechanism=d[h[14]],transfer=d[h[15]],raw_tail=t))
  assert all(d[k] in [str(x) for x in range(1,6)] for k in h[7:11]),id
  assert all(d[k] in ['0','1','2'] for k in h[14:16]),id
  out.append(d)
 assert len(out)==len({x[h[1]] for x in out})==260
 return out
A=parse_candidates(N[0]);B=parse_candidates(N[1]);write('CSV_recovery_log.csv',log)
def pref(n):
 r=outer(n);h=inner(r[0][0]);out=[]
 for row in r[1:]:
  v=inner(row[0]);assert len(v)>=8;d=dict(zip(h,v+['']*(9-len(v))));d[h[4]]=d[h[4]].lower();assert d[h[4]] in ('x','tie','y');assert all(d[k] in '12345' and d[k] for k in h[5:7]);out.append(d)
 assert len(out)==len({x['TC'] for x in out})==26;return out
pa=pref(N[2]);pb=pref(N[3]);a2=read(N[4]);rr=outer(N[5]); hh=inner(rr[0][0]); b2=[dict(zip(hh,inner(';'.join(r).rstrip(';')))) for r in rr[1:]];key=lambda r:(r['TC'],r['concept'],r['technical_implementation']);idk=lambda r:r['Blinded_Candidate_ID'];
def match(a,b,key,n):
 ad={key(x):x for x in a};bd={key(x):x for x in b};assert len(ad)==len(bd)==n and ad.keys()==bd.keys();return [(ad[k],bd[k]) for k in sorted(ad)]
e1=match(A,B,idk,260);e2=match(a2,b2,key,52);pr=match(pa,pb,lambda r:r['TC'],26)
assert all(x['problem_statement']==y['problem_statement'] for x,y in e2)
assert all(x['TC']+'_'+x['Blind_Set'] in x['Blinded_Candidate_ID'] for x,y in e1)
assert all(C.Counter(x['TC']+'_'+x['Blind_Set'] for x,y in e1)[k]==5 for k in {x['TC']+'_'+x['Blind_Set'] for x,y in e1})
def stat(p,labels,weighted):
 n=len(p);a=C.Counter(x for x,y in p);b=C.Counter(y for x,y in p);m=C.Counter(p);dist=lambda x,y:(labels.index(x)-labels.index(y))**2 if weighted else int(x!=y);obs=sum(m[x,y]*dist(x,y) for x in labels for y in labels)/n;exp=sum(a[x]*b[y]*dist(x,y) for x in labels for y in labels)/n**2;return dict(n=n,exact_agreement=sum(x==y for x,y in p)/n,kappa=1-obs/exp if exp else None)
rows=[];ks1=[k for k in A[0] if k.endswith(('_1_5','_0_2'))];ks2=[k for k in a2[0] if k.endswith('_1_5')]
for stage,pp,ks in [('E1',e1,ks1),('E2 Stage1',e2,ks2)]:
 for k in ks:
  pairs=[(int(x[k]),int(y[k])) for x,y in pp]; labels=list(range(3)) if k.endswith('_0_2') else list(range(1,6));assert all(x in labels and y in labels for x,y in pairs);rows.append(dict(stage=stage,criterion=k,**stat(pairs,labels,True),mean_Expert_1=S.mean(x for x,y in pairs),mean_Expert_2=S.mean(y for x,y in pairs)))
write('criterion_agreement.csv',rows)
pairs=[(x['Preference_X_Tie_Y'],y['Preference_X_Tie_Y']) for x,y in pr];ps=stat(pairs,['x','tie','y'],False);print('PREF',ps,C.Counter(pairs));write('paired_preferences.csv',[dict(TC=x['TC'],Expert_1=x['Preference_X_Tie_Y'],Expert_2=y['Preference_X_Tie_Y'],Expert_1_diversity_X=x['Mechanism_Diversity_X'],Expert_1_diversity_Y=x['Mechanism_Diversity_Y'],Expert_2_diversity_X=y['Mechanism_Diversity_X'],Expert_2_diversity_Y=y['Mechanism_Diversity_Y']) for x,y in pr]);
write('matched_E1_260.csv',[dict(ID=idk(x),TC=x['TC'],blind_set=x['Blind_Set'],concept=x['Concept'],**{f'Expert_1_{k}':x[k] for k in ks1},**{f'Expert_2_{k}':y[k] for k in ks1},source_id=x['Evidence_Source_ID_STAGE2'],excerpt_Expert_1=x['Evidence_Excerpt_STAGE2'],excerpt_Expert_2=y['Evidence_Excerpt_STAGE2']) for x,y in e1]);write('matched_E2_52.csv',[dict(TC=x['TC'],concept=x['concept'],implementation=x['technical_implementation'],Expert_1_ID=x['case_id'],Expert_2_ID=y['case_id'],**{f'Expert_1_{k}':x[k] for k in ks2},**{f'Expert_2_{k}':y[k] for k in ks2}) for x,y in e2]);
# Revisions relative to first versions: scores only; old A Stage 2 compared only when populated.
rev=[]
for who,new,old in [('Expert_1',A,olda),('Expert_2',B,oldb)]:
 for r in new:
  for k in ks1:
   before=old[idk(r)][k];after=r[k]
   if before!=after:rev.append(dict(evaluator=who,ID=idk(r),criterion=k,old=before,new=after,change='FILL' if not before else 'SCORE_CHANGED'))
write('score_changes_vs_prior.csv',rev)
print('CHANGES',C.Counter((x['evaluator'],x['criterion'],x['change']) for x in rev))
for who,new,nold,kf,ks in [('Expert_1',pa,'E1_Paired_Set_Preference_Expert_1.csv',lambda r:r['TC'],['Preference_X_Tie_Y','Mechanism_Diversity_X','Mechanism_Diversity_Y']),('Expert_2',pb,'E1_Paired_Set_Preference_Expert_2.csv',lambda r:r['TC'],['Preference_X_Tie_Y','Mechanism_Diversity_X','Mechanism_Diversity_Y']),('Expert_1 E2',a2,'E2_STAGE1_BLINDED_RATINGS_Expert_1.csv',lambda r:r['case_id'],ks2),('Expert_2 E2',b2,'E2_STAGE1_BLINDED_RATINGS_Expert_2.csv',lambda r:r['case_id'],ks2)]:
 if who=='Expert_1':old=read('E1E2_Ratings_Audit_2026-11-25/E1_Expert_1_preferences_reparsed.csv')
 else:old=read(nold)
 old={kf(r):r for r in old};print('OTHER CHANGES',who,{k:sum(r[k].lower()!=old[kf(r)][k].lower() for r in new) for k in ks})
z=zipfile.ZipFile(P/'TRIZ_E1E2_WORK_Complete_Run_Kit_2026-11-23.zip');f=lambda s:list(csv.DictReader(io.StringIO(z.read(next(n for n in z.namelist() if n.endswith(s))).decode('utf-8-sig'))));top=f('frozen_top10_260.csv');norm=lambda v:re.sub(r'[^a-z0-9]','',v.lower());nq=lambda v:' '.join(re.findall(r'\w+',v.casefold()));lookup={(x['problem_id'],norm(x['identifier'])):x for x in top};historical={ (x['TC'],x['Concept'],x['Technical_Implementation']) for x in f('OPTIONAL_E2_Historical_Hard_Cases_52.csv')};assert historical=={key(x) for x,y in e2}
lineage=[]
for x,y in e1:
 src=x['Evidence_Source_ID_STAGE2'];assert src==y['Evidence_Source_ID_STAGE2'];a=lookup.get((x['TC'],norm(src)));q=y['Evidence_Excerpt_STAGE2'];qold=oldb[idk(y)]['Evidence_Excerpt_STAGE2']; status='NO_SOURCE' if src.upper() in ('NONE','') else 'IN_TC_TOP10' if a else 'OUTSIDE_TC_TOP10';ex='NOT_APPLICABLE' if a is None else 'EXACT_SUBSTRING' if q and q in a['evidence_span'] else 'NORMALIZED_SUBSTRING' if q and nq(q) in nq(a['evidence_span']) else 'NOT_SUBSTRING';lineage.append(dict(ID=idk(y),TC=y['TC'],source_id=src,source_status=status,excerpt_status=ex,excerpt_same_as_prior=q==qold,Expert_1_mechanism=x[ks1[-2]],Expert_1_transfer=x[ks1[-1]],Expert_2_mechanism=y[ks1[-2]],Expert_2_transfer=y[ks1[-1]],excerpt=q,archive_excerpt=a['evidence_span'] if a else ''))
write('source_lineage.csv',lineage);print('LINEAGE',C.Counter((r['source_status'],r['excerpt_status']) for r in lineage),'diffs',sum(not r['excerpt_same_as_prior'] for r in lineage));print('NONE positive',[(w,sum(r['source_status']=='NO_SOURCE' and (int(r[w+'_mechanism'])>0 or int(r[w+'_transfer'])>0) for r in lineage)) for w in ['Expert_1','Expert_2']]);print('statuses',C.Counter(r['Status'] for r in A),C.Counter(r['Status'] for r in B));print('LOG',C.Counter(r['action'] for r in log));print('CRITERIA',json.dumps(rows,indent=2));
write('input_sha256.csv',[dict(file=n,sha256=hashlib.sha256((P/n).read_bytes()).hexdigest()) for n in N+['E1_Candidate_Ratings_Expert_2.csv','E1E2_Ratings_Audit_2026-11-25/E1_Expert_1_reparsed_no_imputation.csv','E1E2_Ratings_Audit_2026-11-25/E1_Expert_1_preferences_reparsed.csv','E1_Paired_Set_Preference_Expert_2.csv','E2_STAGE1_BLINDED_RATINGS_Expert_1.csv','E2_STAGE1_BLINDED_RATINGS_Expert_2.csv','TRIZ_E1E2_WORK_Complete_Run_Kit_2026-11-23.zip']]);
