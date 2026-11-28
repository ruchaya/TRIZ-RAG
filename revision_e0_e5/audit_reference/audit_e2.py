from pathlib import Path
import csv, collections as C, statistics as S, hashlib, zipfile, io, json
P=Path(__file__).resolve().parent; I=P/'inputs'
def read(n):
 with (I/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,rows):
 assert rows
 with (P/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def idx(rows,k):
 d={k(r):r for r in rows};assert len(d)==len(rows);return d
key=lambda r:(r['TC'],r['concept'],r['technical_implementation'])
case=lambda r:r['case_id']; K1=['technical_plausibility_1_5','farm_feasibility_1_5','triz_fit_1_5','preliminary_novelty_1_5']; K2=['mechanism_support_0_2','PLF_transfer_support_0_2']; DEC='decision_Accept_Revise_Reject'; labels=['Accept','Revise','Reject']
A,B=[read(f'E2_STAGE2_Evidence_Rating_{who}.csv') for who in ['Expert_1','Expert_2']];
for rows in A,B:
 assert len(rows)==52 and all(len(r)==13 and all(v is not None and v!='' for v in r.values()) for r in rows)
 assert all(r[k] in ('0','1','2') for r in rows for k in K2) and all(r[DEC] in labels for r in rows)
a,b=idx(A,key),idx(B,key);assert a.keys()==b.keys()
for k in a:
 assert all(a[k][f]==b[k][f] for f in ['TC','problem_statement','concept','technical_implementation','source_identifier','source_title','source_status','source_excerpt'])
# Recover the latest Expert_2 Stage 1 CSV's outer semicolon wrapper. Numeric scores and identifying fields must be present and agree with the previous source.
latest_A=read('E2_STAGE1_BLINDED_RATINGS_Expert_1(1).csv')
with (I/'E2_STAGE1_BLINDED_RATINGS_Expert_2(1).csv').open(encoding='utf-8-sig',newline='') as f:
 outer=list(csv.reader(f,delimiter=';'))
header=next(csv.reader([outer[0][0]])); latest_B=[]
for row in outer[1:]:
 vals=next(csv.reader([';'.join(row).rstrip(';')]))
 assert len(vals)>=9; latest_B.append(dict(zip(header,vals)))
S1={}; score_fields=['case_id','TC','problem_statement','concept','technical_implementation']+K1
for who,rows,stage2 in [('Expert_1',latest_A,A),('Expert_2',latest_B,B)]:
 old=idx(read(f'E2_STAGE1_BLINDED_RATINGS_{who}.csv'),case); new=idx(rows,case); assert len(new)==52 and new.keys()==old.keys()==set(map(case,stage2))
 for c,r in new.items():
  assert all(r[k]==old[c][k] for k in score_fields)
  assert all(r[k] in ('1','2','3','4','5') for k in K1)
 for r in stage2: assert all(r[f]==new[case(r)][f] for f in score_fields[1:5])
 S1[who]=new
hist=idx(read('OPTIONAL_E2_Historical_Hard_Cases_52.csv'),lambda r:(r['TC'],r['Concept'],r['Technical_Implementation']));assert set(hist)==set(a)
g=idx(read('G0_candidate_snapshot_260.csv'),lambda r:r['Solution_ID']); g0=idx(read('E0_Matched_Expert_Candidate_Lineage_260.csv'),lambda r:r['Solution_ID'])
# Verify both expanded TC-14 excerpts directly against the original raw patent corpus record.
with zipfile.ZipFile(I/'Frozen_Corpus_4833_Reconstruction_Package.zip') as z:
 patents=list(csv.DictReader(io.StringIO(z.read('patents_2006_2025.csv').decode('utf-8-sig'))))
pat=[r for r in patents if r['Primary_Pub_Number']=='US 2024/0237618 A1'];assert len(pat)==1;pat=pat[0]
expanded=' '.join(pat[k] for k in ['Title','Abstract','IPC_Classifications','CPC_Classifications'])
matched=[]; changes=[]
for k in sorted(a):
 x,y=a[k],b[k]; h=hist[k];sid=h['Solution_ID'];s=g[sid];p=g0[sid];assert (s['TC_ID'],s['Concept'],s['Technical_Implementation'])==k
 assert x['source_identifier']==s['Source_ID_Original']==h['Source_ID'];assert x['source_title']==p['Source_Title'];assert h['Evidence_ID']==s['Evidence_ID_Original']
 same=x['source_excerpt']==s['Original_Quote'];
 if not same:
  assert sid in ('TC14M_S07','TC14M_S10') and x['source_excerpt']==expanded and s['Original_Quote'] in expanded
  changes.append(dict(Solution_ID=sid,Expert_1_ID=case(x),Expert_2_ID=case(y),source_identifier=x['source_identifier'],original_excerpt=s['Original_Quote'],expanded_excerpt=x['source_excerpt'],verification='EXACT_TITLE_ABSTRACT_IPC_CPC_CONCATENATION_IN_FROZEN_CORPUS',E0_Expert_1_mechanism=p['A_mechanism'],E0_Expert_2_mechanism=p['B_mechanism'],E2_Expert_1_mechanism=x[K2[0]],E2_Expert_2_mechanism=y[K2[0]],E0_Expert_1_transfer=p['A_transfer'],E0_Expert_2_transfer=p['B_transfer'],E2_Expert_1_transfer=x[K2[1]],E2_Expert_2_transfer=y[K2[1]],E0_Expert_1_decision=p['A_final'],E0_Expert_2_decision=p['B_final'],E2_Expert_1_decision=x[DEC],E2_Expert_2_decision=y[DEC]))
 matched.append(dict(Solution_ID=sid,TC=k[0],concept=k[1],technical_implementation=k[2],Expert_1_ID=case(x),Expert_2_ID=case(y),source_identifier=x['source_identifier'],source_title=x['source_title'],source_status=x['source_status'],original_evidence_status=s['Original_Evidence_Status'],excerpt_match='EXACT_HISTORICAL' if same else 'EXPANDED_FROZEN_CORPUS_RECORD',source_excerpt=x['source_excerpt'],**{f'{who}_{f}':S1[who][case(r)][f] for who,r in [('Expert_1',x),('Expert_2',y)] for f in K1},**{f'{who}_{f}':r[f] for who,r in [('Expert_1',x),('Expert_2',y)] for f in K2+[DEC]},Expert_1_rationale=x['stage2_rationale'],Expert_2_rationale=y['stage2_rationale']))
assert len(matched)==52 and len(changes)==2
write('E2_matched_52_both_stages.csv',matched);write('E2_TC14_expanded_excerpts_audit.csv',changes)
def stats(pairs,labels,weighted):
 n=len(pairs);counts=C.Counter(pairs);a=C.Counter(x for x,y in pairs);b=C.Counter(y for x,y in pairs);d=lambda x,y:(labels.index(x)-labels.index(y))**2 if weighted else int(x!=y);obs=sum(counts[x,y]*d(x,y) for x in labels for y in labels)/n; exp=sum(a[x]*b[y]*d(x,y) for x in labels for y in labels)/n**2;return dict(n=n,exact_n=sum(x==y for x,y in pairs),exact_fraction=sum(x==y for x,y in pairs)/n,kappa=1-obs/exp if exp else None)
results=[]; matrices=[]
for f in K1+K2+[DEC]:
 numeric=f!=DEC;l=list(range(1,6)) if f in K1 else [0,1,2] if f in K2 else labels;ps=[(r['Expert_1_'+f],r['Expert_2_'+f]) for r in matched];ps=[tuple(map(int,p)) for p in ps] if numeric else ps
 results.append(dict(stage='Stage1' if f in K1 else 'Stage2',criterion=f,weighting='quadratic' if numeric else 'unweighted',**stats(ps,l,numeric),mean_Expert_1=S.mean(x for x,y in ps) if numeric else '',mean_Expert_2=S.mean(y for x,y in ps) if numeric else ''))
 c=C.Counter(ps);matrices.extend(dict(criterion=f,Expert_1=x,Expert_2=y,n=c[x,y]) for x in l for y in l)
write('E2_agreement_all_criteria.csv',results);write('E2_agreement_matrices.csv',matrices)
write('E2_decision_disagreements_25.csv',[r for r in matched if r['Expert_1_'+DEC]!=r['Expert_2_'+DEC]])
write('input_sha256.csv',[dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(I.iterdir()) if p.is_file()])
print(json.dumps(results,indent=2));print('Source status',C.Counter(r['source_status'] for r in matched));print('Both scores',C.Counter((r['Expert_1_'+K2[0]],r['Expert_2_'+K2[0]]) for r in matched));print('Decision',C.Counter((r['Expert_1_'+DEC],r['Expert_2_'+DEC]) for r in matched))
