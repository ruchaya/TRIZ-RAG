import csv,io,zipfile,re,unicodedata,collections,json,math,sys,hashlib
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data')
out=Path(__file__).resolve().parent

def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def zr(z,p):return list(csv.DictReader(io.StringIO(z.read(p).decode('utf-8-sig'))))
def write(name,data):
    assert data
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def norm(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s or '').casefold()))
def ident(s):return re.sub(r'[^a-z0-9]','',unicodedata.normalize('NFKC',s or '').casefold())
D=root/'E1E2_Ratings_Updated_2026-11-25'; R=root/'TRIZ_Closeout_References'; F=root/'TRIZ_Frozen4833_Project_Source'; E2=root/'TRIZ_E2_Final_2026-11-27'
a=rows(D/'matched_E1_260.csv'); assert len(a)==len(set(r['ID'] for r in a))==260
with zipfile.ZipFile(root/'TRIZ_E1E2_WORK_Complete_Run_Kit_2026-11-23.zip') as z:
    top=zr(z,next(n for n in z.namelist() if n.endswith('/frozen_top10_260.csv')))
    plan=zr(z,next(n for n in z.namelist() if n.endswith('/COORDINATOR_PRIVATE_ARM_ALLOCATION_26.csv')))
lookup={(r['problem_id'],r['identifier']):r for r in top}; assert len(top)==260 and len(lookup)==260
index=collections.defaultdict(list); corpus=[]
with zipfile.ZipFile(F/'Frozen_Corpus_4833_Reconstruction_Package.zip') as z:
    for name in ['publications_2006_2025.csv','patents_2006_2025.csv']:
        for i,r in enumerate(zr(z,name),2):
            r['_file']=name;r['_row']=i
            r['_fields']=['Title','Abstract']+(['Author_Keywords','Keywords_Plus'] if name.startswith('publications') else ['IPC_Classifications','CPC_Classifications','PATENTSCOPE_IPC'])
            r['_text']=' '.join(r.get(k,'') for k in r['_fields']);r['_norm']=norm(r['_text']);corpus.append(r)
            for key in ['DOI','WoS_ID','Scopus_ID','PMID','Primary_Pub_Number','All_Pub_Numbers','Application_Number','PATENTSCOPE_App_Id','Lens_ID']:
                for v in re.split(r'[;|]',r.get(key,'') or ''):
                    k=ident(v)
                    if k and r not in index[k]:index[k].append(r)
assert len(corpus)==4833
# Use prior source lineage to verify source metadata and excerpt matches for every card, without assuming model input actually used.
old={r['ID']:r for r in rows(D/'source_lineage.csv')}; assert len(old)==260
outrows=[]
for r in a:
    sid=r['source_id']; q=r['excerpt_Expert_2']; assert q==r['excerpt_Expert_1']; assert sid==old[r['ID']]['source_id']
    t=lookup.get((r['TC'],sid)); packet=t['evidence_span'] if t else ''; qn=norm(q)
    pk='NO_SOURCE' if sid=='NONE' else 'EXACT' if q and q in packet else 'NORMALIZED' if qn and qn in norm(packet) else 'NOT_FOUND'
    if sid!='NONE':assert t is not None
    hits=index.get(ident(sid),[]) if sid!='NONE' else []
    # Require title match for unique source if alias occurs in several corpus rows; preserve ambiguity.
    matched=[h for h in hits if t and norm(h['Title'])==norm(t['title'])]
    chosen=matched[0] if len(matched)==1 else hits[0] if len(hits)==1 else None
    field_matches=[]
    if chosen:
        # compare title + abstract and technical classification/keyword fields, normalized separately and concatenated
        parts=[chosen.get(k,'') for k in chosen['_fields']]
        text=' '.join(parts); text2='. '.join(p.strip().rstrip('.') for p in parts if p.strip())
        exact=bool(q and (q in text or q in text2))
        normalized=bool(qn and qn in norm(text))
        full='EXACT' if exact else 'NORMALIZED' if normalized else 'NOT_FOUND'
        field_matches=[k for k in chosen['_fields'] if qn and qn in norm(chosen.get(k,''))]
    else:full='NO_SOURCE' if sid=='NONE' else 'AMBIGUOUS_IDENTIFIER' if hits else 'IDENTIFIER_NOT_FOUND'
    # Full-corpus expansion is not an excuse for missing source material in the packet.
    if pk in ('EXACT','NORMALIZED'): disp='PACKET_VERIFIED'
    elif sid=='NONE':disp='NO_SOURCE'
    elif full in ('EXACT','NORMALIZED'):disp='CORPUS_ONLY_NOT_IN_PACKET'
    else:disp='UNVERIFIED_IN_CORPUS'
    wrong=[]
    if pk=='NOT_FOUND' and full not in ('EXACT','NORMALIZED') and len(qn.split())>=7:
        wrong=[h for h in corpus if h is not chosen and qn in h['_norm']]
    outrows.append({'ID':r['ID'],'TC':r['TC'],'blind_set':r['blind_set'],'source_id':sid,'packet_rank':t['rank'] if t else '', 'packet_status':pk,'corpus_identifier_matches':len(hits),'corpus_title_matches':len(matched),'corpus_file':chosen['_file'] if chosen else '', 'corpus_csv_row':chosen['_row'] if chosen else '', 'corpus_title':chosen['Title'] if chosen else '', 'corpus_status':full,'corpus_individual_field_matches':';'.join(field_matches),'disposition':disp,'other_corpus_matches':len(wrong),'other_corpus_record':'; '.join(h.get('DOI') or h.get('Primary_Pub_Number') or h.get('PATENTSCOPE_App_Id') or h.get('Lens_ID') or h['Title'] for h in wrong[:8]),'excerpt':q,'archive_excerpt':packet,'corpus_text':chosen['_text'] if chosen and pk=='NOT_FOUND' else ''})
write('E1_source_lineage_all260.csv',outrows)
write('E1_37_excerpt_resolution.csv',[r for r in outrows if r['packet_status']=='NOT_FOUND'])
line={r['ID']:r for r in outrows}
# No-source amendment: mechanism only. Strict citation-gated indices are exploratory sensitivities, not rewritten ratings.
def kappa(x,y,levels):
    n=len(x); m=len(levels); obs=sum((levels.index(u)-levels.index(v))**2 for u,v in zip(x,y))/n
    ex=sum(x.count(u)*y.count(v)*(i-j)**2 for i,u in enumerate(levels) for j,v in enumerate(levels))/(n*n)
    return 1-obs/ex if ex else None

def summary(label,crit,records,ka,kb):
    x=[int(r[ka]) for r in records];y=[int(r[kb]) for r in records];n=len(x)
    return dict(analysis=label,criterion=crit,n=n,mean_Expert_1=sum(x)/n,mean_Expert_2=sum(y)/n,exact_agreement=sum(u==v for u,v in zip(x,y))/n,quadratic_kappa=kappa(x,y,[0,1,2]),Expert_1_positive=sum(v>0 for v in x),Expert_2_positive=sum(v>0 for v in y))
view=[]; flagged=[]
for r in a:
    l=line[r['ID']]; rr={**r,'packet_status':l['packet_status'],'corpus_status':l['corpus_status'],'documentary_disposition':l['disposition']}
    for who in ['Expert_1','Expert_2']:
        for crit in ['Mechanism','PLF_Transfer']:
            key=f'{who}_{crit}_Support_0_2';v=int(r[key]); rr[f'{who}_{crit}_packet_gated_index']=v if l['disposition']=='PACKET_VERIFIED' else 0
            if crit=='Mechanism':rr[f'{who}_Mechanism_no_source_index']=0 if r['source_id']=='NONE' else v
    if r['source_id']=='NONE' and any(int(r[f'Expert_2_{c}_Support_0_2'])>0 for c in ['Mechanism','PLF_Transfer']):flagged.append(rr)
    view.append(rr)
write('E1_analysis_views_260.csv',view);write('E1_NONE_positive_review_46.csv',flagged)
stat=[]
for crit in ['Mechanism','PLF_Transfer']:
    ka=f'Expert_1_{crit}_Support_0_2';kb=f'Expert_2_{crit}_Support_0_2'
    for label,rs in [('raw_all260',view),('source_ID_present_only',[r for r in view if r['source_id']!='NONE']),('packet_verified_only',[r for r in view if r['documentary_disposition']=='PACKET_VERIFIED'])]:stat.append(summary(label,crit,rs,ka,kb))
    if crit=='Mechanism':stat.append(summary('no_source_index_260',crit,view,'Expert_1_Mechanism_no_source_index','Expert_2_Mechanism_no_source_index'))
    stat.append(summary('packet_gated_sensitivity_260',crit,view,f'Expert_1_{crit}_packet_gated_index',f'Expert_2_{crit}_packet_gated_index'))
write('E1_evidence_sensitivity.csv',stat)
# Check actual issued E2 material against returned rating sheets (not proof of lock sequence).
qa=[]
for who,zipnm in [('Expert_1','E2_STAGE2_Evaluator_Pack_Expert_1.zip'),('Expert_2','E2_STAGE2_Evaluator_Pack_Expert_2.zip')]:
    with zipfile.ZipFile(R/zipnm) as z:issued=zr(z,next(n for n in z.namelist() if n.endswith('.csv')))
    returned=rows(root/f'E2_STAGE2_Evidence_Rating_{who}.csv'); assert len(issued)==len(returned)==52
    ret={r['case_id']:r for r in returned}; assert len(ret)==52
    cols=list(issued[0])[:9]
    for r in issued:
        rr=ret[r['case_id']]; changed=[k for k in cols if r[k]!=rr[k]]
        qa.append({'evaluator':who,'case_id':r['case_id'],'TC':r['TC'],'concept':r['concept'],'immutable_fields_checked':len(cols),'changed_fields':';'.join(changed),'status':'MATCH' if not changed else 'MISMATCH'})
write('E2_issued_vs_returned_104.csv',qa)
# Plan-map-only calculation is deliberately not performed until actual allocation is verified.
pref=rows(D/'paired_preferences.csv'); assert len(pref)==26
counts=collections.Counter((r['Expert_1'].upper(),r['Expert_2'].upper()) for r in pref)
metrics={'corpus_rows':len(corpus),'packet_status':dict(collections.Counter(r['packet_status'] for r in outrows)),'full_corpus_status_37':dict(collections.Counter(r['corpus_status'] for r in outrows if r['packet_status']=='NOT_FOUND')),'dispositions':dict(collections.Counter(r['disposition'] for r in outrows)),'none_positive_either_Expert_2':len(flagged),'none_positive_mechanism_Expert_2':sum(int(r['Expert_2_Mechanism_Support_0_2'])>0 for r in flagged),'none_positive_transfer_Expert_2':sum(int(r['Expert_2_PLF_Transfer_Support_0_2'])>0 for r in flagged),'other_corpus_matches_37':sum(r['other_corpus_matches']>0 for r in outrows if r['packet_status']=='NOT_FOUND'),'E2_issued_immutable_match':sum(r['status']=='MATCH' for r in qa),'E2_issued_rows':len(qa),'consensus_X':counts[('X','X')],'consensus_Y':counts[('Y','Y')],'consensus_tie':counts[('TIE','TIE')],'nonconsensus':sum(v for (x,y),v in counts.items() if x!=y)}
(out/'closeout_metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(metrics,indent=2)); print('\n'.join(str(s) for s in stat))
