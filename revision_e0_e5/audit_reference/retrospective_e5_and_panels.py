from pathlib import Path
import csv,io,zipfile,collections,json,re,statistics,random,hashlib
P=Path(__file__).parent; D=P.parents[1]
def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig',newline='')))
def save(p,rs):
 with open(p,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def norm(x):return re.sub(r'[^a-z0-9]','',x.lower())
def text_norm(x):return ' '.join(re.findall(r'[\w-]{2,}',x.lower()))
def hits(t,terms):return [s for s in terms.split('; ') if ' '+text_norm(s)+' ' in ' '+text_norm(t)+' ']
with zipfile.ZipFile(P.parent/'supplement/Annex_2_original_archive.zip') as z:
 def rz(n):return list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
 f=rz('data/retrieval/confirmatory_4833_top10.csv');e=rz('data/retrieval/sensitivity_5531_top10.csv')
q={r['TC']:r for r in read(P/'E3_query_table_exploratory.csv')}; e0=read(P/'inputs/E0_Matched_Expert_Candidate_Lineage_260.csv');e1=read(P/'inputs/E1_analysis_views_260.csv')
F={(r['problem_id'],norm(r['identifier'])):r for r in f};E={(r['problem_id'],norm(r['identifier'])):r for r in e}
assert len(F)==260 and len(E)==260
# E0 historical candidate linkage: use exact archived TC/rank, verified by prior lineage. Distinguish missing rank from absent source.
FR={(r['problem_id'],r['rank']):r for r in f}; links=[]
for r in e0:
 if not r['Top10_Rank'].isdigit():continue
 fr=FR[(r['TC'],r['Top10_Rank'])]; k=(r['TC'],norm(fr['identifier']));
 links.append(dict(TC=r['TC'],candidate=r['Solution_ID'],source_id_original=r['Source_ID'],frozen_archived_identifier=fr['identifier'],frozen_rank=fr['rank'],expanded_rank=E[k]['rank'] if k in E else '',retained=int(k in E),Expert_1_mechanism=r['A_mechanism'],Expert_2_mechanism=r['B_mechanism'],Expert_1_transfer=r['A_transfer'],Expert_2_transfer=r['B_transfer'],note='Historical candidate-specific score; retained means same archived source ID, not re-evaluated support.'))
save(P/'E5_E0_candidate_source_retention.csv',links)
# E1 source mapping to archived top10; prior audit contains packet_status.
links1=[]
for r in e1:
 if r['source_id']=='NONE':continue
 k=(r['TC'],norm(r['source_id']));assert k in F,(r['TC'],r['source_id'])
 links1.append(dict(TC=r['TC'],candidate=r['ID'],source_id=r['source_id'],frozen_rank=F[k]['rank'],expanded_rank=E[k]['rank'] if k in E else '',retained=int(k in E),packet_status=r['packet_status'],documentary_disposition=r['documentary_disposition'],Expert_1_mechanism=r['Expert_1_Mechanism_Support_0_2'],Expert_2_mechanism=r['Expert_2_Mechanism_Support_0_2']))
save(P/'E5_E1_candidate_source_retention.csv',links1)
# Compare actual archived packet text under identical lexical screen; not relevance assessment.
rs=[];delta=[]
for arm, rows in [('frozen',f),('expanded',e)]:
 for r in rows:
  k=(r['problem_id'],norm(r['identifier'])); h=hits(r['title']+' '+r['evidence_span'],q[r['problem_id']]['mechanism_terms'])
  rs.append(dict(TC=r['problem_id'],arm=arm,rank=r['rank'],identifier=r['identifier'],year=r['year'],title=r['title'],evidence_span=r['evidence_span'],packet_membership='shared' if k in F and k in E else ('leaving' if arm=='frozen' else 'entering'),within_2006_2025=int(2006<=int(r['year'])<=2025),phrase_hits=' | '.join(h),phrase_match=int(bool(h))))
for tc in q:
 a,b=[[r for r in rs if r['TC']==tc and r['arm']==arm] for arm in ['frozen','expanded']]; a0=sum(r['phrase_match'] for r in a);b0=sum(r['phrase_match'] for r in b);delta.append(dict(TC=tc,archived_frozen_phrase_matches=a0,archived_expanded_phrase_matches=b0,delta=b0-a0,expanded_out_of_window=sum(not r['within_2006_2025'] for r in b),E0_linked_candidates=sum(r['TC']==tc for r in links),E0_links_retained=sum(r['retained'] for r in links if r['TC']==tc),E1_linked_candidates=sum(r['TC']==tc for r in links1),E1_links_retained=sum(r['retained'] for r in links1 if r['TC']==tc)))
save(P/'E5_archived_packet_mechanism_phrase_screen_520.csv',rs);save(P/'E5_paired_diagnostics_26.csv',delta)
# Same TC/source with different excerpt is separate assessment material; remove only exact duplicate display records.
meta={}
for name,rows in [('E3_hybrid',read(P/'E3_hybrid_ranked_520.csv')),('E5_archived',rs)]:
 pool={}; occurrences=[]
 for r in rows:
  tc=r['TC']; ident=r['source_id'] if name=='E3_hybrid' else r['identifier']; text=r['abstract'] if name=='E3_hybrid' else r['evidence_span'];title=r['title'];
  k=(tc,norm(ident),title,text)
  if k not in pool:pool[k]=f'{name}_{len(pool)+1:04d}'
  occurrences.append({'internal_id':pool[k],'TC':tc,'arm':r['arm'],'rank':r['rank'],'source_id':ident})
 records=[{'internal_id':v,'TC':k[0],'problem_statement':q[k[0]]['baseline_query'],'title':k[2],'text':k[3]} for k,v in pool.items()]
 folder=P.parent/'procedures'/name;folder.mkdir(parents=True,exist_ok=True)
 save(folder/'COORDINATOR_occurrence_map.csv',occurrences)
 for expert,seed in [('Expert_1',411),('Expert_2',812)]:
  items=records.copy();random.Random(seed).shuffle(items); out=[];key=[]
  for i,r in enumerate(items,1):
   card=f'{expert[:1]}-{name}-{i:04d}';key.append({'card_id':card,'internal_id':r['internal_id']});out.append({'card_id':card,'TC':r['TC'],'problem_statement':r['problem_statement'],'title':r['title'],'source_text':r['text'],'domain_relevance_0_3':'','mechanism_support_0_2':'','PLF_transfer_0_2':'','mechanism_and_supporting_quote':'','rationale':'','confidence':'','AI_assistance_disclosure':''})
  save(folder/f'{expert}_BLANK.csv',out);save(folder/f'COORDINATOR_{expert}_key.csv',key)
 meta[name]={'unique_display_cards_per_evaluator':len(records),'rank_occurrences':len(occurrences)}
summary={'E5_frozen_phrase_hits':sum(r['phrase_match'] for r in rs if r['arm']=='frozen'),'E5_expanded_phrase_hits':sum(r['phrase_match'] for r in rs if r['arm']=='expanded'),'E5_entering_phrase_hits':sum(r['phrase_match'] for r in rs if r['packet_membership']=='entering'),'E5_leaving_phrase_hits':sum(r['phrase_match'] for r in rs if r['packet_membership']=='leaving'),'E0_links_total':len(links),'E0_links_retained':sum(r['retained'] for r in links),'E1_links_total':len(links1),'E1_links_retained':sum(r['retained'] for r in links1),'E1_packet_status_counts':dict(collections.Counter(r['packet_status'] for r in links1)),'E1_packet_status_retained_counts':dict(collections.Counter(r['packet_status'] for r in links1 if r['retained'])),'expert_panels':meta,'limitations':'Archived membership only. Phrase matches depend on selected terms and are not evidence support or relevance. E0/E1 candidate scores are historical, not regraded under expanded retrieval. The full expanded corpus was unavailable.'}
(P/'E5_panel_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
