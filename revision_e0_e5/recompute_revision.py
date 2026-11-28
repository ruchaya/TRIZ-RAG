"""Recompute primary E0–E5 summary statistics from the data-only supplement.
No model inference or expert-score imputation; E4 is a proposed engineering case.
"""
import argparse, hashlib, json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.data_root;out=a.out;out.mkdir(parents=True,exist_ok=True)
 def read(n):return pd.read_csv(root/n,encoding='utf-8-sig',keep_default_na=False)
 def save(n,rows):pd.DataFrame(rows).to_csv(out/n,index=False)
 for line in (root/'MANIFEST.sha256').read_text().splitlines():
  expected,name=line.split('  ',1); assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
 agreement=[]; decisions=[]
 def agree(exp,c,x,y,ordinal=True):
  assert len(x)==len(y); agreement.append(dict(experiment=exp,criterion=c,n=len(x),exact=int(np.sum(x==y)),mean_1=float(np.mean(x)) if ordinal else '',mean_2=float(np.mean(y)) if ordinal else '',kappa=float(cohen_kappa_score(x,y,weights='quadratic' if ordinal else None))))
  if not ordinal:
   for (v,w),n in Counter(zip(x,y)).items():decisions.append(dict(experiment=exp,expert_1=v,expert_2=w,n=n))
 e0=read('E0/E0_final_matched_260.csv');assert len(e0)==260
 for col,b in [('technical','technical'),('farm','farm'),('novelty','novelty'),('safety','safety'),('mechanism','mechanism_V3'),('PLF_transfer','PLF_transfer_V3'),('TRIZ_fit','TRIZ_fit')]:agree('E0',col,e0['A_'+col].to_numpy(int),e0['B_'+b].to_numpy(int))
 agree('E0','decision',e0.A_decision.to_numpy(),e0.B_decision.to_numpy(),False)
 e1=read('E1/E1_unblinded_260.csv');assert len(e1)==260 and (e1.groupby(['TC','arm']).size()==5).all()
 criteria=['Technical_Plausibility_1_5','Farm_Feasibility_1_5','Preliminary_Novelty_1_5','Safety_Risk_1_5','Mechanism_Support_0_2','PLF_Transfer_Support_0_2'];second=[]
 prefs=read('E1/E1_TC_preferences_unblinded_26.csv');assert len(prefs)==26
 pref=[]
 agree('E1','preference',prefs.Expert_1.to_numpy(),prefs.Expert_2.to_numpy(),False)
 recovered=set(prefs.loc[prefs.contains_recovery.astype(str).str.lower()=='true','TC']);assert len(recovered)==5
 for col in criteria:agree('E1',col,e1['Expert_1_'+col].to_numpy(int),e1['Expert_2_'+col].to_numpy(int))
 for label,pp,rr in [('all_26',prefs,e1),('original_clean_21',prefs[~prefs.TC.isin(recovered)],e1[~e1.TC.isin(recovered)])]:
  for who in ['joint','Expert_1','Expert_2']:
   counts=Counter(pp[who]);wins=counts['TRIZ'];losses=counts['Neutral_RAG'];bt=binomtest(wins,wins+losses);ci=bt.proportion_ci(method='exact');pref.append(dict(subset=label,assessor=who,TRIZ=wins,Neutral_RAG=losses,tie=counts['TIE'],nonconsensus=counts['NONCONSENSUS'],p=bt.pvalue,CI_low=ci.low,CI_high=ci.high))
  for c in criteria+['Mechanism_no_source_index','Mechanism_packet_gated_index','PLF_Transfer_packet_gated_index']:
   d=rr.assign(score=(rr['Expert_1_'+c].astype(float)+rr['Expert_2_'+c].astype(float))/2).groupby(['TC','arm']).score.mean().unstack();delta=d.TRIZ-d.Neutral_RAG;second.append(dict(subset=label,criterion=c,TRIZ=d.TRIZ.mean(),Neutral_RAG=d.Neutral_RAG.mean(),delta=delta.mean()))
 save('E1_preferences.csv',pref);save('E1_secondary.csv',second)
 e2=read('E2/E2_matched_52_both_stages.csv');assert len(e2)==52
 for c in ['technical_plausibility_1_5','farm_feasibility_1_5','triz_fit_1_5','preliminary_novelty_1_5','mechanism_support_0_2','PLF_transfer_support_0_2']:agree('E2',c,e2['Expert_1_'+c].to_numpy(int),e2['Expert_2_'+c].to_numpy(int))
 agree('E2','decision',e2.Expert_1_decision_Accept_Revise_Reject.to_numpy(),e2.Expert_2_decision_Accept_Revise_Reject.to_numpy(),False)
 retrieval=[];per=[]
 for exp,arms,n in [('E3_hybrid',('baseline','mechanism'),488),('E5_archived',('frozen','expanded'),309)]:
  unique=read(f'E3_E5/results/{exp}_matched_unique_cards.csv');assert len(unique)==n
  for col in ['domain_relevance_0_3','mechanism_support_0_2','PLF_transfer_0_2']:agree(exp,col,unique[col+'_A'].to_numpy(int),unique[col+'_S'].to_numpy(int))
  for who in ['Expert_1','Expert_2']:
   d=read(f'E3_E5/results/{exp}_{who}_ranked_520.csv');assert len(d)==520 and (d.groupby(['TC','arm']).size()==10).all()
   for col,t,m in [('domain_relevance_0_3',2,'domain_P10'),('mechanism_support_0_2',2,'mechanism_P10'),('PLF_transfer_0_2',2,'PLF_explicit_P10')]:
    counts=d.assign(hit=(d[col].astype(int)>=t).astype(int)).groupby(['TC','arm']).hit.sum().unstack();diff=(counts[arms[1]]-counts[arms[0]]).to_numpy();plus=int((diff>0).sum());minus=int((diff<0).sum());bt=binomtest(plus,plus+minus).pvalue if plus+minus else 1.;rng=np.random.default_rng(42);boot=diff[rng.integers(0,26,size=(20000,26))].mean(axis=1)/10
    retrieval.append(dict(experiment=exp,rater=who,metric=m,arm0_hits=int(counts[arms[0]].sum()),arm1_hits=int(counts[arms[1]].sum()),arm0_P10=counts[arms[0]].mean()/10,arm1_P10=counts[arms[1]].mean()/10,delta=diff.mean()/10,p=bt,bootstrap_95_low=np.quantile(boot,.025),bootstrap_95_high=np.quantile(boot,.975)))
    for tc,v in counts.iterrows():per.append(dict(experiment=exp,rater=who,metric=m,TC=tc,baseline=v[arms[0]]/10,comparison=v[arms[1]]/10))
 save('agreement.csv',agreement);save('decision_matrices.csv',decisions);save('E3_E5_paired.csv',retrieval);save('E3_E5_per_TC.csv',per)
 f=read('Historical/data/retrieval/confirmatory_4833_top10.csv');g=read('Historical/data/retrieval/sensitivity_5531_top10.csv');import re
 norm=lambda x:re.sub(r'[^a-z0-9]','',str(x).lower());over=[]
 for tc in sorted(f.problem_id.unique()):
  aa=set(f.loc[f.problem_id==tc,'identifier'].map(norm));bb=set(g.loc[g.problem_id==tc,'identifier'].map(norm));assert len(aa)==len(bb)==10;over.append(dict(TC=tc,overlap=len(aa&bb),jaccard=len(aa&bb)/len(aa|bb),entering=len(bb-aa)))
 save('E5_overlap.csv',over)
 r0=read('E5/E5_E0_candidate_source_retention.csv');r1=read('E5/E5_E1_candidate_source_retention.csv');rv=r1[r1.documentary_disposition=='PACKET_VERIFIED'];ret=[dict(group=k,n=len(d),retained=int(d.retained.astype(int).sum())) for k,d in [('E0',r0),('E1',r1),('E1_verified',rv)]];save('E5_retention.csv',ret)
 # Cross-check manuscript-defining values and archived numerical results.
 assert sum(e0.A_decision==e0.B_decision)==214 and sum((e0.A_decision=='Accept')&(e0.B_decision=='Accept'))==4
 assert (pref[0]['TRIZ'],pref[0]['Neutral_RAG'],pref[3]['TRIZ'],pref[3]['Neutral_RAG'])==(14,3,12,2)
 assert sum(e2.Expert_1_decision_Accept_Revise_Reject==e2.Expert_2_decision_Accept_Revise_Reject)==27
 ref=read('E3_E5/results/paired_summary.csv');actual=pd.DataFrame(retrieval).merge(ref,on=['experiment','rater','metric'],validate='one_to_one');assert len(actual)==12
 assert (actual.arm0_hits_x==actual.arm0_hits_y).all() and (actual.arm1_hits_x==actual.arm1_hits_y).all() and np.allclose(actual.p,actual.sign_test_p_two_sided)
 assert len(over)==26 and sum(x['entering'] for x in over)==49 and sum(x['overlap']<10 for x in over)==22
 assert [(r['n'],r['retained']) for r in ret]==[(174,153),(99,80),(62,50)]
 print('PASS: E0/E1/E2 paired results, E3/E5 12 contrasts, E5 overlap and retention; input manifest verified. E4 is untested.')
if __name__=='__main__':main()
