from pathlib import Path
import csv, hashlib, shutil, json, re
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parent
INPUT=ROOT/'originals'
ISSUED=ROOT/'issued'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
SCORES=['domain_relevance_0_3','mechanism_support_0_2','PLF_transfer_0_2']
FIELDS=['card_id','TC','problem_statement','title','source_text']
FILES={'E3_hybrid':{'Expert_1':'E3_hybrid_Expert_1.csv','Expert_2':'E3_Expert_2_BLANK.csv'},'E5_archived':{'Expert_1':'E5_archived_Expert_1.csv','Expert_2':'E5_Expert_2_BLANK.csv'}}
ARMS={'E3_hybrid':('baseline','mechanism'),'E5_archived':('frozen','expanded')}
METRICS={'domain_P10':(SCORES[0],2),'mechanism_P10':(SCORES[1],2),'PLF_explicit_P10':(SCORES[2],2)}
all_ag=[]; all_contrasts=[]; all_paired=[]; all_integrity=[]; all_ag_counts=[]; all_quote=[]; all_flags=[]; all_cons=[]
for exp,files in FILES.items():
    issue=ISSUED/exp; occ=pd.read_csv(issue/'COORDINATOR_occurrence_map.csv',dtype=str,keep_default_na=False);occ['rank']=occ['rank'].astype(int)
    assert len(occ)==520 and not occ.duplicated(['TC','arm','rank']).any() and (occ.groupby(['TC','arm']).size()==10).all()
    assert occ['TC'].nunique()==26 and set(occ.arm)==set(ARMS[exp])
    assert occ.groupby('internal_id').TC.nunique().max()==1
    panels={}
    for rater,fn in files.items():
        f=INPUT/fn; original=pd.read_csv(issue/(rater+'_BLANK.csv'),dtype=str,keep_default_na=False)
        key=pd.read_csv(issue/('COORDINATOR_'+rater+'_key.csv'),dtype=str,keep_default_na=False)
        with f.open(encoding='utf-8-sig',newline='') as stream:
            # Excel semicolon-serialized fragments: rejoin using the original delimiter, then parse embedded comma-separated CSV.
            outer=list(csv.reader(stream,delimiter=';'))
        parsed=[next(csv.reader([';'.join(row).rstrip(';')])) for row in outer]
        assert parsed[0][:-1]==list(original.columns)[:-1] and parsed[0][-1]=='disclosure' and original.columns[-1]=='AI_assistance_disclosure' and all(len(row)==len(parsed[0]) for row in parsed)
        df=pd.DataFrame(parsed[1:],columns=parsed[0]); assert len(df)==len(original)==len(key)==occ.internal_id.nunique()
        assert not df.card_id.duplicated().any() and set(df.card_id)==set(original.card_id)==set(key.card_id) and not key.internal_id.duplicated().any() and set(key.internal_id)==set(occ.internal_id)
        frozen=original[FIELDS].set_index('card_id').sort_index(); returned=df[FIELDS].set_index('card_id').sort_index(); assert frozen.equals(returned)
        for s,maxval in zip(SCORES,[3,2,2]):
            assert df[s].isin([str(i) for i in range(maxval+1)]).all();df[s]=df[s].astype(int)
        df=df.merge(key,on='card_id',validate='one_to_one'); assert df.merge(occ[['internal_id','TC']].drop_duplicates(),on='internal_id').eval('TC_x == TC_y').all()
        df.to_csv(OUT/(exp+'_'+rater+'_recovered.csv'),index=False,encoding='utf-8-sig')
        all_integrity.append({'experiment':exp,'rater':rater,'file':fn,'n':len(df),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'immutable_fields_match':len(df),'score_rows_complete':len(df),'disclosure_nonblank':int(df.disclosure.str.strip().ne('').sum()),'disclosure_values':json.dumps(df.disclosure.value_counts().to_dict(),ensure_ascii=False)})
        panels[rater]=df
        # Screen only clearly delimited quotations, without correcting or treating them as validated mechanism claims.
        for row in df.itertuples(index=False):
            field=row.mechanism_and_supporting_quote
            quotes=re.findall(r'“([^”]+)”|"([^"\n]+)"',field)
            q=[a or b for a,b in quotes if len((a or b).strip())>=15]
            for item in q:
                all_quote.append({'experiment':exp,'rater':rater,'card_id':row.card_id,'internal_id':row.internal_id,'quote':item,'verbatim_substring':item in row.source_text,'normalized_whitespace_case_substring':' '.join(item.lower().split()) in ' '.join(row.source_text.lower().split())})
    a=panels['Expert_1']; b=panels['Expert_2']; match=a.merge(b,on='internal_id',suffixes=('_A','_S'),validate='one_to_one'); assert len(match)==occ.internal_id.nunique()
    for field in FIELDS[1:]: assert (match[field+'_A']==match[field+'_S']).all()
    match.to_csv(OUT/(exp+'_matched_unique_cards.csv'),index=False,encoding='utf-8-sig')
    for score in SCORES:
        x=match[score+'_A'];y=match[score+'_S'];n=len(x)
        all_ag.append({'experiment':exp,'criterion':score,'n':n,'Expert_1_mean':x.mean(),'Expert_2_mean':y.mean(),'exact_agreement_n':int((x==y).sum()),'exact_agreement':(x==y).mean(),'quadratic_weighted_kappa':cohen_kappa_score(x,y,weights='quadratic'),'unweighted_kappa':cohen_kappa_score(x,y)})
        for (av,sv),c in match.groupby([score+'_A',score+'_S']).size().items(): all_ag_counts.append({'experiment':exp,'criterion':score,'Expert_1_score':av,'Expert_2_score':sv,'count':c})
    for rater in ['Expert_1','Expert_2']:
        d=occ.merge(panels[rater][['internal_id']+SCORES],on='internal_id',validate='many_to_one'); assert len(d)==520
        for metric,(score,threshold) in METRICS.items(): d[metric]=(d[score]>=threshold).astype(int)
        d.to_csv(OUT/(exp+'_'+rater+'_ranked_520.csv'),index=False,encoding='utf-8-sig')
        arm0,arm1=ARMS[exp]
        for metric in METRICS:
            per=d.groupby(['TC','arm'])[metric].mean().unstack(); assert per.shape==(26,2)
            delta=per[arm1]-per[arm0]; # Use integer hit counts to eliminate floating point ties.
            diff=np.rint(delta.to_numpy()*10).astype(int)
            pos=int((diff>0).sum());neg=int((diff<0).sum());tie=int((diff==0).sum())
            rng=np.random.default_rng(42); boot=diff[rng.integers(0,26,size=(20000,26))].mean(axis=1)/10
            all_contrasts.append({'experiment':exp,'rater':rater,'metric':metric,'arm0':arm0,'arm1':arm1,'arm0_hits':int(d.loc[d.arm==arm0,metric].sum()),'arm1_hits':int(d.loc[d.arm==arm1,metric].sum()),'arm0_P10':per[arm0].mean(),'arm1_P10':per[arm1].mean(),'mean_delta':diff.mean()/10,'TC_improved':pos,'TC_worse':neg,'TC_tie':tie,'sign_test_p_two_sided':binomtest(pos,pos+neg,.5).pvalue if pos+neg else 1.,'bootstrap_95_low':np.quantile(boot,.025),'bootstrap_95_high':np.quantile(boot,.975)})
            for tc,(v0,v1) in per[[arm0,arm1]].iterrows(): all_paired.append({'experiment':exp,'rater':rater,'metric':metric,'TC':tc,'arm0':arm0,'arm1':arm1,'P10_arm0':v0,'P10_arm1':v1,'delta':round(v1-v0,10)})
    # Supplemental strict intersection of threshold labels: descriptive only; not prespecified consensus/adjudication.
    for metric,(score,threshold) in METRICS.items():
        x=(match[score+'_A']>=threshold)&(match[score+'_S']>=threshold)
        d=occ.merge(pd.DataFrame({'internal_id':match.internal_id,'joint_positive':x.astype(int)}),on='internal_id',validate='many_to_one')
        for arm,g in d.groupby('arm'): all_cons.append({'experiment':exp,'metric':metric,'arm':arm,'both_positive_hits':g.joint_positive.sum(),'n_occurrences':len(g),'both_positive_P10':g.joint_positive.mean(),'interpretation':'post-hoc strict overlap, not adjudicated consensus'})
for name,data in [('integrity',all_integrity),('agreement',all_ag),('agreement_matrices',all_ag_counts),('paired_summary',all_contrasts),('per_TC',all_paired),('explicit_quote_screen',all_quote),('strict_overlap_descriptive',all_cons)]:
    pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
print(pd.DataFrame(all_ag).round(4).to_string(index=False)); print(pd.DataFrame(all_contrasts).round(4).to_string(index=False)); print(pd.DataFrame(all_cons).round(4).to_string(index=False))
