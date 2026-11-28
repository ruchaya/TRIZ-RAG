"""Executed exploratory mechanism query comparison; not independent expert relevance validation."""
from pathlib import Path
import csv,io,zipfile,json,hashlib,platform,time,re,argparse
import numpy as np, sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
ap=argparse.ArgumentParser(); ap.add_argument('--data-root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); args=ap.parse_args(); P=args.out; P.mkdir(parents=True,exist_ok=True); F=args.data_root/'Corpus/Frozen_Corpus_4833_Reconstruction_Package.zip'; A=args.data_root/'Historical/data/benchmark/benchmark_26.csv'
# Reformulations authored from benchmark problem descriptions; archival outcomes were already known.
queries=[('lightweight wearable power supply','energy harvesting; modular battery; distributed mass; low power duty cycle'),('adaptive sensor sampling','event triggered sampling; wake on motion; adaptive duty cycle; low power'),('growth accommodating sensor attachment','adjustable elastic collar; breakaway release; compliant attachment; pressure relief'),('selective gas and moisture interface','gas permeable membrane; protective coating; diffusion barrier; corrosion resistant sensor'),('safe retention and breakaway ear tag','breakaway fastener; controlled fracture; release force; sacrificial connector'),('serviceable miniature sensors','replaceable battery; modular connector; wireless charging; sealed serviceable module'),('hygienic slip resistant interface','nonporous textured surface; antimicrobial coating; washable grip; removable liner'),('safe ingestible physiological sensing','atraumatic capsule; biocompatible encapsulation; recoverable bolus; biodegradable sensor'),('long range low bandwidth transmission','edge feature extraction; event based telemetry; adaptive bitrate; local buffering'),('energy efficient edge inference','quantized inference; hardware accelerator; event triggered computing; adaptive processing'),('offline resilient monitoring','local fallback; store and forward; offline inference; redundant communication'),('preserve diagnostic visual detail under compression','region of interest encoding; adaptive bitrate; key frame retention; loss aware video compression'),('low exposure reliable radio link','directional antenna; mesh relay; adaptive transmit power; diversity reception'),('optical contamination control','air curtain; optical window cleaning; hydrophobic coating; wiper; dust repellent surface'),('identification under occlusion','multi camera tracking; re identification; sensor fusion; occlusion recovery'),('night vision compatible with rest','passive thermal imaging; intermittent infrared illumination; low intensity; wavelength selection'),('impact resistant camera mounting','recessed camera enclosure; impact guard; shock isolation; protective mount'),('explainable diagnostic prediction','feature attribution; interpretable model; uncertainty estimation; case based explanation'),('reduce false alarms while retaining sensitivity','adaptive threshold; confirmation logic; sequential detection; uncertainty calibration'),('cough detection in ventilation noise','beamforming; adaptive noise cancellation; spectral filtering; microphone array'),('low stress virtual fencing','positive reinforcement; graded cue; warning signal; non aversive guidance'),('non contact measurement of moving animals','motion compensation; multi view reconstruction; pose normalization; dynamic weighing'),('maintainable digital system with limited staff','remote diagnostics; modular maintenance; guided troubleshooting; simplified interface'),('interoperability with service business models','open interface; standard protocol; modular gateway; service contract'),('affordable small farm sensing','shared infrastructure; modular deployment; low cost sensor; cooperative service'),('retain human observation skills during automation','human in the loop; decision support; manual verification; training feedback')]
def read(z,n): return list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
def save(n,rows):
 with (P/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def words(x):return re.findall(r'[\w-]{2,}',x.lower())
with zipfile.ZipFile(F) as z:
 records=[]; manifest=json.loads(z.read('manifest.json'))
 for name,typ in [('publications_2006_2025.csv','article'),('patents_2006_2025.csv','patent')]:
  raw=z.read(name); assert hashlib.sha256(raw).hexdigest()==manifest['outputs']['publications' if typ=='article' else 'patents']['sha256']
  for i,r in enumerate(read(z,name),1):
   keys=['DOI','WoS_ID','Scopus_ID','PMID'] if typ=='article' else ['Primary_Pub_Number','PATENTSCOPE_App_Id','Application_Number','Lens_ID']
   extras=['Author_Keywords','Keywords_Plus'] if typ=='article' else ['IPC_Classifications','CPC_Classifications','PATENTSCOPE_IPC']
   records.append(dict(row_id=f'{typ}:{i}',source_id=next((r[k] for k in keys if r.get(k)),''),document_type=typ,year=r['Year'],title=r['Title'],abstract=r['Abstract'],extra=' '.join(r.get(k,'') for k in extras)))
assert len(records)==4833
with A.open(encoding='utf-8-sig',newline='') as f: bench=list(csv.DictReader(f))
qs=[{'TC':b['problem_id'],'baseline_query':b['problem_statement'],'mechanism_target':target,'mechanism_terms':terms,'mechanism_query':target+' '+terms} for b,(target,terms) in zip(bench,queries)]
assert len(qs)==26;save('E3_query_table_exploratory.csv',qs)
texts=[' '.join([r['title']]*3+[r['abstract'],r['extra']]) for r in records]
vec=TfidfVectorizer(tokenizer=words,token_pattern=None,ngram_range=(1,2),sublinear_tf=True,smooth_idf=True,norm='l2',lowercase=False,dtype=np.float32)
start=time.time();X=vec.fit_transform(texts);print('TF-IDF',X.shape,X.nnz,flush=True)
def phrase_hits(text,terms):
 t=' '+' '.join(words(text))+' ';return [s for s in terms.split('; ') if ' '+' '.join(words(s))+' ' in t]
def score_arms(method,latent=None,svd=None):
 out=[];stats=[]
 for q in qs:
  ar={}
  for arm,query in [('baseline',q['baseline_query']),('mechanism',q['mechanism_query'])]:
   v=vec.transform([query]);lex=(X@v.T).toarray().ravel();lr=np.argsort(-lex,kind='stable')
   if method=='hybrid':
    lv=normalize(svd.transform(v));ls=(latent@lv.T).ravel();rr=np.argsort(-ls,kind='stable');fused={}
    for order in [lr[:50],rr[:50]]:
     for rank,i in enumerate(order,1):fused[int(i)]=fused.get(int(i),0)+1/(60+rank)
    ids=sorted(fused,key=lambda i:(-fused[i],i))[:10]
   else:ids=lr[:10].tolist();ls=None;fused={}
   ar[arm]=ids
   for rank,i in enumerate(ids,1):
    r=records[i];h=phrase_hits(r['title']+' '+r['abstract'],q['mechanism_terms']);out.append({'TC':q['TC'],'arm':arm,'rank':rank,**r,'mechanism_phrase_hits':' | '.join(h),'phrase_match':int(bool(h)),'lexical_score':float(lex[i]),'latent_score':float(ls[i]) if ls is not None else '', 'rrf':fused.get(i,'')})
  a,b=ar['baseline'],ar['mechanism'];ov=len(set(a)&set(b));u=out[-20:];h=[sum(r['phrase_match'] for r in u if r['arm']==arm) for arm in ['baseline','mechanism']];stats.append(dict(TC=q['TC'],overlap=ov,jaccard=ov/(20-ov),baseline_phrase_matches=h[0],mechanism_phrase_matches=h[1],delta=h[1]-h[0]))
 save(f'E3_{method}_ranked_520.csv',out);save(f'E3_{method}_comparison_26.csv',stats)
 print(method,'overlap',sum(s['overlap'] for s in stats)/26,'phrase hits',sum(s['baseline_phrase_matches'] for s in stats),sum(s['mechanism_phrase_matches'] for s in stats),flush=True)
score_arms('lexical');print('fitting SVD',flush=True)
meta={'status':'executed exploratory query comparison, not independent relevance validation','corpus_rows':len(records),'corpus_file_sha256':hashlib.sha256(F.read_bytes()).hexdigest(),'query_table_sha256':hashlib.sha256((P/'E3_query_table_exploratory.csv').read_bytes()).hexdigest(),'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'dtype':'float32','tfidf_shape':list(X.shape),'svd_components':384,'random_state':42,'channels_top_k':50,'rrf_k':60,'final_k':10,'note':'phrase diagnostic is query-dependent and not expert direct-support P@10; not a replication of historical rankings'}
(P/'E3_execution_metadata.json').write_text(json.dumps({**meta,'executed':'lexical only; hybrid not yet completed'},indent=2))
with threadpool_limits(limits=2):
 svd=TruncatedSVD(n_components=384,random_state=42);latent=normalize(svd.fit_transform(X));print('SVD done',time.time()-start,flush=True);score_arms('hybrid',latent,svd)
(P/'E3_execution_metadata.json').write_text(json.dumps({**meta,'executed':'lexical and hybrid','elapsed_seconds':time.time()-start},indent=2))
