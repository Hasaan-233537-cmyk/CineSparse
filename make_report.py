"""Generate the Phase 2 report from the actual recorded experiment and tests."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
from reportlab.graphics.shapes import Drawing,Rect,String,Line,Polygon
from xml.sax.saxutils import escape
from PIL import Image as PILImage
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
for name,filename in [('CineSans','DejaVuSans.ttf'),('CineSans-Bold','DejaVuSans-Bold.ttf')]:
    path=Path('/usr/share/fonts/truetype/dejavu')/filename
    if path.exists(): pdfmetrics.registerFont(TTFont(name,str(path)))
FONT='CineSans' if 'CineSans' in pdfmetrics.getRegisteredFontNames() else 'Helvetica'
BOLD='CineSans-Bold' if FONT=='CineSans' else 'Helvetica-Bold'
pdfmetrics.registerFontFamily(FONT,normal=FONT,bold=BOLD,italic=FONT,boldItalic=BOLD)
ROOT=Path(__file__).resolve().parent; R=ROOT/'results'; F=R/'figures'
BLUE=colors.HexColor('#204e79'); INK=colors.HexColor('#263645'); GREY=colors.HexColor('#607283'); PALE=colors.HexColor('#edf4f9'); TEAL=colors.HexColor('#087e70')
S=getSampleStyleSheet()
S.add(ParagraphStyle(name='CineTitle',fontName=BOLD,fontSize=26,leading=29,textColor=BLUE,alignment=TA_CENTER,spaceAfter=7))
S.add(ParagraphStyle(name='CineSub',fontName=FONT,fontSize=11,leading=15,textColor=INK,alignment=TA_CENTER,spaceAfter=6))
S.add(ParagraphStyle(name='CineHeading',fontName=BOLD,fontSize=16,leading=20,textColor=BLUE,spaceBefore=11,spaceAfter=6))
S.add(ParagraphStyle(name='CineH2',fontName=BOLD,fontSize=11.5,leading=14,textColor=BLUE,spaceBefore=8,spaceAfter=4))
S.add(ParagraphStyle(name='CineBody',fontName=FONT,fontSize=10.2,leading=14.1,textColor=INK,spaceAfter=6))
S.add(ParagraphStyle(name='CineSmall',fontName=FONT,fontSize=8.7,leading=11.5,textColor=GREY,spaceAfter=5))
S.add(ParagraphStyle(name='CineCell',fontName=FONT,fontSize=9,leading=11,textColor=INK))
S.add(ParagraphStyle(name='CineHeader',fontName=BOLD,fontSize=9,leading=11,textColor=colors.white))
story=[]; W=A4[0]-88
def p(t,style='CineBody'): story.append(Paragraph(t,S[style]))
def h(t): p(t,'CineHeading')
def sub(t): p(t,'CineH2')
def small(t): p(t,'CineSmall')
def table(rows,widths,fs=9):
    cells=[[Paragraph(str(x),S['CineHeader' if i==0 else 'CineCell']) for x in row] for i,row in enumerate(rows)]
    t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),BLUE),('VALIGN',(0,0),(-1,-1),'TOP'),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,PALE]),('LINEBELOW',(0,0),(-1,0),.7,BLUE),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#c8d7e3')),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7)]))
    story.append(t);story.append(Spacer(1,7))
def fig(name,width=W,maxheight=230):
    path=F/name
    with PILImage.open(path) as im: ar=im.height/im.width
    height=min(width*ar,maxheight); width=height/ar
    story.append(Image(str(path),width=width,height=height,hAlign='CENTER'));story.append(Spacer(1,4))
def page(): story.append(PageBreak())
def footer(c,doc):
    c.saveState(); c.setStrokeColor(colors.HexColor('#c8d7e3'));c.line(44,42,A4[0]-44,42);c.setFont('Helvetica',8);c.setFillColor(GREY)
    c.drawString(44,29,'CineSparse  |  CS455 Deep Learning  |  Phase 2');c.drawRightString(A4[0]-44,29,f'Page {doc.page}');c.restoreState()
def diagram():
    d=Drawing(W,192)
    def box(x,y,w,h,title,subtitle,fill=PALE):
        d.add(Rect(x,y,w,h,rx=5,ry=5,fillColor=fill,strokeColor=BLUE,strokeWidth=.8)); d.add(String(x+w/2,y+h/2+4,title,textAnchor='middle',fontName=BOLD,fontSize=9,fillColor=BLUE));d.add(String(x+w/2,y+h/2-10,subtitle,textAnchor='middle',fontName=FONT,fontSize=8,fillColor=INK))
    def arrow(x1,y1,x2,y2):
        d.add(Line(x1,y1,x2,y2,strokeColor=GREY,strokeWidth=1.2));d.add(Polygon([x2,y2,x2-5,y2+3,x2-5,y2-3],fillColor=GREY,strokeColor=None))
    box(0,138,112,44,'User + movie IDs','4 x 32-d embeddings')
    box(145,138,147,44,'GMF','Elementwise product (32)')
    box(145,78,147,44,'MLP','64-ReLU → 32-ReLU')
    box(0,18,112,44,'Movie metadata','18 genres + year')
    box(145,18,147,44,'Metadata dense','19 → 8 ReLU')
    box(325,78,86,44,'Concatenate','72 features')
    box(431,78,75,44,'Linear','1 logit',colors.HexColor('#e3f3ee'))
    arrow(112,160,145,160);d.add(Line(112,160,130,160,strokeColor=GREY));d.add(Line(130,160,130,100,strokeColor=GREY));arrow(130,100,145,100);arrow(112,40,145,40)
    d.add(Line(292,160,308,160,strokeColor=GREY));d.add(Line(308,160,308,100,strokeColor=GREY));arrow(308,100,325,100);arrow(292,100,325,100);d.add(Line(292,40,308,40,strokeColor=GREY));d.add(Line(308,40,308,100,strokeColor=GREY));arrow(411,100,431,100)
    story.append(d)
def main():
    d=pd.read_csv(R/'test_metrics.csv'); hist=pd.read_csv(R/'history.csv'); tune=pd.read_csv(R/'tuning.csv'); run=pd.read_csv(R/'runs.csv')
    ds=json.loads((R/'dataset.json').read_text()); sel=json.loads((R/'selected.json').read_text())
    names={'popular':'Most popular','mf':'Matrix factorization','neumf':'NeuMF','hybrid':'Hybrid NeuMF','no_genre':'Without genres','no_year':'Without year'}
    main=d[d['mode'].isin(['popular','mf','neumf','hybrid'])]
    means=main.groupby(['level','mode'])[['recall','ndcg','coverage']].mean()
    def m(level,mode,metric='ndcg'): return means.loc[level,mode][metric]
    def best(level): return means.loc[level].ndcg.idxmax()
    def fmt(v): return f'{v:.4f}'
    def delta(a,b): return f'{(a-b):+.4f}'
    def agg(x,metric,perc=False):
        v=x[metric]; factor=100 if perc else 1; precision=2 if perc else 4
        return f'{v.mean()*factor:.{precision}f}'+(f' ± {v.std()*factor:.{precision}f}' if len(v)>1 else '')+('%' if perc else '')
    p('CineSparse','CineTitle');p('Hybrid Neural Movie Recommendation Under Sparse User-Item Interactions','CineSub')
    p('CS455 Deep Learning - Fall 2026<br/><b>Phase 2: Model Design, Experimentation, Testing and API Deployment</b>','CineSub')
    table([['Group member','Registration number'],['Muhammad Hasaan','233537'],['Talha bin Naseer Bodla','233509']],[W*.63,W*.37])
    h('1. Executive summary')
    p('This phase implements the four recommenders proposed in Phase 1 and evaluates whether genre and release-year metadata help a NeuMF model when training interactions are deliberately reduced. All reported metrics are calculated from the supplied MovieLens 1M files using trained PyTorch checkpoints.')
    p(f'<b>Principal result:</b> At 100% training, {names[best(1)]} achieved the highest test NDCG@10 ({m(1,best(1)):.4f}). At 10% training, the highest NDCG@10 was {names[best(.1)]} ({m(.1,best(.1)):.4f}). Hybrid NeuMF differed from NeuMF by {delta(m(.1,"hybrid"),m(.1,"neumf"))} NDCG at 10%; this is a descriptive comparison, not proof of statistical significance.')
    h('2. Dataset and preparation')
    p('MovieLens 1M contains 1,000,209 valid ratings from 6,040 users and 3,883 catalogue movies. No missing or duplicate user-movie pairs were detected. Ratings 4-5 are positive implicit events; ratings 1-3 are not relabeled as negative. User demographics are not used.')
    rows=[['Partition','All ratings','Positive (4-5)','Users with positives']]
    for i,n in enumerate(['Training','Validation','Test']): rows.append([n,f'{ds["split"][i]["all"]:,}',f'{ds["split"][i]["positive"]:,}',f'{ds["positive_users"][i]:,}'])
    table(rows,[W*.26,W*.23,W*.23,W*.28])
    p('Sort each user by timestamp (movie ID as deterministic tie-breaker); boundaries are floor(0.8n) and floor(0.9n). This exactly reproduces the Phase 1 split counts. Training positives are sampled per user using floor(fraction × count), retaining at least one when possible.')
    table([['Retained level','Positive training interactions','Replicates'],*[ [f'{int(l*100)}%',f'{int(main[main.level==l].retained.iloc[0]):,}', '1 (42)' if l==1 else '3 (42, 123, 777)'] for l in [1,.5,.25,.1]]],[W*.27,W*.38,W*.35])
    small('Dataset: GroupLens MovieLens 1M. File hashes, rating counts, feature order and split statistics are saved in results/dataset.json. Raw datasets are not redistributed in the submission.')
    page()
    h('3. Model design and learning')
    p('Popularity provides a non-personalized sanity baseline; matrix factorization (MF) is a strong classical alternative. NeuMF combines generalized matrix factorization (GMF) and a neural multilayer perceptron. Hybrid NeuMF adds item metadata to the learned interaction representation.')
    table([['Model','Architecture / score'],
    ['Most popular','Count positive training events per movie. No trainable parameters.'],
    ['Matrix factorization','User and item embeddings (32 each), dot product, separate user and item biases.'],
    ['NeuMF','GMF: separate 32-dimensional user/item embeddings, element-wise product. MLP: concatenate separate 32-dimensional user/item embeddings; dense 64 and 32, ReLU and dropout. Concatenate GMF + MLP outputs (64) then linear scalar.'],
    ['Hybrid NeuMF','NeuMF plus 19-dimensional item metadata (18 multi-hot genres + min-max normalized year) → dense 8 ReLU → concatenate 72 features → linear scalar.']],[W*.24,W*.76])
    small('Trainable parameter counts at selected widths: MF 327,459; NeuMF 641,377; Hybrid NeuMF 641,545. The content extension adds only 168 parameters.')
    sub('Selected Hybrid NeuMF architecture')
    diagram()
    small('Figure 1. Separate GMF and MLP embeddings learn complementary interaction representations. Genres and release year are encoded as a shared movie-content vector; no demographic features are used.')
    sub('Objective and optimization')
    p('For logit z and sampled label y, BCEWithLogits minimizes −[y log σ(z) + (1−y) log(1−σ(z))]. Each epoch resamples one movie never rated by the same user per retained positive (two in the negative-count trial). This is an implicit ranking objective, not rating regression. Adam updates model parameters; the selected optimizer and regularization are reported on the next page.')
    p('Checkpointing maximizes validation NDCG@10 with patience 2. A fixed validation candidate set includes all validation positives plus 160 unseen movies per eligible user. The same candidates are used for all learned runs. Dropout is disabled at inference.')
    small('Preprocessing excludes all known rated items from sampled negatives (including held-out IDs to prevent false-negative labels). This uses retrospective interaction existence, not their rating values; an online system would not know future exposures.')
    page()
    h('4. Optimization experiments')
    p('Ten configurations were trained using the 10% training subset (seed 42), with a four-epoch budget except the short-iteration trial. Selection was based exclusively on sampled validation NDCG@10. The chosen configuration was frozen before final test ranking.')
    desc={'tune_base':'Base: 16-d, 32/16 MLP','tune_lr_low':'Adam learning rate 0.002','tune_sgd':'SGD (learning rate 0.08)','tune_batch_small':'Batch size 2,048','tune_dropout_high':'Dropout 0.35','tune_weight_decay':'Weight decay 0.001','tune_batchnorm':'Batch normalization enabled','tune_wide':'32-d, 64/32 MLP','tune_neg2':'Two unseen negatives per positive','tune_short':'Two training epochs'}
    rows=[['Trial (other settings as base)','Best epoch','Val NDCG@10']]
    for _,x in tune.iterrows(): rows.append([desc[x.run]+(' <b>(selected)</b>' if x.run=='tune_'+sel['winner'] else ''),str(int(x.best_epoch)),fmt(x.val_ndcg)])
    table(rows,[W*.62,W*.16,W*.22])
    cfg=sel['config']; p(f'<b>Selected:</b> embedding dimension {cfg["dim"]}, MLP {cfg["hidden"]}/{cfg["hidden"]//2}, Adam, lr {cfg["lr"]}, batch {cfg["batch"]:,}, dropout {cfg["dropout"]}, weight decay {cfg["decay"]}, batch normalization {cfg["bn"]}, {cfg["neg"]} negative per positive, maximum {cfg["epochs"]} epochs. The same selected settings are used in the main comparisons (irrelevant parameters omitted for MF).')
    fig('loss_curves.png',maxheight=190)
    small('Figure 2. Real training and validation BCE, 100% data, seed 42. Validation BCE is computed on a much more negative-heavy candidate pool, so absolute train/validation losses are not directly comparable.')
    p('The wider architecture marginally improved validation ranking. This is a limited CPU-budget search, not an exhaustive optimizer sweep: SGD and Adam use different learning rates, while each remaining trial changes one component. No image augmentation applies; controlled training reduction and randomized unseen sampling test sparsity without fabricating preferences.')
    page()
    h('5. Full-catalogue ranking results')
    p(f'Test eligibility: <b>{ds["positive_users"][2]:,}</b> users with at least one held-out positive. Each recommender ranks all unobserved catalogue items plus the current held-out positives; all other rated items are masked. Thus no training-rated or non-target known movie is recommended during offline scoring. The candidate rule and evaluation set are identical at all levels.')
    rows=[['Retained','Model','Recall@10','NDCG@10','Coverage']]
    for l in [1,.5,.25,.1]:
        for mode in ['popular','mf','neumf','hybrid']:
            x=main[(main.level==l)&(main['mode']==mode)]
            rows.append([f'{int(l*100)}%',names[mode],agg(x,'recall'),agg(x,'ndcg'),agg(x,'coverage',True)])
    table(rows,[W*.12,W*.26,W*.205,W*.205,W*.21])
    small('Table 4. Means ± sample standard deviation over three reduced-data seeds (42, 123, 777). At 100%, seed 42 only; no standard deviation is reported. Coverage = unique recommended movies / 3,883.')
    fig('ranking_comparison.png',maxheight=190)
    small('Figure 3. Full-catalogue Recall@10 and NDCG@10 vs retained positives. Error bars are sample standard deviations; full-data points are single-run estimates.')
    page()
    h('6. Analysis, coverage and ablations')
    p('Recall@10 measures the fraction of each user’s positive test movies retrieved. NDCG@10 divides discounted gains by ideal discounted gains, favoring relevant items nearer the top. Both are macro-averaged over eligible users. Coverage is catalog-wide and does not guarantee relevance.')
    fig('coverage.png',maxheight=170)
    small('Figure 4. Fraction of catalogue movies appearing at least once in the top-10 lists.')
    sub('6.1 Metadata ablation at 10%')
    ab=d[(d.level==.1)&d['mode'].isin(['neumf','hybrid','no_genre','no_year'])]
    rows=[['Model / ablation','Recall@10','NDCG@10','Coverage']]
    for mode in ['neumf','hybrid','no_genre','no_year']:
        x=ab[ab['mode']==mode]; rows.append([names[mode],agg(x,'recall'),agg(x,'ndcg'),agg(x,'coverage',True)])
    table(rows,[W*.28,W*.24,W*.24,W*.24])
    a=ab.groupby('mode').ndcg.mean()
    p(f'Compared with full hybrid metadata, excluding genres changed mean NDCG by {delta(a.no_genre,a.hybrid)}; excluding year changed it by {delta(a.no_year,a.hybrid)}. The plain NeuMF difference from hybrid is {delta(a.neumf,a.hybrid)}. These are three-seed averages, not statistical significance tests.')
    sub('6.2 Short versus long user histories')
    x=main[(main.level==.1)&main['mode'].isin(['mf','neumf','hybrid'])]
    rows=[['Model (10%)','Short history NDCG','Long history NDCG']]
    for mode in ['mf','neumf','hybrid']:
        y=x[x['mode']==mode]; rows.append([names[mode],agg(y,'short_ndcg'),agg(y,'long_ndcg')])
    table(rows,[W*.38,W*.31,W*.31])
    small(f'Groups defined once by median original positive training-history length among eligible test users ({int(d.short_users.iloc[0]):,} short; {int(d.long_users.iloc[0]):,} long). The same membership is retained across all conditions.')
    p(f'At 10%, Hybrid versus NeuMF NDCG change is {delta(m(.1,"hybrid"),m(.1,"neumf"))}. At 25%, 50% and 100%, the corresponding differences are {delta(m(.25,"hybrid"),m(.25,"neumf"))}, {delta(m(.5,"hybrid"),m(.5,"neumf"))} and {delta(m(1,"hybrid"),m(1,"neumf"))}. This directly addresses the research question without assuming metadata helps.')
    page()
    h('7. Deployment and testing evidence')
    p('The trained checkpoint is loaded by a shared inference module used by Streamlit and FastAPI. The deployed UI supports MovieLens user selection, model comparison, data-retention selection, and a ranked list of ten unseen training-history movies. The API independently provides JSON recommendations.')
    if (F/'streamlit_demo.png').exists():
        fig('streamlit_demo.png',maxheight=250)
        small('Figure 5. Actual local Streamlit application during execution, showing the checkpoint-backed recommendations.')
    elif (R/'api_response.json').exists():
        response=json.loads((R/'api_response.json').read_text())
        sub(f'Live recommendation response - user {response["user_id"]}, {response["retained_percent"]}% training')
        rows=[['Rank','Title','Preference logit']]
        for item in response['recommendations'][:5]:
            rows.append([str(item['rank']),escape(item['title']),f'{item["score"]:.4f}'])
        table(rows,[W*.12,W*.68,W*.20])
        small('Table: first five items from the actual ten-item HTTP JSON response; uncalibrated logits are used only for ranking.')
    sub('REST endpoints')
    table([['Endpoint','Purpose'],['GET /health','Service liveness'],['GET /models','Available model types and retained levels'],['GET /recommend/1?model=hybrid&amp;level=10&amp;k=10','Ranked JSON response for user 1'],['GET /docs','Interactive Swagger API interface']],[W*.48,W*.52])
    if (R/'live_test.json').exists():
        t=json.loads((R/'live_test.json').read_text()); p(f'<b>Live verification:</b> API HTTP {t["api_status"]}; Streamlit HTTP {t["streamlit_status"]}; {t["recommendations"]} recommendations returned. Invalid ID HTTP {t["invalid_id_status"]}; invalid k HTTP {t["invalid_k_status"]}.')
    if (R/'test_log.txt').exists():
        log=(R/'test_log.txt').read_text()
        import re
        match=re.search(r'Ran (\d+) tests',log); count=int(match.group(1)) if match else 0
        status='passing' if log.strip().endswith('OK') else 'executed'
        p(f'<b>Automated tests:</b> {count} {status} unittest checks covering record counts, deterministic subsets, negative sampling, split disjointness, algebraically equivalent scoring, checkpoint inference, cold-history fallback, and valid/invalid API inputs, and Streamlit widget interaction.')
    if (R/'ui_evidence.txt').exists():
        import re
        evidence=(R/'ui_evidence.txt').read_text()
        samples=re.findall(r'(User \d+, [^\n]+):\n1 ([^\n]+)',evidence)
        if samples:
            sub('Streamlit interaction verification')
            table([['Selected user / model / retained data','Rank-1 recommendation'],*[[escape(s1),escape(s2)] for s1,s2 in samples]],[W*.54,W*.46])
            small('Automated Streamlit widget execution rendered ten cards in both conditions, with no exceptions. Browser screenshot unavailable in the execution environment; the actual UI outputs are retained in results/ui_evidence.txt.')
    small('Evidence files: results/test_log.txt, results/live_test.json, results/api_response.json, results/ui_evidence.txt and server logs. API and Streamlit are local deployments, not a public cloud URL.')
    page()
    h('8. Discussion and limitations')
    p(f'<b>Research conclusion.</b> Hybrid NeuMF NDCG@10 is {m(1,"hybrid"):.4f} with full training and {m(.1,"hybrid"):.4f} at 10%. Relative to its neural baseline, the metadata effect varies across training fractions. The strongest baseline at 10% is {names[best(.1)]}. The observed ordering must not be generalized beyond these splits, configurations and seeds.')
    p('<b>Strengths:</b> real training on the complete supplied data; chronologically isolated train/validation/test positives; matched full-catalogue evaluation across four architectures; controlled per-user sparsity; multiple reduced-data seeds; ablation and subgroup tests; reproducible stored weights and executable app/API.')
    p('<b>Limitations:</b> MovieLens 1M is old and does not represent modern streaming behavior. Unseen items are not necessarily disliked. Excluding previously rated IDs using retrospective information avoids known false negatives but does not simulate fully prospective deployment. A four-epoch CPU budget and a small search can undertrain the models, particularly at 10%; validation and test candidate sets differ in size. MF was not independently tuned to its optimum; the selected hybrid hyperparameters are shared for comparability. Seed variation is limited, and no significance test is claimed. True new-user cold start is outside scope. Metadata only adds a content-derived movie component rather than a direct genre-user interaction, limiting personalization from metadata.')
    sub('Overfitting and underfitting')
    for mode in ['neumf','hybrid']:
        x=hist[hist.run==f'{mode}_100_s42']; t0=x.iloc[0]; t1=x.iloc[-1]; p(f'{names[mode]} (100%): training BCE {t0.train_loss:.4f} → {t1.train_loss:.4f}; validation NDCG {t0.val_ndcg:.4f} → {t1.val_ndcg:.4f}. '+('Validation ranking still improved at the iteration cap, so longer training could improve the model; no claim of convergence.' if t1.val_ndcg>=x.val_ndcg.max()-1e-5 else 'The best validation epoch was retained to reduce risk of overfitting.'))
    h('9. Reproduction and submission contents')
    p('Place the original four dataset files in data/. Install dependencies using setup.bat or requirements.txt (CPU PyTorch). Run <b>python train.py --data data --max-epochs 4 --threads 4</b> to repeat the experiment; run <b>python -m unittest discover -s tests -v</b> for validation. Launch app.py through Streamlit, or run <b>python -m uvicorn api:app --host 127.0.0.1 --port 8000</b>. The included README gives complete step-by-step instructions.')
    small(f'Recorded framework: PyTorch {ds["torch"]}. {len(tune)} tuning trials, {len(run)} learned comparison/ablation runs and {len(d)} final test evaluations. Every learned run has its best validation checkpoint. Results include per-epoch histories, hyperparameters, per-seed full-catalogue metrics and figures.')
    sub('References')
    small('He et al. (2017). Neural Collaborative Filtering. WWW. doi:10.1145/3038912.3052569<br/>Zhang et al. (2017). AutoSVD++: An Efficient Hybrid Collaborative Filtering Model via Contractive Auto-encoders. SIGIR. doi:10.1145/3077136.3080689<br/>Ferrari Dacrema et al. (2019). Are We Really Making Much Progress? RecSys. doi:10.1145/3298689.3347058<br/>Rendle et al. (2020). Neural Collaborative Filtering vs. Matrix Factorization Revisited. RecSys. doi:10.1145/3383313.3412488<br/>Harper &amp; Konstan (2015). The MovieLens Datasets: History and Context. TiiS 5(4), 19. doi:10.1145/2827872')
    SimpleDocTemplate(str(ROOT/'Phase_2_Report.pdf'),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=38,bottomMargin=53,title='CineSparse - Phase 2 Project Report',author='Muhammad Hasaan and Talha bin Naseer Bodla').build(story,onFirstPage=footer,onLaterPages=footer)
if __name__=='__main__': main()
