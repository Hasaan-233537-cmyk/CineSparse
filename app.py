"""Run with: python -m streamlit run app.py"""
import pandas as pd
import streamlit as st
from recommender import engine,ROOT
st.set_page_config(page_title='CineSparse | Movie discovery',page_icon='🎬',layout='wide')
st.markdown("""<style>
.stApp{background:#10151e;color:#e5edf5}
[data-testid="stSidebar"]{background:#192333}
[data-testid="stMetricValue"]{color:#80decb}
h1,h2,h3{color:#e9f1f8}
[data-testid="stCaptionContainer"]{color:#a5b4c5}
.movie{border:1px solid #354358;border-radius:12px;padding:15px 17px;margin:7px 0;background:#192332;min-height:100px}
.movie .rank{color:#81dec9;font-size:13px;letter-spacing:.1em}
.movie .name{color:#f0f4f8;font-size:19px;font-weight:650}
.movie .meta{color:#a7bdcc;font-size:13px;margin-top:6px}
</style>""",unsafe_allow_html=True)
st.title('CineSparse')
st.caption('Movie discovery • CS455 deep learning research demo')
try: rec=st.cache_resource(engine)()
except (FileNotFoundError,ValueError) as e:
    st.error(f'Dataset not available: {e}. Copy movies.dat, ratings.dat and users.dat into data/.');st.stop()
names={'hybrid':'Hybrid NeuMF','neumf':'NeuMF','mf':'Matrix Factorization','popular':'Most Popular'}
with st.sidebar:
    st.header('Recommendation controls')
    user=int(st.number_input('MovieLens user ID',min_value=int(rec.data.user_ids.min()),max_value=int(rec.data.user_ids.max()),value=1,step=1))
    mode=st.selectbox('Model',['hybrid','neumf','mf','popular'],format_func=names.get)
    level=st.select_slider('Training data retained',options=[10,25,50,100],value=100,format_func=lambda x:f'{x}%')
    st.caption('Each deployment model uses seed 42. Known training-history movies are excluded.')
    st.markdown('---')
    st.caption('MovieLens 1M · GroupLens\n\nResearch demonstration only')
try:
    result=rec.recommend(user,mode,level,10)
except (FileNotFoundError,ValueError,KeyError) as e:
    st.error(str(e));st.stop()
if result['model']!=mode: st.warning('No positive training history; the most-popular fallback is used.')
c1,c2,c3=st.columns(3)
c1.metric('Catalogue',f'{rec.data.n_items:,}')
c2.metric('Full positive history',result['history_positives'])
c3.metric('Training retained',f'{level}%')
tab1,tab2=st.tabs(['Your top 10','Experimental results'])
with tab1:
    st.subheader(f'Recommended for user {user}')
    st.caption(f'{names[result["model"]]} · Ranked by {result["score_type"].replace("_"," ")}; scores are not calibrated probabilities.')
    import html
    for j in range(0,10,2):
        cols=st.columns(2)
        for col,item in zip(cols,result['recommendations'][j:j+2]):
            col.markdown(f'<div class="movie"><div class="rank">#{item["rank"]:02d}</div><div class="name">{html.escape(item["title"])}</div><div class="meta">{html.escape(" · ".join(item["genres"]))}</div></div>',unsafe_allow_html=True)
    with st.expander('View numerical scores'):
        st.dataframe(pd.DataFrame(result['recommendations']),hide_index=True,width='stretch')
with tab2:
    st.subheader('Full-catalogue test performance')
    f=ROOT/'results/test_metrics.csv'
    if f.exists():
        d=pd.read_csv(f); d=d[d['mode'].isin(names)].copy();d['model']=d['mode'].map(names)
        metric=st.selectbox('Metric',['ndcg','recall','coverage'],format_func={'ndcg':'NDCG@10','recall':'Recall@10','coverage':'Catalogue coverage'}.get)
        agg=d.groupby(['level','model'])[metric].mean().unstack()
        st.line_chart(agg)
        st.dataframe(d.groupby(['level','model'])[['recall','ndcg','coverage']].mean().reset_index(),hide_index=True,width='stretch')
        st.caption('Reduced levels are means over three seeds. Full-catalogue evaluation uses fixed held-out positive items and unseen movies.')
    else: st.info('Experimental results will appear after training and evaluation.')
