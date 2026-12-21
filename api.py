from typing import Literal
from fastapi import FastAPI, HTTPException, Query
from recommender import engine
app=FastAPI(title='CineSparse Recommendation API',version='2.0',description='Top-k recommendations from trained MovieLens 1M checkpoints. Educational local deployment.')
@app.get('/health')
def health():
    return {'status':'ok'}
@app.get('/models')
def models():
    return {'models':['popular','mf','neumf','hybrid'],'retained_percent':[100,50,25,10],'seed':42}
@app.get('/recommend/{user_id}')
def recommend(user_id:int,model:Literal['popular','mf','neumf','hybrid']='hybrid',level:int=100,k:int=Query(10,ge=1,le=50)):
    if level not in [100,50,25,10]: raise HTTPException(422,'Level must be 100, 50, 25 or 10')
    try: return engine().recommend(user_id,model,level,k)
    except KeyError as e: raise HTTPException(404,str(e)) from e
    except (FileNotFoundError,ValueError) as e: raise HTTPException(503,str(e)) from e
