"""Exercise the real local HTTP servers, save JSON evidence and optional screenshots."""
import os,sys,subprocess,time,json
from pathlib import Path
import httpx
R=Path(__file__).resolve().parent/'results'
R.mkdir(exist_ok=True); (R/'figures').mkdir(exist_ok=True)
def wait(client,url):
    for _ in range(60):
        try:
            res=client.get(url)
            if res.status_code==200:return res
        except httpx.HTTPError: pass
        time.sleep(1)
    raise RuntimeError('Service did not become ready: '+url)
def main():
    root=R.parent
    env=dict(os.environ,STREAMLIT_BROWSER_GATHER_USAGE_STATS='false')
    logs=[open(R/'api_server.log','w'),open(R/'streamlit_server.log','w')]
    procs=[]
    try:
        procs.append(subprocess.Popen([sys.executable,'-m','uvicorn','api:app','--host','127.0.0.1','--port','8000'],cwd=root,env=env,stdout=logs[0],stderr=subprocess.STDOUT))
        procs.append(subprocess.Popen([sys.executable,'-m','streamlit','run','app.py','--server.address','127.0.0.1','--server.port','8501','--server.headless','true'],cwd=root,env=env,stdout=logs[1],stderr=subprocess.STDOUT))
        with httpx.Client(timeout=60,trust_env=False) as c:
            wait(c,'http://127.0.0.1:8000/health')
            stream=wait(c,'http://127.0.0.1:8501/_stcore/health')
            resp=c.get('http://127.0.0.1:8000/recommend/1?model=hybrid&level=100&k=10')
            resp.raise_for_status(); data=resp.json(); (R/'api_response.json').write_text(json.dumps(data,indent=2))
            bad=c.get('http://127.0.0.1:8000/recommend/99999')
            badk=c.get('http://127.0.0.1:8000/recommend/1?k=0')
            evidence=dict(api_status=resp.status_code,streamlit_status=stream.status_code,recommendations=len(data['recommendations']),invalid_id_status=bad.status_code,invalid_k_status=badk.status_code)
            assert evidence==dict(api_status=200,streamlit_status=200,recommendations=10,invalid_id_status=404,invalid_k_status=422)
            (R/'live_test.json').write_text(json.dumps(evidence,indent=2))
            print(evidence,flush=True)
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
                page=browser.new_page(viewport={'width':1400,'height':1040},device_scale_factor=1)
                page.goto('http://127.0.0.1:8501/',wait_until='domcontentloaded',timeout=60000)
                page.get_by_text('Recommended for user 1',exact=True).wait_for(timeout=90000)
                page.locator('.movie').first.wait_for(timeout=30000);page.screenshot(path=str(R/'figures/streamlit_demo.png'),full_page=True)
                page.goto('http://127.0.0.1:8000/docs',wait_until='networkidle',timeout=30000)
                page.screenshot(path=str(R/'figures/api_docs.png'),full_page=True)
                browser.close()
                print('Browser screenshots saved.',flush=True)
        except Exception as ex:
            print('Optional browser screenshot unavailable:',ex,flush=True)
    finally:
        for proc in procs: proc.terminate()
        for proc in procs:
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill()
        for log in logs: log.close()
if __name__=='__main__':main()
