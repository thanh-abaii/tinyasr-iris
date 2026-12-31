"""Independent two-arm offline batch reproducer; no Flow code/recordings bundled.
Copyright 2026 Dao Trung Thanh (Uncle Dao), Apache-2.0.
"""
import argparse,hashlib,json,math,msvcrt,os,pathlib,queue,statistics,subprocess,threading,time,unicodedata
import psutil
from prepare import rows,sha,verify,PCM_MAP_SHA,ASSETS
DIAGNOSTIC={
"10057024225045006889.wav","10072308967409148015.wav","10078277432407694754.wav","10093159547857080890.wav","1015279164912843543.wav","1015563747297542961.wav","10169179696365895477.wav","10185666587391780903.wav","10188670312101823236.wav","1020360004532126324.wav","11806133943011932690.wav","5879973784063013669.wav","6277662445731001268.wav"}
def norm(s):
 return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in unicodedata.normalize("NFC",s).lower()).split())
def edit_distance(a,b):
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  cur=[i]
  for j,y in enumerate(b,1):cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
  prev=cur
 return prev[-1]
def edits(r,h):
 a,b=norm(r),norm(h)
 return [edit_distance(a.split(),b.split()),len(a.split()),edit_distance(a.replace(" ",""),b.replace(" ","")),len(a.replace(" ",""))]
def text_hash(s):return hashlib.sha256(s.encode("utf-8")).hexdigest()
def put(path,x):
 with path.open("a",encoding="utf-8") as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
def load(path):return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
def available():return psutil.virtual_memory().available/2**20
def metric(proc):
 m=proc.memory_info();c=proc.cpu_times();return m.rss,m.peak_wset,c.user+c.system
def percentile(v,p):
 v=sorted(v);return v[max(0,math.ceil(len(v)*p)-1)] if v else None
class Worker:
 def __init__(self,mode,args,log):
  self.start=time.perf_counter();self.log=log.open("x",encoding="utf8")
  env=os.environ.copy()
  env.pop("TINYASR_IRIS_CACHE_DIR",None)
  if mode=="iris":
   cache=(args.run/"cache").resolve();cache.mkdir(exist_ok=True)
   env["TINYASR_IRIS_CACHE_DIR"]=str(cache)
  self.p=subprocess.Popen([str(args.exe.resolve()),mode,str(args.models.resolve()),str((args.data/"pcm-f32-v1").resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding="utf8",bufsize=1,env=env,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
  self.process=psutil.Process(self.p.pid);self.q=queue.Queue();self.first=True;self.had_encoder=False
  def read():
   for line in self.p.stdout:self.q.put(line.rstrip("\r\n"))
   self.q.put(None)
  threading.Thread(target=read,daemon=True).start()
 def line(self,tag):
  try:r=self.q.get(timeout=150)
  except queue.Empty:raise RuntimeError("worker output timeout")
  if r is None or not r.startswith(tag+"\t"):raise RuntimeError("worker error/protocol")
  return r.split("\t")
 def ready(self):
  v=self.line("READY")
  return {"vk_init_us":int(v[1]),"model_load_us":int(v[2]),"process_ready_us":int((time.perf_counter()-self.start)*1e6)}
 def one(self,r):
  old=metric(self.process);start=time.perf_counter()
  self.p.stdin.write(f"{r[1]}\t{r[5]}\n");self.p.stdin.flush()
  v=self.line("RESULT");stop=time.perf_counter()
  if len(v)!=7 or v[1]!=r[1]:raise RuntimeError("unexpected result")
  text=bytes.fromhex(v[6]).decode("utf8");rss,peak,cpu=metric(self.process)
  out={"id":r[1],"samples":int(r[5]),"us":int(v[2]),"enc_us":int(v[3]),"calls":int(v[4]),"frames":int(v[5]),"rss":rss,"peak_ws":peak,"cpu_s":max(0,cpu-old[2]),"host_elapsed_s":stop-start,"first":self.first,"warm_before":self.had_encoder,"launch_first_us":int((stop-self.start)*1e6) if self.first else None,"text_sha256":text_hash(text),"normalized_sha256":text_hash(norm(text)),"edits":edits(r[2],text),"status":"ok","empty":not bool(text.strip())}
  self.first=False;self.had_encoder|=out["calls"]>0
  return out
 def close(self):
  try:
   if self.p.stdin:self.p.stdin.close()
   try:self.p.wait(timeout=10)
   except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
  finally:self.log.close()
  return self.p.returncode
def summarize(result,expected):
 by={v:{r["id"]:r for r in result if r["mode"]==v} for v in ["cpu","iris"]};summary={}
 for v,a in by.items():
  ok=[r for r in a.values() if r["status"]=="ok"]
  w,n,c,m=[sum(r["edits"][k] for r in ok) for k in range(4)]
  audio=sum(r["samples"] for r in ok)/16000;secs=sum(r["us"] for r in ok)/1e6
  warm=[r for r in ok if r["warm_before"]]
  summary[v]={"attempted":len(a),"success":len(ok),"missing":expected-len(a),"errors":len(a)-len(ok),"empty":sum(r["empty"] for r in ok),"audio_s":audio,"inference_s":secs,"rtf":secs/audio if audio else None,"throughput_x":audio/secs if secs else None,"encoder_s":sum(r["enc_us"] for r in ok)/1e6,"warm_p50_ms":percentile([r["us"]/1e3 for r in warm],.5),"warm_p95_ms":percentile([r["us"]/1e3 for r in warm],.95),"peak_ws_mib":max((r["peak_ws"]/2**20 for r in ok),default=None),"word_edits":w,"ref_tokens":n,"wer":w/n*100 if n else None,"char_edits":c,"ref_chars":m,"cer":c/m*100 if m else None}
 ids=by["cpu"].keys()&by["iris"].keys()
 paired=[(by["cpu"][k],by["iris"][k]) for k in ids if by["cpu"][k]["status"]==by["iris"][k]["status"]=="ok"]
 summary["paired"]={"matched":len(paired),"exact":sum(c["text_sha256"]==i["text_sha256"] for c,i in paired),"iris_faster":sum(i["us"]<c["us"] for c,i in paired)}
 return summary
def main(a):
 a.run=a.run.resolve();a.run.mkdir(parents=True,exist_ok=True)
 lock=(a.run/"lock").open("a+b");lock.seek(0,2)
 if not lock.tell():lock.write(b"x");lock.flush()
 lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 data=rows(a.data)
 ids={x[0]:x[1] for line in (a.data/"pcm-sha256-v1.tsv").read_text().splitlines() if (x:=line.split("\t"))}
 verify(a.data/"pcm-sha256-v1.tsv",PCM_MAP_SHA)
 if set(ids)!={r[1] for r in data}:raise ValueError("PCM ID mismatch")
 for r in data:
  if a.smoke and r[1] not in DIAGNOSTIC:continue
  verify(a.data/"pcm-f32-v1"/(r[1][:-4]+".f32"),ids[r[1]],int(r[5])*4)
 for name,(_,_,size,digest) in ASSETS.items():verify(a.models/name,digest,size)
 if a.smoke:
  bylen=sorted(data,key=lambda r:(int(r[5]),r[1]))
  selected={bylen[0][1],bylen[len(data)//2][1],bylen[-1][1]}
  selected.update([r[1] for r in data if r[1] not in DIAGNOSTIC and r[1] not in selected][:3])
  if len(selected)!=6:raise ValueError('expected six smoke recordings')
  data=[r for r in data if r[1] in selected]
  for r in data:verify(a.data/"pcm-f32-v1"/(r[1][:-4]+".f32"),ids[r[1]],int(r[5])*4)
 k=1 if a.smoke else 12
 desc={"protocol":"two-arm-reproducer-v1","smoke":a.smoke,"exe_sha256":sha(a.exe),"controller_sha256":sha(pathlib.Path(__file__)),"pcm_map":PCM_MAP_SHA,"ids": [r[1] for r in data],"threads":2}
 d=a.run/"frozen.json"
 if d.exists() and json.loads(d.read_text())!=desc:raise ValueError("fingerprint drift")
 if not d.exists():d.write_text(json.dumps(desc,indent=2),encoding="utf8")
 logs=a.run/"results.jsonl";prior=load(logs);done={(r["mode"],r["id"]) for r in prior}
 if len(done)!=len(prior):raise ValueError("duplicate checkpoint keys")
 for b in range(k):
  block=data[len(data)*b//k:len(data)*(b+1)//k]
  modes=("cpu","iris") if b%6<3 else ("iris","cpu") # same relative order as original 12 blocks
  for mode in modes:
   pending=[r for r in block if (mode,r[1]) not in done]
   if not pending:continue
   if available()<1536:raise RuntimeError("resource guard: low RAM; resume same run when available")
   group=f"{b:02d}-{mode}-{time.time_ns()}";w=Worker(mode,a,a.run/(group+".stderr.txt"))
   try:
    put(a.run/"events.jsonl",{"group":group,"mode":mode,"ready":w.ready()})
    for r in pending:
     if available()<1024:raise RuntimeError("resource guard: resume same frozen run")
     try:result=w.one(r)
     except Exception as ex:
      put(a.run/"events.jsonl",{"group":group,"failed_attempt":r[1],"error":str(ex)});raise
     put(logs,dict(result,mode=mode,block=b,group=group));done.add((mode,r[1]))
   finally:
    code=w.close();put(a.run/"events.jsonl",{"group":group,"exit":code})
   if code!=0:raise RuntimeError(f"worker close {code}")
   print(b,mode,len(done),"/",len(data)*2,flush=True)
 final=load(logs);report=summarize(final,len(data))
 if a.reference_results:
  reference={(("iris" if r["variant"]=="opt" else r["variant"]),r["id"]):r for r in load(a.reference_results) if r["variant"] in ("cpu","opt") and r["status"]=="ok"}
  report["official_comparison"]={"compared":len(final),"exact_text":sum(text_hash(reference[(r["mode"],r["id"])]["hyp"])==r["text_sha256"] for r in final),"same_calls_frames":sum((reference[(r["mode"],r["id"])]["calls"],reference[(r["mode"],r["id"])]["frames"])==(r["calls"],r["frames"]) for r in final)}
 print(json.dumps(report,indent=2))
 if len(done)!=2*len(data):raise RuntimeError("incomplete")
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,default=pathlib.Path(".lab/fleurs"));p.add_argument("--models",type=pathlib.Path,default=pathlib.Path(".lab/models"));p.add_argument("--exe",type=pathlib.Path,default=pathlib.Path(".lab/target/release/iris-repro.exe"));p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--smoke",action="store_true");p.add_argument("--reference-results",type=pathlib.Path);main(p.parse_args())
