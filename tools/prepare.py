"""Fetch/verify public pinned artifacts only. No extraction outside destination.
Copyright 2026 Dao Trung Thanh (Uncle Dao), Apache-2.0.
Sources: TelegramMessenger/TinyASR (Apache-2.0), Silero VAD (MIT), Google FLEURS (CC BY 4.0).
"""
import argparse,csv,gzip,hashlib,os,pathlib,re,struct,tarfile,urllib.request

HF="https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/"
FLEURS="https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/vi_vn/"
ASSETS={
 "vi.tzf":(36794068,"57435cb0ccc03aabd571b15fe550dcb5474f7abc75d4e7f541aaa7d5cf6d25fe",41179177,"6c4f2ad58ad6444bae8c636c98d0ed6ef8305f266bac5769d948dcb366ade31f"),
 "silero_vad.onnx":(1936861,"4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",2204103,"f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31")
}
TAR_SIZE=544139865
TAR_SHA="b359261216ef14b8eea159abce794e270c2a0be903218cf1e1e8f7c7c1565b5c"
TSV_SHA="eb744c2be5f677b49c35527d428a4f647294bd0f67abd790c296e91efaaffb93"
PCM_MAP_SHA="9ae024e7cc65539f0eb6f1da946423f0a7559dc492c53c3cff513ceee2ee42a6"
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def verify(p,h,n=None):
 if not p.is_file() or (n is not None and p.stat().st_size!=n) or sha(p)!=h:
  raise ValueError(f"integrity failure: {p.name}")
def fetch(path,url,wanted,size=None):
 if path.exists():verify(path,wanted,size);return
 part=path.with_name(path.name+".partial")
 offset=part.stat().st_size if part.exists() else 0
 if size is not None and offset==size:
  verify(part,wanted,size)
 else:
  headers={"Accept-Encoding":"identity"}
  if offset:headers["Range"]=f"bytes={offset}-"
  with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=90) as res:
   if offset:
    if res.status!=206 or not re.match(r"bytes "+str(offset)+r"-\d+/\d+$",res.headers.get("Content-Range","")):
     raise RuntimeError("server rejected Range; preserve partial, use a new download directory or explicitly move partial")
   elif res.status!=200:raise RuntimeError(f"unexpected HTTP {res.status}")
   with part.open("ab" if offset else "xb") as out:
    while block:=res.read(1024*1024):
     if size is not None and out.tell()+len(block)>size:raise ValueError("oversize download")
     out.write(block)
  verify(part,wanted,size)
 # publish verified artifact without replacing an existing file on Windows
 if path.exists():raise FileExistsError(path)
 part.rename(path)
def rows(data):
 p=data/"test.tsv";verify(p,TSV_SHA)
 ans=list(csv.reader(p.open(encoding="utf-8"),delimiter="\t",quoting=csv.QUOTE_NONE))
 if len(ans)!=857 or len({r[0] for r in ans})!=347 or len({r[1] for r in ans})!=857 or sum(int(r[5]) for r in ans)!=173018880:
  raise ValueError("unexpected FLEURS inventory")
 if not all(re.fullmatch(r"[0-9]+\.wav",r[1]) for r in ans):raise ValueError("unsafe recording ID")
 return ans
def decode(raw,count):
 if raw[:4]!=b"RIFF" or raw[8:12]!=b"WAVE" or struct.unpack_from("<I",raw,4)[0]!=len(raw)-8:raise ValueError("invalid RIFF")
 fmt=pcm=None;i=12
 while i+8<=len(raw):
  k,n=struct.unpack_from("<4sI",raw,i);i+=8;chunk=raw[i:i+n];i+=n+(n&1)
  if len(chunk)!=n:raise ValueError("truncated WAV")
  if k==b"fmt ":
   if fmt is not None:raise ValueError("multiple fmt")
   fmt=struct.unpack_from("<HHIIHH",chunk)
  if k==b"data":
   if pcm is not None:raise ValueError("multiple data")
   pcm=chunk
 if fmt is None or pcm is None or (fmt[0],fmt[1],fmt[2],fmt[4],fmt[5])!=(3,1,16000,4,32) or len(pcm)!=count*4:
  raise ValueError("expected exact mono 16k IEEE float32; no conversion")
 return pcm
def checked_data(data,verify_only):
 data.mkdir(parents=True,exist_ok=True)
 if not verify_only:
  fetch(data/"test.tsv",FLEURS+"test.tsv",TSV_SHA)
  fetch(data/"test.tar.gz",FLEURS+"audio/test.tar.gz",TAR_SHA,TAR_SIZE)
 verify(data/"test.tar.gz",TAR_SHA,TAR_SIZE)
 catalog={r[1]:int(r[5]) for r in rows(data)};pcm_dir=data/"pcm-f32-v1";pcm_dir.mkdir(exist_ok=True)
 seen={}; 
 with tarfile.open(data/"test.tar.gz","r|gz") as stream:
  for member in stream:
   if member.isdir():continue
   p=pathlib.PurePosixPath(member.name);name=p.name
   if not member.isfile() or p.is_absolute() or ".." in p.parts or name not in catalog or name in seen or member.size>8_000_000:
    raise ValueError("unexpected archive member")
   pcm=decode(stream.extractfile(member).read(),catalog[name]);digest=hashlib.sha256(pcm).hexdigest();seen[name]=digest
   file=pcm_dir/(name[:-4]+".f32")
   if file.exists():verify(file,digest,len(pcm))
   elif verify_only:raise FileNotFoundError(file)
   else:
    with file.open("xb") as f:f.write(pcm)
 if set(seen)!=set(catalog):raise ValueError("missing recordings")
 content="".join(f"{k}\t{v}\n" for k,v in sorted(seen.items())).encode()
 if hashlib.sha256(content).hexdigest()!=PCM_MAP_SHA:raise ValueError("PCM manifest drift")
 out=data/"pcm-sha256-v1.tsv"
 if out.exists():verify(out,PCM_MAP_SHA)
 elif verify_only:raise FileNotFoundError(out)
 else:
  with out.open("xb") as f:f.write(content)
def checked_models(models,verify_only):
 models.mkdir(parents=True,exist_ok=True)
 for name,(sn,sh,dn,dh) in ASSETS.items():
  dest=models/name; zipped=models/(name+".gz")
  if dest.exists():verify(dest,dh,dn);continue
  if verify_only:raise FileNotFoundError(dest)
  fetch(zipped,HF+name+".gz",sh,sn)
  with gzip.open(zipped,"rb") as f:raw=f.read(dn+1)
  if len(raw)!=dn or hashlib.sha256(raw).hexdigest()!=dh:raise ValueError("uncompressed model integrity")
  with dest.open("xb") as f:f.write(raw)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,default=pathlib.Path(".lab/fleurs"));p.add_argument("--models",type=pathlib.Path,default=pathlib.Path(".lab/models"));p.add_argument("--verify-only",action="store_true");a=p.parse_args()
 checked_models(a.models,a.verify_only);checked_data(a.data,a.verify_only)
 print("Verified pinned model/VAD and 857 recordings, 347 sentence IDs, 10813.68 audio seconds.")
