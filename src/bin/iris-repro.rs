//! Independent, batch-only TinyASR Iris reproducibility worker.
//! Copyright 2026 Dao Trung Thanh (Uncle Dao). SPDX-License-Identifier: Apache-2.0
//! Model/engine credit: TelegramMessenger/TinyASR and dkaraush, Apache-2.0.
//! This is a standalone example; no Flow application source, UI or audio capture.
#[path="../encoder.rs"] mod encoder;
#[path="../gpu.rs"] mod gpu;
use std::{cell::{Cell,RefCell}, ffi::c_void, fs, io::{self,BufRead,Write}, path::Path, ptr, sync::atomic::{AtomicBool,Ordering}, time::Instant};
use tinyasr::{Files, Models, Transcription, zapformer::ZapEncoder};

const VI_SHA: &str = "6c4f2ad58ad6444bae8c636c98d0ed6ef8305f266bac5769d948dcb366ade31f";
const VAD_SHA: &str = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31";
static IRIS: AtomicBool = AtomicBool::new(false);
thread_local! {
    static GRAPH: RefCell<Option<encoder::Graph>> = const { RefCell::new(None) };
    static ENC_US: Cell<u128> = const { Cell::new(0) };
    static CALLS: Cell<usize> = const { Cell::new(0) };
    static FRAMES: Cell<usize> = const { Cell::new(0) };
}

#[cfg(not(windows))]
compile_error!("This reproducibility worker targets Windows x64.");
type Alg = *mut c_void;
#[link(name="bcrypt")]
unsafe extern "system" {
    fn BCryptOpenAlgorithmProvider(handle: *mut Alg, name: *const u16, provider: *const u16, flags: u32) -> i32;
    fn BCryptHash(handle: Alg, secret: *const u8, secret_len: u32, input: *const u8, len: u32, out: *mut u8, out_len: u32) -> i32;
    fn BCryptCloseAlgorithmProvider(handle: Alg, flags: u32) -> i32;
}
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len()*2);
    for b in bytes { write!(&mut s, "{b:02x}").unwrap(); }
    s
}
fn digest(bytes: &[u8]) -> Result<String,String> {
    let algorithm: Vec<u16> = "SHA256\0".encode_utf16().collect();
    let len = u32::try_from(bytes.len()).map_err(|_|"too large")?;
    let mut h: Alg = ptr::null_mut();
    let mut out = [0u8;32];
    // CNG reads only the bytes in this owned buffer. Handle closed once.
    unsafe {
        let open = BCryptOpenAlgorithmProvider(&mut h, algorithm.as_ptr(), ptr::null(), 0);
        if open < 0 { return Err(format!("SHA256 open: {open}")); }
        let result = BCryptHash(h, ptr::null(), 0, bytes.as_ptr(), len, out.as_mut_ptr(), 32);
        let close = BCryptCloseAlgorithmProvider(h, 0);
        if result < 0 || close < 0 { return Err(format!("SHA256 hash/close: {result}/{close}")); }
    }
    Ok(hex(&out))
}
fn pinned(path: &Path, size: usize, sha: &str) -> Result<Vec<u8>,String> {
    use std::io::Read;
    let file = fs::File::open(path).map_err(|x|x.to_string())?;
    if file.metadata().map_err(|x|x.to_string())?.len()!=size as u64 {return Err("asset size mismatch".into());}
    let mut bytes=Vec::with_capacity(size);
    file.take(size as u64+1).read_to_end(&mut bytes).map_err(|x|x.to_string())?;
    if bytes.len()!=size || digest(&bytes)?!=sha {return Err("pinned asset checksum mismatch".into());}
    Ok(bytes)
}
fn encoder_call(model:&ZapEncoder,features:&[f32],frames:usize,language:&[f32])->(Vec<f32>,usize) {
    let started=Instant::now();
    let result=if IRIS.load(Ordering::Relaxed) {
        GRAPH.with(|cell| cell.borrow_mut().as_mut().expect("Iris selected without graph").encode(model,features,frames,language))
    } else { model.encode(features,frames,language,0,0) };
    assert_eq!(result.0.len(),result.1*512);
    ENC_US.set(ENC_US.get()+started.elapsed().as_micros());
    CALLS.set(CALLS.get()+1); FRAMES.set(FRAMES.get()+result.1);
    result
}
fn batch(m:&Models,samples:&[f32])->Result<String,String> {
    if samples.is_empty() || samples.len()>960_000 || samples.iter().any(|s| !s.is_finite() || s.abs()>1.0) {
        return Err("invalid mono float32 PCM".into());
    }
    let mut trans=Transcription::new(m,"vi",tinyasr::DEFAULT_BEAM).map_err(|e|e.to_string())?;
    for chunk in samples.chunks(640) { trans.push(chunk); }
    trans.finish();
    let mut result=String::new();
    while let Some(words)=trans.next() {
        for word in words.into_iter().filter(|w|!w.text.is_empty()) {
            if !result.is_empty() && !word.join &&
                !result.chars().next_back().is_some_and(char::is_whitespace) &&
                !word.text.chars().next().is_some_and(char::is_whitespace) {result.push(' ');}
            result.push_str(&word.text);
        }
    }
    Ok(result)
}
fn main_impl()->Result<(),String>{
    let start=Instant::now();
    let a:Vec<String>=std::env::args().collect();
    if a.len()!=4 || !matches!(a[1].as_str(),"cpu"|"iris"){
        return Err("usage: iris-repro cpu|iris MODEL_DIR PCM_DIR; stdin ID.wav TAB sample_count".into());
    }
    let md=Path::new(&a[2]);let pd=Path::new(&a[3]);
    IRIS.store(a[1]=="iris",Ordering::Relaxed);
    let tick=Instant::now();
    if IRIS.load(Ordering::Relaxed){GRAPH.with(|g| *g.borrow_mut()=Some(encoder::Graph::new()));}
    let vk_us=tick.elapsed().as_micros();
    let tick=Instant::now();
    let model=pinned(&md.join("vi.tzf"),41_179_177,VI_SHA)?;
    let vad=pinned(&md.join("silero_vad.onnx"),2_204_103,VAD_SHA)?;
    let mut m=Models::load(Files{asr:&model,vad:&vad}).map_err(|e|e.to_string())?;
    if !m.langs().contains(&"vi"){return Err("model does not support vi".into());}
    m.set_threads(2);
    drop(model);drop(vad);
    tinyasr::ENCODER.set(encoder_call).map_err(|_|"encoder hook already installed")?;
    println!("READY\t{vk_us}\t{}\t{}",tick.elapsed().as_micros(),start.elapsed().as_micros());io::stdout().flush().map_err(|e|e.to_string())?;
    for item in io::stdin().lock().lines() {
        let line=item.map_err(|e|e.to_string())?;
        let (name,count)=line.split_once('\t').ok_or("expected ID and sample count")?;
        let stem=name.strip_suffix(".wav").ok_or("filename extension")?;
        if stem.is_empty() || stem.len()>25 || !stem.bytes().all(|c|c.is_ascii_digit()){return Err("unsafe ID".into());}
        let n:usize=count.parse().map_err(|_|"sample count")?;
        if n==0 || n>960_000{return Err("sample count out of bounds".into());}
        let raw=fs::read(pd.join(format!("{stem}.f32"))).map_err(|e|e.to_string())?;
        if raw.len()!=n*4{return Err("PCM size mismatch".into());}
        let samples:Vec<f32>=raw.chunks_exact(4).map(|chunk|f32::from_le_bytes(chunk.try_into().unwrap())).collect();
        CALLS.set(0);FRAMES.set(0);ENC_US.set(0);
        let tick=Instant::now();let text=batch(&m,&samples)?;let us=tick.elapsed().as_micros();
        if !text.is_empty() && (CALLS.get()==0 || FRAMES.get()==0){return Err("nonempty text without encoder evidence".into());}
        println!("RESULT\t{name}\t{us}\t{}\t{}\t{}\t{}",ENC_US.get(),CALLS.get(),FRAMES.get(),hex(text.as_bytes()));
        io::stdout().flush().map_err(|e|e.to_string())?;
    }
    // Release on the owning thread while Vulkan loader is alive.
    GRAPH.with(|g|drop(g.borrow_mut().take()));
    Ok(())
}
fn main(){if let Err(e)=main_impl(){eprintln!("ERROR {e}");std::process::exit(2)}}
