param([Parameter(Mandatory)][string]$Upstream)
$ErrorActionPreference='Stop'
$work=Join-Path $PSScriptRoot '.lab'
$src=(Resolve-Path -LiteralPath $Upstream).Path

$dst = Join-Path $work 'tinyasr'
if ((git -C $src rev-parse HEAD) -ne 'c2e03f26442ab2e4b9e14c3919a85eede2f86d84') { throw 'Unexpected TinyASR revision' }
if (git -C $src status --porcelain -- src Cargo.toml LICENSE README.md) { throw 'Modified TinyASR source or attribution' }
if (Test-Path $dst) { throw 'Sandbox copy already exists. Refusing to replace it.' }
New-Item -ItemType Directory -Path $dst | Out-Null
foreach ($item in 'src','Cargo.toml','LICENSE','README.md') { Copy-Item -LiteralPath (Join-Path $src $item) -Destination $dst -Recurse }

# Make the in-memory tensors readable only in the lab's copy. Route full-context
# encodes to an optional backend, preserving ZapEncoder::encode for CPU.
$f=Join-Path $dst 'src\zapformer.rs'
$s=[IO.File]::ReadAllText($f)
$s=[regex]::Replace($s,'(?ms)^(?:pub )?struct (\w+) \{(.*?)^\}',{
 param($m)
 "pub struct "+$m.Groups[1].Value+" {"+[regex]::Replace($m.Groups[2].Value,'(?m)^    (\w+):','    pub $1:')+"}"
})
$s=$s.Replace('fn angular_freq_basis(t:', 'pub fn angular_freq_basis(t:')
[IO.File]::WriteAllText($f,"// Iris encoder lab: expose model fields for GPU upload."+[Environment]::NewLine+$s)
$f=Join-Path $dst 'src\lib.rs'
$s=[IO.File]::ReadAllText($f).Replace('mod zapformer;', 'pub mod zapformer;')
[IO.File]::WriteAllText($f,$s+[Environment]::NewLine+@'
// Iris encoder lab hook, installed only in this separate executable.
pub use kernels::{Linear,Weight};
pub type EncoderFn = fn(&zapformer::ZapEncoder,&[f32],usize,&[f32])->(Vec<f32>,usize);
pub static ENCODER:std::sync::OnceLock<EncoderFn> = std::sync::OnceLock::new();
'@)
$f=Join-Path $dst 'src\model.rs'
$s=[IO.File]::ReadAllText($f)
$n='return z.encode(feats, t, &self.lang_vec[lang], 0, 0);'
if (!$s.Contains($n)) {throw 'unexpected revision'}
[IO.File]::WriteAllText($f,$s.Replace($n,'/* Iris backend */ if let Some(f)=crate::ENCODER.get(){return f(z,feats,t,&self.lang_vec[lang]);} '+$n))
Add-Content -LiteralPath "$dst\src\kernels.rs" -Value @'
// Iris backend accessors: retain the exact packed scales and int codes.
impl Linear {
 pub fn lab_shape(&self)->(usize,usize,usize) {
   match &self.w { Weight::Int(q)=>(q.n,q.k,q.group), Weight::I8(q)=>(q.n,q.k,0),Weight::F32(q)=>(q.n,q.k,0) }
 }
 pub fn lab_value(&self,j:usize,p:usize)->(i8,f32) {
   let idx=|k:usize| ((j/NR)*k+p)*NR+j%NR;
   match &self.w {
   Weight::Int(q)=>q.at(j,p),
   Weight::I8(q)=>(1,q.q[idx(q.k)] as f32*q.s[j]),
   Weight::F32(q)=>(1,q.data[idx(q.k)])
   }
 }
}
'@
# Remove the unnecessary static library target from the copy.
$f=Join-Path $dst 'Cargo.toml'
[IO.File]::WriteAllText($f,[IO.File]::ReadAllText($f).Replace('["rlib", "staticlib"]','["rlib"]'))
