// Zapformer v10, vi.tzf only. Offsets in words in one GPU allocation.
// Per-dispatch push constants are set by the graph in encoder.rs.
@group(0) @binding(0) var<storage,read_write> mem:array<u32>;
var<push_constant> p:array<u32,16>;
fn rd(i:u32)->f32{return bitcast<f32>(mem[i]);}
fn put(i:u32,v:f32){mem[i]=bitcast<u32>(v);}
fn f(i:u32)->f32{return bitcast<f32>(p[i]);}
fn sigmoid(x:f32)->f32{return 1.0/(1.0+exp(-x));}
fn swash(x:f32)->f32{
 let z=4.0*x-1.0;
 return 0.25*(max(z,0.0)+log(1.0+exp(-abs(z))))-0.08*x-0.07831542;
}
// Form 3x3 windows in [time,freq,tap,channel] order.
@compute @workgroup_size(128)
fn cs_windows(@builtin(global_invocation_id) id:vec3u){
 let i=id.x+id.y*65536u;
 if(i>=p[2]){return;}
 let c=p[3];let tap=i/c%9u;let row=i/(9u*c);
 let t=row/p[4]*p[6]+tap/3u; let col=row%p[4]*p[7]+tap%3u-p[8];
 var v=0.0;
 if(col<p[5]){v=rd(p[0]+(t*p[5]+col)*c+i%c);}
 put(p[1]+i,v);
}
@compute @workgroup_size(128)
fn cs_depth(@builtin(global_invocation_id) id:vec3u){
 let i=id.x+id.y*65536u;
 if(i>=p[2]){return;}
 let c=i%128u;let row=i/128u;
 var s=rd(p[4]+c);
 for(var j=0u;j<49u;j++){
   let a=row/19u+j/7u-3u;let b=row%19u+j%7u-3u;
   if(a<p[5] && b<19u){s+=rd(p[0]+(a*19u+b)*128u+c)*rd(p[3]+j*128u+c);}
 }
 put(p[1]+i,s);
}
// FP32 front end and projections. Four adjacent rows per invocation.
fn load4(i:u32,s:u32)->vec4f{
 return vec4f(rd(i),rd(i+s),rd(i+2u*s),rd(i+3u*s));
}
// A partial tile must not read a neighbouring tensor (it may be an output).
fn rows4(i:u32,s:u32,remaining:u32)->vec4f{
 let last=remaining-1u;
 return vec4f(rd(i),rd(i+min(last,1u)*s),rd(i+min(last,2u)*s),rd(i+min(last,3u)*s));
}
@compute @workgroup_size(16,4)
fn cs_fp(@builtin(global_invocation_id) id:vec3u){
 let x=id.x;let row=id.y*4u;
 let m=p[2];let n=p[3];let k=p[4];
 if(row>=m || x>=n){return;}
 var a=vec4f(rd(p[6]+x));
 for(var j=0u;j<k;j++){
   a+=rows4(p[0]+row*k+j,k,m-row)*rd(p[5]+j*n+x);
 }
 for(var r=0u;r<4u;r++){
   if(row+r<m){
    var v=a[r];
    if(p[7]==1u){v=swash(v);}
    if(p[7]==2u){v+=rd(p[8]+(row+r)*n+x);}
    put(p[1]+(row+r)*n+x,v);
   }
 }
}
// Grouped activation quantization. Last tile padded with zeros.
fn pack4(i:u32,inv:f32)->u32{
 let x=load4(i,1u)*inv;
 let v=vec4u(vec4i(x+select(vec4f(-0.5),vec4f(0.5),x>=vec4f(0.0)))) & vec4u(255u);
 return v.x|(v.y<<8u)|(v.z<<16u)|(v.w<<24u);
}
@compute @workgroup_size(64)
fn cs_quant(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i>=p[3]){return;}
 let x=p[0]+64u*i;
 let y=p[1]+16u*i;
 if(i>=p[4]){
   for(var j=0u;j<16u;j++){mem[y+j]=0u;}
   put(p[2]+i,0.0);return;
 }
 var mx=vec4f(0.0);
 for(var j=0u;j<64u;j+=4u){mx=max(mx,abs(load4(x+j,1u)));}
 let v=max(max(mx.x,mx.y),max(mx.z,mx.w));
 let inv=select(0.0,127.0/v,v>0.0);
 for(var j=0u;j<16u;j++){mem[y+j]=pack4(x+j*4u,inv);}
 put(p[2]+i,v/127.0);
}
fn dots(base:u32,s:u32,w:u32)->vec4i{
 return vec4i(dot4I8Packed(mem[base],w),dot4I8Packed(mem[base+s],w),
              dot4I8Packed(mem[base+2u*s],w),dot4I8Packed(mem[base+3u*s],w));
}
@compute @workgroup_size(16,2)
fn cs_int(@builtin(global_invocation_id) id:vec3u){
 let col=id.x;let row=id.y*8u;let n=p[3];let ng=p[4];let stride=ng*16u;
 if(row>=p[2]){return;}
 var lo=vec4f(0.0);var hi=vec4f(0.0);
 for(var g=0u;g<ng;g++){
  let pos=row*ng+g;
  var l=vec4i(0);var h=vec4i(0);
  if(p[11]==1u){
   // One word contains eight signed INT4 codes. In each byte the low
   // nibble is from group j*8 + lane and the high one is from j*8 + 4 + lane.
   // at() in pinned TinyASR returns INT4 shifted left four; keep exactly
   // that signed-i8 representation and the original group scale.
   let w0=p[5]+g*8u*n+col;
   for(var j=0u;j<8u;j++){
    let a=p[0]+pos*16u+2u*j;let packed=mem[w0+j*n];
    let w_lo=(packed<<4u)&0xf0f0f0f0u;let w_hi=packed&0xf0f0f0f0u;
    l+=dots(a,stride,w_lo);h+=dots(a+4u*stride,stride,w_lo);
    l+=dots(a+1u,stride,w_hi);h+=dots(a+1u+4u*stride,stride,w_hi);
   }
  }else{
   let w0=p[5]+g*16u*n+col;
   for(var j=0u;j<16u;j++){
    let a=p[0]+pos*16u+j;let w=mem[w0+j*n];
    l+=dots(a,stride,w);h+=dots(a+4u*stride,stride,w);
   }
  }
  let sw=rd(p[6]+g*n+col);
  lo+=vec4f(l)*(load4(p[7]+pos,ng)*sw);
  hi+=vec4f(h)*(load4(p[7]+pos+ng*4u,ng)*sw);
 }
 let b=rd(p[8]+col);
 for(var r=0u;r<8u;r++){
  if(row+r<p[2]){
   let idx=(row+r)*n+col;
   var v=select(lo[r%4u],hi[r%4u],r>=4u)+b;
   if(p[9]==1u){v*=sigmoid(v);}
   if(p[9]==2u){v+=rd(p[10]+idx);}
   put(p[1]+idx,v);
  }
 }
}
// elementwise operations: embedding+pad, stack init, bypass, layer mix,
// scaling, causal normalization. Inputs may alias outputs element-for-element.
@compute @workgroup_size(128)
fn cs_op(@builtin(global_invocation_id) id:vec3u){
 let i=id.x+id.y*65536u;
 if(i>=p[2]){return;}
 let x=p[0];let y=p[1];let d=p[4];
 switch p[3]{
 case 0u:{put(y+i,0.15*rd(x+min(i/d,p[5]-1u)*d+i%d)+rd(p[6]+i%d));}
 case 1u:{let v=rd(x+i);put(y+i,f(5)*v);put(x+i,f(6)*v);}
 case 2u:{put(y+i,rd(y+i)+f(5)*rd(x+i));}
 case 3u:{let v=rd(x+i);put(y+i,v+0.25*(rd(y+i)-v));}
 case 4u:{put(y+i,rd(x+i)*3.0);}
 case 5u:{put(y+i,clamp(rd(x+i)*rd(p[5]+i/d),-5.0,5.0));}
 default:{}
 }
}
// Per-row sum of squares and RMS. Prefix CausalSeqNorm uses a separate pass.
var<workgroup> tmp:array<f32,64>;
@compute @workgroup_size(64)
fn cs_norm(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) i:u32){
 let d=p[2];let r=w.x;var s=0.0;
 for(var j=i;j<d;j+=64u){let a=rd(p[0]+r*d+j);s+=a*a;}
 tmp[i]=s;workgroupBarrier();
 for(var j=32u;j>0u;j>>=1u){
  if(i<j){tmp[i]+=tmp[i+j];}workgroupBarrier();
 }
 let v=tmp[0]/f32(d);
 if(p[3]==1u){if(i==0u){put(p[1]+r,v);}return;}
 let scale=f(4)/sqrt(v+f(5));
 for(var j=i;j<d;j+=64u){put(p[1]+r*d+j,rd(p[0]+r*d+j)*scale);}
}
@compute @workgroup_size(64)
fn cs_prefix(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=p[1]){return;}
 var s=f(2);
 for(var j=0u;j<=i;j++){s+=rd(p[0]+j);}
 put(p[6]+i,f(3)*sqrt((f(4)+f32(i+1u))/max(s,1e-12))+f(5));
}
// Position projections and scaled attention with 4 heads (48,4,64).
@compute @workgroup_size(16,4)
fn cs_rel(@builtin(global_invocation_id) id:vec3u){
 let n=p[3];if(id.x>=n){return;}
 var s=0.0;
 for(var j=0u;j<128u;j++){
   s+=rd(p[0]+id.y*128u+j)*rd(p[1]+id.x*128u+j);
 }
 put(p[2]+id.y*n+id.x,s);
}
@compute @workgroup_size(64)
fn cs_key(@builtin(global_invocation_id) id:vec3u){
 if(id.x<p[2]){put(p[1]+id.y*p[2]+id.x,rd(p[0]+400u*id.x+192u+id.y));}
}
@compute @workgroup_size(16,4)
fn cs_scores(@builtin(global_invocation_id) id:vec3u){
 let t=p[4];let h=id.z;let i=id.y*4u;let j=id.x;
 if(j>=t || i>=t){return;}
 var sum=vec4f(0.0);
 for(var k=0u;k<48u;k++){
  let c=48u*h+k;
  sum+=rows4(p[0]+i*400u+c,400u,t-i)*0.1443375673*rd(p[1]+c*t+j);
 }
 let width=t*2u-1u;
 for(var r=0u;r<4u;r++){
  if(i+r<t){
   var pos=0.0;
   for(var k=0u;k<4u;k++){
    let c=h*4u+k;
    pos+=rd(p[0]+(i+r)*400u+384u+c)*rd(p[2]+c*width+t-1u-i-r+j);
   }
   put(p[3]+(h*t+i+r)*t+j,sum[r]+pos);
  }
 }
}
@compute @workgroup_size(64)
fn cs_softmax(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) i:u32){
 let t=p[1];let a=p[0]+w.x*t;
 var m=-1e30;var one=0.0;
 for(var j=i;j<t;j+=64u){one=rd(a+j);m=max(m,one);}
 tmp[i]=m;workgroupBarrier();
 for(var j=32u;j>0u;j>>=1u){
  if(i<j){tmp[i]=max(tmp[i],tmp[i+j]);}workgroupBarrier();
 }
 m=tmp[0];workgroupBarrier();var s=0.0;
 // At most one element per lane: keep its exponent in a register and
 // avoid the storage-memory round trip. Keep both reductions unchanged.
 if(t<=64u){
  if(i<t){one=exp(one-m);s=one;}
 }else{
  for(var j=i;j<t;j+=64u){let v=exp(rd(a+j)-m);put(a+j,v);s+=v;}
 }
 tmp[i]=s;workgroupBarrier();
 for(var j=32u;j>0u;j>>=1u){
  if(i<j){tmp[i]+=tmp[i+j];}workgroupBarrier();
 }
 let inv=1.0/tmp[0];
 if(t<=64u){if(i<t){put(a+i,one*inv);} }
 else{for(var j=i;j<t;j+=64u){put(a+j,rd(a+j)*inv);}}
}
// Prefix means over either gated V (256 channels) or causal conv input.
// Each lane scans one channel and emits up to 32 consecutive rows.
@compute @workgroup_size(64)
fn cs_means(@builtin(global_invocation_id) id:vec3u){
 let c=id.x;let d=p[4]; let start=id.y*32u;
 var s=0.0;
 for(var i=0u;i<min(start+32u,p[3]);i++){
   let base=p[0]+i*d*p[5]+c;
   var v=rd(base);
   if(p[5]==3u){v*=sigmoid(rd(base+d));}
   s+=v;
   if(i>=start){
    put(p[1]+i*d+c,s*(1.0/f32(i+1u))*rd(p[2]+c));
    if(p[5]==3u){put(p[6]+i*d+c,v);}
   }
 }
}
@compute @workgroup_size(16,4)
fn cs_values(@builtin(global_invocation_id) id:vec3u){
 let t=p[5];let i=id.y*4u;let c=id.x;
 if(i>=t){return;}
 let head=c/64u;
 var s=vec4f(0.0);
 for(var j=0u;j<t;j++){
  s+=rows4(p[0]+(head*t+i)*t+j,t,t-i)*rd(p[1]+j*256u+c);
 }
 for(var r=0u;r<4u;r++){
  if(i+r<t){
   let k=(i+r)*256u+c;
   put(p[4]+k,(s[r]+rd(p[2]+k))*sigmoid(rd(p[3]+(i+r)*768u+512u+c)));
  }
 }
}
@compute @workgroup_size(64)
fn cs_conv(@builtin(global_invocation_id) id:vec3u){
 let c=id.x;let i=id.y;let d=p[4];
 var s=0.0;
 for(var j=30u-min(30u,i);j<31u;j++){
   s+=rd(p[0]+(i+j-30u)*d*2u+c)*rd(p[1]+j*d+c);
 }
 let k=i*d+c;
 let h=(s+rd(p[2]+k))*sigmoid(rd(p[0]+i*d*2u+d+c));
 put(p[3]+k,h*sigmoid(h));
}
