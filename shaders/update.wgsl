// Pasada 3: theta := theta - (lr/m) X^T (X theta - y). Una invocación por parámetro.
struct Params { n:u32, f:u32, chunks:u32, lr:f32 };
@group(0) @binding(0) var<storage,read_write> W:array<f32>;
@group(0) @binding(1) var<storage,read_write> B:array<f32>;
@group(0) @binding(2) var<storage,read> Partial:array<f32>;
@group(0) @binding(3) var<uniform> P:Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
  let k=id.x;
  if(k>P.f){return;}
  var sum=0.0;
  for(var c=0u;c<P.chunks;c=c+1u){
    sum+=Partial[k*P.chunks+c];
  }
  let grad=sum/f32(P.n);
  if(k<P.f){W[k]-=P.lr*grad;} else {B[0]-=P.lr*grad;}
}
