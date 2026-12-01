// Pasada 1: r = Xw + b - y. Una invocación por fila.
struct Params { n:u32, f:u32, chunks:u32, lr:f32 };
@group(0) @binding(0) var<storage,read> X:array<f32>;
@group(0) @binding(1) var<storage,read> Y:array<f32>;
@group(0) @binding(2) var<storage,read> W:array<f32>;
@group(0) @binding(3) var<storage,read> B:array<f32>;
@group(0) @binding(4) var<storage,read_write> R:array<f32>;
@group(0) @binding(5) var<uniform> P:Params;

// __WG__ lo reemplaza el host (potencia de 2).
@compute @workgroup_size(__WG__)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
  let row=id.x;
  if(row>=P.n){return;}
  var prediction=B[0];
  for(var j=0u;j<P.f;j=j+1u){
    prediction+=X[row*P.f+j]*W[j];
  }
  R[row]=prediction-Y[row];
}
