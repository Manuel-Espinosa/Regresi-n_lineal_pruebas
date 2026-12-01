// Pasada 2: sumas parciales de X^T r por bloque, con reducción en memoria workgroup.
// Cada workgroup procesa 4 columnas contiguas (vec4) para aprovechar la localidad de X.
// La columna k == f es la del sesgo (suma de residuos).
struct Params { n:u32, f:u32, chunks:u32, lr:f32 };
@group(0) @binding(0) var<storage,read> X:array<f32>;
@group(0) @binding(1) var<storage,read> R:array<f32>;
@group(0) @binding(2) var<storage,read_write> Partial:array<f32>;
@group(0) @binding(3) var<uniform> P:Params;
var<workgroup> scratch:array<vec4<f32>,__WG__>;

@compute @workgroup_size(__WG__)
fn main(@builtin(local_invocation_id) lid:vec3<u32>,
        @builtin(workgroup_id) gid:vec3<u32>) {
  let first=gid.y*4u;
  let row=gid.x*__WG__u+lid.x;
  var contribution=vec4<f32>(0.0);
  if(row<P.n){
    let residual=R[row];
    for(var i=0u;i<4u;i=i+1u){
      let k=first+i;
      if(k<P.f){
        contribution[i]=residual*X[row*P.f+k];
      } else if(k==P.f){
        contribution[i]=residual;
      }
    }
  }
  scratch[lid.x]=contribution;
  workgroupBarrier();
  var stride=__WG__u/2u;
  loop {
    if(stride==0u){break;}
    if(lid.x<stride){scratch[lid.x]+=scratch[lid.x+stride];}
    workgroupBarrier();
    stride=stride/2u;
  }
  if(lid.x==0u){
    for(var i=0u;i<4u;i=i+1u){
      let k=first+i;
      if(k<=P.f){Partial[k*P.chunks+gid.x]=scratch[0][i];}
    }
  }
}
