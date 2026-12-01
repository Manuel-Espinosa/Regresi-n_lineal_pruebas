struct Params { n:u32, f:u32, chunks:u32, wg:u32, lr:f32 };
@group(0) @binding(0) var<storage,read> X:array<f32>;
@group(0) @binding(1) var<storage,read> Y:array<f32>;
@group(0) @binding(2) var<storage,read> W:array<f32>;
@group(0) @binding(3) var<storage,read_write> Partial:array<f32>;
@group(0) @binding(4) var<uniform> P:Params;
var<workgroup> scratch:array<f32,256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid:vec3<u32>,
        @builtin(workgroup_id) gid:vec3<u32>) {
  let feature=gid.y;
  let row=gid.x*256u+lid.x;
  var contribution=0.0;
  if(row<P.n) {
    var prediction=0.0;
    for(var j=0u;j<P.f;j=j+1u) {
      prediction += X[row*P.f+j]*W[j];
    }
    let residual=prediction-Y[row];
    if(feature<P.f) {
      contribution=residual*X[row*P.f+feature];
    } else {
      contribution=residual;
    }
  }
  scratch[lid.x]=contribution;
  workgroupBarrier();
  var stride=128u;
  loop {
    if(stride==0u){break;}
    if(lid.x<stride){scratch[lid.x]+=scratch[lid.x+stride];}
    workgroupBarrier();
    stride=stride/2u;
  }
  if(lid.x==0u) {
    Partial[feature*P.chunks+gid.x]=scratch[0];
  }
}
