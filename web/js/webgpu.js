const WG_SIZE = 256;

async function loadShader(name) {
  const response = await fetch(new URL(`../../shaders/${name}`, import.meta.url));
  if (!response.ok) throw new Error(`No se pudo cargar el shader ${name} (HTTP ${response.status}).`);
  return response.text();
}

export async function createTrainer(adapter, device, trainRows, epochs, learningRate) {
  const n = trainRows.length;
  const f = trainRows[0].length - 1; // última columna = y
  const x = new Float32Array(n * f);
  const y = new Float32Array(n);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < f; c++) x[r*f+c] = trainRows[r][c];
    y[r] = trainRows[r][f];
  }
  const chunks = Math.ceil(n / WG_SIZE);
  const partialCount = (f + 1) * chunks;
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const xBuf = device.createBuffer({size:x.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
  const yBuf = device.createBuffer({size:y.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
  const wBuf = device.createBuffer({size:f*4,usage});
  const bBuf = device.createBuffer({size:4,usage});
  const partialBuf = device.createBuffer({size:partialCount*4,usage:GPUBufferUsage.STORAGE});
  const paramBuf = device.createBuffer({size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
  device.queue.writeBuffer(xBuf,0,x);
  device.queue.writeBuffer(yBuf,0,y);
  device.queue.writeBuffer(wBuf,0,new Float32Array(f));
  device.queue.writeBuffer(bBuf,0,new Float32Array([0]));
  device.queue.writeBuffer(paramBuf,0,new Uint32Array([n,f,chunks,WG_SIZE]));
  device.queue.writeBuffer(paramBuf,16,new Float32Array([learningRate]));

  const partialCode = await loadShader("gradient_partial.wgsl");
  const updateCode = await loadShader("update.wgsl");
  const partialModule = device.createShaderModule({code:partialCode});
  const updateModule = device.createShaderModule({code:updateCode});
  const partialLayout = device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},
    {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},
    {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}}
  ]});
  const updateLayout = device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},
    {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}}
  ]});
  const partialPipeline = device.createComputePipeline({layout:device.createPipelineLayout({bindGroupLayouts:[partialLayout]}),compute:{module:partialModule,entryPoint:"main"}});
  const updatePipeline = device.createComputePipeline({layout:device.createPipelineLayout({bindGroupLayouts:[updateLayout]}),compute:{module:updateModule,entryPoint:"main"}});
  const partialGroup = device.createBindGroup({layout:partialLayout,entries:[
    {binding:0,resource:{buffer:xBuf}},{binding:1,resource:{buffer:yBuf}},
    {binding:2,resource:{buffer:wBuf}},{binding:3,resource:{buffer:partialBuf}},
    {binding:4,resource:{buffer:paramBuf}}
  ]});
  const updateGroup = device.createBindGroup({layout:updateLayout,entries:[
    {binding:0,resource:{buffer:wBuf}},{binding:1,resource:{buffer:bBuf}},
    {binding:2,resource:{buffer:partialBuf}},{binding:3,resource:{buffer:paramBuf}}
  ]});

  const readW = device.createBuffer({size:f*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const readB = device.createBuffer({size:4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(partialPipeline);
  pass.setBindGroup(0,partialGroup);
  // Un dispatch por época: la reducción y actualización siguen en orden en la cola.
  for(let e=0;e<epochs;e++){
    pass.dispatchWorkgroups(chunks,f+1);
    pass.setPipeline(updatePipeline);
    pass.setBindGroup(0,updateGroup);
    pass.dispatchWorkgroups(Math.ceil((f+1)/64));
    pass.setPipeline(partialPipeline);
    pass.setBindGroup(0,partialGroup);
  }
  pass.end();
  const start = performance.now();
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  const elapsed = performance.now()-start;

  const copyEncoder=device.createCommandEncoder();
  copyEncoder.copyBufferToBuffer(wBuf,0,readW,0,f*4);
  copyEncoder.copyBufferToBuffer(bBuf,0,readB,0,4);
  device.queue.submit([copyEncoder.finish()]);
  await readW.mapAsync(GPUMapMode.READ);
  await readB.mapAsync(GPUMapMode.READ);
  const weights=Array.from(new Float32Array(readW.getMappedRange().slice(0)));
  const bias=new Float32Array(readB.getMappedRange().slice(0))[0];
  readW.unmap(); readB.unmap();
  for (const buffer of [xBuf,yBuf,wBuf,bBuf,partialBuf,paramBuf,readW,readB]) buffer.destroy();
  return {elapsedMs:elapsed,weights,bias,n,features:f};
}

export function predict(rows, model) {
  return rows.map(row => {
    let p=model.bias;
    for(let j=0;j<model.weights.length;j++) p += row[j]*model.weights[j];
    return p;
  });
}

export function metrics(rows, model) {
  const pred=predict(rows,model);
  let mae=0,mse=0;
  for(let i=0;i<pred.length;i++){
    const err=pred[i]-rows[i][rows[i].length-1];
    mae+=Math.abs(err); mse+=err*err;
  }
  mae/=pred.length; mse/=pred.length;
  return {mae,mse,rmse:Math.sqrt(mse)};
}
