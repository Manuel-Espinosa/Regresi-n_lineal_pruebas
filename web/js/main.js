import {parseNumericCsv} from "./csv.js";
import {createTrainer, metrics} from "./webgpu.js";

const $ = id => document.getElementById(id);
let trainRows=null, testRows=null, lastResult=null;

async function readFile(input) {
  if(!input.files?.[0]) return null;
  return parseNumericCsv(await input.files[0].text());
}
async function updateFiles() {
  try {
    trainRows=await readFile($("trainFile"));
    testRows=await readFile($("testFile"));
    if(trainRows && testRows && trainRows[0].length!==testRows[0].length)
      throw new Error("Entrenamiento y prueba deben tener igual número de columnas.");
    $("run").disabled=!(trainRows && testRows);
    $("status").textContent=trainRows && testRows
      ? `Datos cargados: ${trainRows.length} filas de entrenamiento y ${testRows.length} de prueba.`
      : "Selecciona ambos archivos CSV.";
  } catch(e) {
    trainRows=testRows=null;
    $("status").textContent=e.message;
    $("run").disabled=true;
  }
}
$("trainFile").addEventListener("change",updateFiles);
$("testFile").addEventListener("change",updateFiles);

$("run").addEventListener("click",async()=>{
  let device=null;
  try {
    $("run").disabled=true;
    if(!navigator.gpu) throw new Error("Este navegador no expone WebGPU. Prueba un navegador compatible y revisa su configuración.");
    $("status").textContent="Solicitando adaptador WebGPU…";
    const adapter=await navigator.gpu.requestAdapter();
    if(!adapter) throw new Error("No se encontró un adaptador WebGPU predeterminado. No uses un adaptador fallback CPU para reportar GPU.");
    // GPUAdapterInfo no se serializa solo con JSON.stringify: se copian sus campos.
    const {vendor="",architecture="",device:gpuName="",description="",isFallbackAdapter}=adapter.info || {};
    if(isFallbackAdapter || adapter.isFallbackAdapter)
      throw new Error("El navegador solo ofrece un adaptador fallback (CPU). Activa la aceleración por GPU.");
    const info={vendor,architecture,device:gpuName,description};
    device=await adapter.requestDevice();
    const epochs=Number($("epochs").value);
    const lr=Number($("lr").value);
    const reps=Number($("reps").value);
    if(!(epochs>0 && lr>0 && reps>0)) throw new Error("Épocas, learning rate y repeticiones deben ser positivos.");

    // Una corrida de calentamiento que no se incluye en las estadísticas.
    $("status").textContent="Ejecutando calentamiento…";
    await createTrainer(adapter,device,trainRows,epochs,lr);
    const runs=[];
    for(let i=0;i<reps;i++){
      $("status").textContent=`Ejecución medida ${i+1} de ${reps}…`;
      const model=await createTrainer(adapter,device,trainRows,epochs,lr);
      const m=metrics(testRows,model);
      runs.push({...model,...m,run:i+1});
    }
    const times=runs.map(r=>r.elapsedMs);
    const mean=times.reduce((a,b)=>a+b,0)/times.length;
    const variance=times.reduce((a,b)=>a+(b-mean)**2,0)/times.length;
    lastResult={
      dataset:$("dataset").value,
      adapterInfo:info,
      epochs,learningRate:lr,repetitions:reps,
      trainRows:trainRows.length,testRows:testRows.length,
      features:trainRows[0].length-1,
      meanTrainingMs:mean,
      stdTrainingMs:Math.sqrt(variance),
      meanMAE:runs.reduce((a,b)=>a+b.mae,0)/reps,
      meanMSE:runs.reduce((a,b)=>a+b.mse,0)/reps,
      meanRMSE:runs.reduce((a,b)=>a+b.rmse,0)/reps,
      runs
    };
    $("results").textContent=JSON.stringify(lastResult,null,2);
    $("download").disabled=false;
    $("status").textContent="Experimento finalizado. Revisa la información del adaptador y guarda el JSON.";
  } catch(e) {
    $("status").textContent=`Error: ${e.message}`;
  } finally {
    device?.destroy();
    $("run").disabled=!(trainRows && testRows);
  }
});
$("download").addEventListener("click",()=>{
  const blob=new Blob([JSON.stringify(lastResult,null,2)],{type:"application/json"});
  const url=URL.createObjectURL(blob);
  const a=document.createElement("a"); a.href=url; a.download="resultados_webgpu.json"; a.click();
  URL.revokeObjectURL(url);
});
