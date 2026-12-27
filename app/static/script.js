(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const canvas = $("digit-canvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const historyKey = "digitlab.predictions.v1";
  const themeKey = "digitlab.theme.v1";
  let drawing = false, hasInk = false, lastPoint = null, requestBusy = false;
  let undoStack = [], redoStack = [];
  let lastPredictionRecord = null;
  let batchResults = [];
  const maxSnapshots = 30;

  function showBanner(kind, message) {
    const el = $(kind === "success" ? "success-banner" : "error-banner");
    if (!el) return;
    if (kind === "success") el.textContent = message;
    else $("error-text").textContent = message;
    el.classList.remove("hidden");
    window.setTimeout(() => el.classList.add("hidden"), 5000);
  }
  $("error-dismiss")?.addEventListener("click", () => $("error-banner").classList.add("hidden"));

  function setPage(page) {
    const valid = ["overview", "studio", "batch", "processing", "analytics", "history", "performance", "dataset", "monitoring", "practice", "reports", "profile", "about", "contact", "docs", "settings"];
    if (!valid.includes(page)) page = "overview";
    document.querySelectorAll(".page").forEach((el) => el.classList.toggle("active", el.id === `page-${page}`));
    document.querySelectorAll(".nav-link[data-page]").forEach((el) => el.classList.toggle("active", el.dataset.page === page));
    const labels = { overview:"Overview",studio:"Recognition Studio",batch:"Batch Recognition",processing:"Image Processing Lab",analytics:"Analytics Dashboard",history:"Prediction History",performance:"Model Performance",dataset:"Dataset Explorer",monitoring:"Model Monitoring",practice:"AI Practice Mode",reports:"Reports & Export",profile:"Workspace Profile",about:"About Project",contact:"Contact",docs:"Documentation",settings:"Settings" };
    $("page-heading").textContent = labels[page];
    document.title = `${labels[page]} | DigitLab`;
    history.replaceState(null, "", `#${page}`);
    $("sidebar").classList.remove("open");
    if (page === "history") renderHistory();
    if (page === "analytics") renderAnalytics();
    if (page === "monitoring") refreshMonitoring();
    if (page === "profile") loadProfile();
    if (page === "studio") window.setTimeout(() => canvas?.focus(), 50);
  }
  document.querySelectorAll("[data-page]").forEach((el) => el.addEventListener("click", () => setPage(el.dataset.page)));
  document.querySelectorAll("[data-go]").forEach((el) => el.addEventListener("click", () => setPage(el.dataset.go)));
  $("mobile-menu")?.addEventListener("click", () => $("sidebar").classList.toggle("open"));
  const startPage = location.hash.replace("#", "");
  setPage(startPage || "overview");

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem(themeKey, theme);
  }
  applyTheme(localStorage.getItem(themeKey) || "dark");
  function toggleTheme() { applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"); }
  $("theme-toggle")?.addEventListener("click", toggleTheme);
  $("settings-theme")?.addEventListener("click", toggleTheme);

  function saveSnapshot(stack) {
    stack.push(canvas.toDataURL("image/png"));
    if (stack.length > maxSnapshots) stack.shift();
  }
  function loadSnapshot(dataUrl) {
    const image = new Image();
    image.onload = () => { ctx.clearRect(0,0,280,280); ctx.fillStyle="#000";ctx.fillRect(0,0,280,280);ctx.drawImage(image,0,0,280,280);refreshInk(); };
    image.src = dataUrl;
  }
  function refreshInk() {
    const pixels = ctx.getImageData(0,0,280,280).data;
    hasInk = false;
    for (let i=0;i<pixels.length;i+=4) if (pixels[i] > 25 || pixels[i+1] > 25 || pixels[i+2] > 25) { hasInk=true;break; }
    $("canvas-state").textContent = hasInk ? "● Input ready" : "● Empty";
  }
  function resetCanvas() {
    ctx.fillStyle="#000";ctx.fillRect(0,0,280,280);
    hasInk=false;undoStack=[];redoStack=[];
    $("canvas-state").textContent="● Empty";
    resetPrediction();
  }
  function resetPrediction() {
    $("predicted-digit").textContent="—";
    $("predicted-confidence").textContent="Waiting for input";
    $("prediction-latency").textContent="Draw a digit to begin.";
    $("preprocessed-preview").classList.add("hidden");
    $("preprocessed-preview").removeAttribute("src");
    $("preview-placeholder").classList.remove("hidden");
    $("top3-list").innerHTML='<div class="top3-card muted"><span>#1</span><strong>—</strong><small>—</small></div><div class="top3-card muted"><span>#2</span><strong>—</strong><small>—</small></div><div class="top3-card muted"><span>#3</span><strong>—</strong><small>—</small></div>';
    document.querySelectorAll(".prob-row").forEach((r)=>{r.classList.remove("is-top");r.querySelector(".prob-fill").style.width="0%";r.querySelector(".prob-val").textContent="0.0%";});
  }
  function buildProbabilityBars() {
    $("prob-bars").innerHTML="";
    for(let digit=0;digit<10;digit++){
      const row=document.createElement("div");row.className="prob-row";row.dataset.digit=String(digit);
      row.innerHTML=`<span class="prob-digit">${digit}</span><div class="prob-track"><div class="prob-fill"></div></div><span class="prob-val">0.0%</span>`;
      $("prob-bars").appendChild(row);
    }
  }
  buildProbabilityBars();resetCanvas();

  function coords(event) {
    const rect=canvas.getBoundingClientRect();
    return {x:(event.clientX-rect.left)*canvas.width/rect.width,y:(event.clientY-rect.top)*canvas.height/rect.height};
  }
  function startStroke(event) {
    if(event.pointerType==="mouse" && event.button!==0)return;
    event.preventDefault();saveSnapshot(undoStack);redoStack=[];
    drawing=true;lastPoint=coords(event);canvas.setPointerCapture?.(event.pointerId);
    ctx.lineCap="round";ctx.lineJoin="round";ctx.lineWidth=Number($("brush-size").value);
    ctx.strokeStyle=$("eraser-toggle").checked?"#000000":"#ffffff";
    ctx.fillStyle=ctx.strokeStyle;ctx.beginPath();ctx.arc(lastPoint.x,lastPoint.y,ctx.lineWidth/2,0,Math.PI*2);ctx.fill();
    hasInk=true;$("canvas-state").textContent="● Input ready";
  }
  function moveStroke(event) {
    if(!drawing)return;event.preventDefault();const point=coords(event);
    ctx.beginPath();ctx.moveTo(lastPoint.x,lastPoint.y);ctx.lineTo(point.x,point.y);ctx.stroke();lastPoint=point;
  }
  function endStroke(event) {
    if(!drawing)return;drawing=false;lastPoint=null;
    if(canvas.hasPointerCapture?.(event.pointerId))canvas.releasePointerCapture(event.pointerId);
    refreshInk();
  }
  canvas.addEventListener("pointerdown",startStroke);
  canvas.addEventListener("pointermove",moveStroke);
  canvas.addEventListener("pointerup",endStroke);
  canvas.addEventListener("pointercancel",endStroke);
  $("brush-size").addEventListener("input",(e)=>$("brush-size-val").textContent=`${e.target.value} px`);
  function clearCanvasWithUndo() {
    if (hasInk) { saveSnapshot(undoStack); redoStack=[]; }
    ctx.fillStyle="#000";ctx.fillRect(0,0,280,280);
    hasInk=false;$("canvas-state").textContent="● Empty";resetPrediction();
  }
  $("clear-btn").addEventListener("click",clearCanvasWithUndo);
  $("undo-btn").addEventListener("click",()=>{if(!undoStack.length)return;saveSnapshot(redoStack);loadSnapshot(undoStack.pop());});
  $("redo-btn").addEventListener("click",()=>{if(!redoStack.length)return;saveSnapshot(undoStack);loadSnapshot(redoStack.pop());});
  $("upload-btn").addEventListener("click",()=>$("image-upload").click());
  $("save-png-btn").addEventListener("click",()=>{
    const link=document.createElement("a");link.href=canvas.toDataURL("image/png");link.download=`digitlab-drawing-${new Date().toISOString().replace(/[:.]/g,"-")}.png`;link.click();
  });
  $("image-upload").addEventListener("change",(event)=>{
    const file=event.target.files?.[0];if(!file)return;
    if(!["image/png","image/jpeg","image/webp"].includes(file.type)){showBanner("error","Please choose a PNG, JPEG or WebP image.");event.target.value="";return;}
    if(file.size>5*1024*1024){showBanner("error","Image must be 5 MB or smaller.");event.target.value="";return;}
    saveSnapshot(undoStack);redoStack=[];
    const reader=new FileReader();
    reader.onload=()=>{const image=new Image();image.onload=()=>{ctx.fillStyle="#000";ctx.fillRect(0,0,280,280);const scale=Math.min(250/image.width,250/image.height);const w=image.width*scale,h=image.height*scale;ctx.drawImage(image,(280-w)/2,(280-h)/2,w,h);refreshInk();resetPrediction();};image.onerror=()=>showBanner("error","The selected image could not be opened.");image.src=reader.result;};
    reader.readAsDataURL(file);event.target.value="";
  });

  function getPredictions() {
    try { const rows=JSON.parse(localStorage.getItem(historyKey)||"[]");return Array.isArray(rows)?rows:[]; }
    catch { return []; }
  }
  function setPredictions(rows) { localStorage.setItem(historyKey,JSON.stringify(rows.slice(0,100)));updateHistoryCount(); }
  function updateHistoryCount() { $("history-count").textContent=String(getPredictions().length); }
  function renderHistory() {
    const query=$("history-search").value.trim();
    const rows=getPredictions().filter((r)=>String(r.digit).includes(query));
    $("history-body").innerHTML="";
    if(!rows.length){$("history-body").innerHTML='<tr><td colspan="5" class="empty-cell">No matching predictions found.</td></tr>';return;}
    rows.forEach((r)=>{
      const tr=document.createElement("tr");
      [r.digit,`${(r.confidence*100).toFixed(2)}%`,r.model||"CNN",`${Number(r.latency).toFixed(3)} ms`,new Date(r.createdAt).toLocaleString()].forEach((value)=>{const td=document.createElement("td");td.textContent=String(value);tr.appendChild(td);});
      $("history-body").appendChild(tr);
    });
  }
  $("history-search").addEventListener("input",renderHistory);
  $("clear-history").addEventListener("click",()=>{if(confirm("Clear all prediction history stored in this browser?")){setPredictions([]);renderHistory();}});
  $("settings-clear-history").addEventListener("click",()=>{if(confirm("Clear all prediction history stored in this browser?")){setPredictions([]);renderHistory();showBanner("success","Local prediction history cleared.");}});
  $("export-history").addEventListener("click",()=>{
    const rows=getPredictions();if(!rows.length){showBanner("error","There is no prediction history to export.");return;}
    const csv=[["digit","confidence","model","inference_ms","created_at"],...rows.map(r=>[r.digit,r.confidence,r.model,r.latency,r.createdAt])].map(row=>row.map(v=>`"${String(v??"").replaceAll('"','""')}"`).join(",")).join("\r\n");
    const blob=new Blob([csv],{type:"text/csv;charset=utf-8"});const url=URL.createObjectURL(blob);const a=document.createElement("a");a.href=url;a.download="digitlab-prediction-history.csv";a.click();URL.revokeObjectURL(url);
  });

  function renderPrediction(data) {
    $("predicted-digit").textContent=String(data.predicted_digit);
    $("predicted-confidence").textContent=`${(data.confidence*100).toFixed(2)}% confidence`;
    $("prediction-latency").textContent=`Inference time: ${Number(data.inference_time_ms).toFixed(3)} ms`;
    if(data.preprocessed_preview){$("preprocessed-preview").src=data.preprocessed_preview;$("preprocessed-preview").classList.remove("hidden");$("preview-placeholder").classList.add("hidden");}
    $("top3-list").innerHTML="";
    (data.top3||[]).forEach((item,index)=>{const card=document.createElement("div");card.className=`top3-card ${index===0?"rank-1":""}`;const rank=document.createElement("span");rank.textContent=`#${index+1}`;const digit=document.createElement("strong");digit.textContent=String(item.digit);const probability=document.createElement("small");probability.textContent=`${(item.probability*100).toFixed(2)}%`;card.append(rank,digit,probability);$("top3-list").appendChild(card);});
    const probs=data.probabilities||[];
    document.querySelectorAll(".prob-row").forEach((row)=>{const d=Number(row.dataset.digit);const p=Number(probs[d]||0);row.classList.toggle("is-top",d===data.predicted_digit);row.querySelector(".prob-fill").style.width=`${Math.max(0,Math.min(100,p*100))}%`;row.querySelector(".prob-val").textContent=`${(p*100).toFixed(1)}%`;});
    const record={id:`${Date.now()}-${Math.random().toString(16).slice(2)}`,digit:data.predicted_digit,confidence:data.confidence,model:data.model_name||"CNN",latency:data.inference_time_ms,createdAt:new Date().toISOString(),feedback:null};
    lastPredictionRecord=record;
    const confidencePct=Number(data.confidence)*100;
    $("confidence-insight").textContent=confidencePct>=90
      ? `Strong model preference (${confidencePct.toFixed(1)}%). High confidence is useful, but it is not a guarantee of correctness.`
      : confidencePct>=60
        ? `Moderate model preference (${confidencePct.toFixed(1)}%). Review the input and the alternative class probabilities.`
        : `Low model confidence (${confidencePct.toFixed(1)}%). The model is uncertain; try a clearer, centered digit.`;
    $("feedback-status").textContent="";
    const rows=getPredictions();rows.unshift(record);setPredictions(rows);renderHistory();
  }
  async function predictDigit() {
    if(requestBusy)return;
    if(!hasInk){showBanner("error","Draw a digit or upload an image before predicting.");return;}
    requestBusy=true;$("predict-btn").disabled=true;$("predict-spinner").classList.remove("hidden");$("predict-btn-text").textContent="Predicting…";
    try{
      const response=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({image:canvas.toDataURL("image/png")})});
      const data=await response.json();
      if(!response.ok)throw new Error(data.error||"Prediction request failed.");
      renderPrediction(data);showBanner("success","Prediction completed successfully.");
    }catch(error){showBanner("error",error.message||"Unable to reach the prediction service.");}
    finally{requestBusy=false;$("predict-btn").disabled=false;$("predict-spinner").classList.add("hidden");$("predict-btn-text").textContent="Predict digit";}
  }
  // QUICK DEMO GALLERY
  document.querySelectorAll(".demo-digit-btn").forEach((button) => {
    button.addEventListener("click", () => {
      if (requestBusy) return;

      const digit = button.dataset.demoDigit;
      const imageUrl = `/static/demo_digits/digit_${digit}.png`;
      const image = new Image();

      image.onload = () => {
        saveSnapshot(undoStack);
        redoStack = [];

        ctx.fillStyle = "#000";
        ctx.fillRect(0, 0, 280, 280);

        const padding = 28;
        const scale = Math.min(
          (280 - padding * 2) / image.width,
          (280 - padding * 2) / image.height
        );
        const width = image.width * scale;
        const height = image.height * scale;

        ctx.drawImage(
          image,
          (280 - width) / 2,
          (280 - height) / 2,
          width,
          height
        );

        refreshInk();
        resetPrediction();

        document.querySelectorAll(".demo-digit-btn").forEach((item) => {
          item.classList.toggle("active", item === button);
        });

        $("demo-gallery-status").textContent =
          `Sample digit ${digit} loaded. Click Predict digit to test the CNN.`;

        showBanner("success", `Demo digit ${digit} loaded into the canvas.`);
      };

      image.onerror = () => {
        showBanner("error", `Unable to load demo digit ${digit}.`);
      };

      image.src = imageUrl;
    });
  });

  // ANALYTICS: browser-local prediction activity only (not test-set metrics).
  function renderAnalytics() {
    const rows=getPredictions();
    $("analytics-total").textContent=String(rows.length);
    if(!rows.length){
      $("analytics-confidence").textContent="—";$("analytics-common").textContent="—";$("analytics-latency").textContent="—";
      $("analytics-digit-chart").innerHTML='<p class="muted">No predictions saved yet.</p>';
      $("analytics-confidence-chart").innerHTML='<p class="muted">No confidence data yet.</p>';
      $("analytics-summary").textContent="Make predictions in Recognition Studio to populate your dashboard.";return;
    }
    const counts=Array(10).fill(0);rows.forEach(r=>{const d=Number(r.digit);if(Number.isInteger(d)&&d>=0&&d<=9)counts[d]++;});
    const common=Math.max(...counts);const avg=rows.reduce((a,r)=>a+Number(r.confidence||0),0)/rows.length;
    const latency=rows.reduce((a,r)=>a+Number(r.latency||0),0)/rows.length;
    $("analytics-confidence").textContent=`${(avg*100).toFixed(1)}%`;$("analytics-common").textContent=String(counts.indexOf(common));
    $("analytics-latency").textContent=`${latency.toFixed(2)} ms`;
    const maxCount=Math.max(1,...counts);
    $("analytics-digit-chart").innerHTML=counts.map((count,d)=>`<div class="analytics-bar-row"><span>${d}</span><div class="analytics-bar-track"><i style="width:${count/maxCount*100}%"></i></div><b>${count}</b></div>`).join("");
    const ranges=[["0–59%",0,.6],["60–79%",.6,.8],["80–89%",.8,.9],["90–100%",.9,1.001]];
    const bucket=ranges.map(([label,min,max])=>({label,count:rows.filter(r=>Number(r.confidence)>=min&&Number(r.confidence)<max).length}));
    const maxBucket=Math.max(1,...bucket.map(b=>b.count));
    $("analytics-confidence-chart").innerHTML=bucket.map(b=>`<div class="analytics-bar-row"><span>${b.label}</span><div class="analytics-bar-track"><i style="width:${b.count/maxBucket*100}%"></i></div><b>${b.count}</b></div>`).join("");
    const correct=rows.filter(r=>r.feedback==="correct").length, incorrect=rows.filter(r=>r.feedback==="incorrect").length;
    $("analytics-summary").textContent=`${rows.length} saved predictions · ${correct} marked correct · ${incorrect} marked incorrect. Activity is stored locally in this browser.`;
  }

  function markFeedback(value) {
    if(!lastPredictionRecord){showBanner("error","Run a prediction before submitting feedback.");return;}
    const rows=getPredictions();const record=rows.find(r=>r.id===lastPredictionRecord.id);
    if(record){record.feedback=value;setPredictions(rows);$("feedback-status").textContent=value==="correct"?"Marked correct.":"Marked incorrect.";renderAnalytics();}
  }
  $("feedback-correct")?.addEventListener("click",()=>markFeedback("correct"));
  $("feedback-wrong")?.addEventListener("click",()=>markFeedback("incorrect"));

  // BATCH RECOGNITION
  const fileToDataUrl=file=>new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(new Error(`Could not read ${file.name}`));reader.readAsDataURL(file);});
  $("batch-run")?.addEventListener("click",async()=>{
    const files=Array.from($("batch-files").files||[]);
    if(!files.length){showBanner("error","Select at least one image.");return;}
    if(files.length>10){showBanner("error","Select no more than 10 images.");return;}
    const valid=files.filter(f=>["image/png","image/jpeg","image/webp"].includes(f.type)&&f.size<=5*1024*1024);
    if(valid.length!==files.length){showBanner("error","Every file must be PNG, JPEG or WebP and no larger than 5 MB.");return;}
    const button=$("batch-run");button.disabled=true;$("batch-status").textContent="Preparing images and running predictions…";
    try{
      const images=await Promise.all(valid.map(fileToDataUrl));
      const response=await fetch("/api/batch-predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({images})});
      const data=await response.json();if(!response.ok)throw new Error(data.error||"Batch prediction failed.");
      batchResults=data.results.map((r,i)=>({...r,fileName:valid[i].name}));
      const saved=getPredictions();
      batchResults.forEach(r=>{if(r.status==="success")saved.unshift({id:`${Date.now()}-${Math.random().toString(16).slice(2)}`,digit:r.predicted_digit,confidence:r.confidence,model:r.model_name||"CNN",latency:r.inference_time_ms,createdAt:new Date().toISOString(),feedback:null,source:"batch",fileName:r.fileName});});
      setPredictions(saved);renderBatchResults();$("batch-status").textContent=`Completed ${batchResults.filter(r=>r.status==="success").length} of ${batchResults.length} images.`;showBanner("success","Batch recognition completed.");
    }catch(error){$("batch-status").textContent=error.message;showBanner("error",error.message);}
    finally{button.disabled=false;}
  });
  function renderBatchResults(){
    const body=$("batch-results");body.innerHTML="";
    if(!batchResults.length){body.innerHTML='<tr><td colspan="5" class="empty-cell">No batch results.</td></tr>';return;}
    batchResults.forEach(r=>{const tr=document.createElement("tr");const values=[r.fileName,r.status==="success"?r.predicted_digit:"—",r.status==="success"?`${(r.confidence*100).toFixed(2)}%`:"—",r.status==="success"?`${r.inference_time_ms} ms`:"—",r.status==="success"?"Complete":r.error];values.forEach(v=>{const td=document.createElement("td");td.textContent=String(v);tr.appendChild(td);});body.appendChild(tr);});
    $("batch-export").disabled=!batchResults.some(r=>r.status==="success");
  }
  $("batch-export")?.addEventListener("click",()=>{
    const rows=[["file","status","digit","confidence","inference_ms","error"],...batchResults.map(r=>[r.fileName,r.status,r.predicted_digit??"",r.confidence??"",r.inference_time_ms??"",r.error??""])];
    downloadText("digitlab-batch-results.csv",rows.map(row=>row.map(v=>`"${String(v).replaceAll('"','""')}"`).join(",")).join("\r\n"),"text/csv");
  });

  // IMAGE PROCESSING LAB: uses the same backend preprocessing function as prediction.
  $("inspect-run")?.addEventListener("click",async()=>{
    const file=$("inspect-file").files?.[0];if(!file){showBanner("error","Choose an image to inspect.");return;}
    if(!["image/png","image/jpeg","image/webp"].includes(file.type)||file.size>5*1024*1024){showBanner("error","Choose a PNG, JPEG or WebP image up to 5 MB.");return;}
    $("inspect-run").disabled=true;$("inspect-status").textContent="Analyzing with the production preprocessing pipeline…";
    try{
      const response=await fetch("/api/inspect-image",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({image:await fileToDataUrl(file)})});
      const data=await response.json();if(!response.ok)throw new Error(data.error||"Image analysis failed.");
      $("inspect-grayscale").src=data.grayscale_preview;$("inspect-grayscale").classList.remove("hidden");$("inspect-original-placeholder").classList.add("hidden");
      $("inspect-model-input").src=data.model_input_preview;$("inspect-model-input").classList.remove("hidden");$("inspect-model-placeholder").classList.add("hidden");
      const bounds=data.bounding_box?`${data.bounding_box.width} × ${data.bounding_box.height} px`:"Not detected";
      $("inspect-facts").innerHTML=`<div><small>Original dimensions</small><b>${data.original_width} × ${data.original_height}</b></div><div><small>Detected bounds</small><b>${bounds}</b></div><div><small>Normalization</small><b>${data.normalization}</b></div>`;
      $("inspect-status").textContent="Image inspection completed. The final model input is the exact preprocessing output used by inference.";
    }catch(error){$("inspect-status").textContent=error.message;showBanner("error",error.message);}
    finally{$("inspect-run").disabled=false;}
  });

  // MODEL MONITORING
  async function refreshMonitoring(){
    $("monitor-status").textContent="Checking";$("monitor-status-note").textContent="Contacting Flask health endpoint…";
    try{
      const response=await fetch("/health",{cache:"no-store"});const data=await response.json();if(!response.ok)throw new Error("Health endpoint unavailable.");
      $("monitor-status").textContent=data.model_loaded?"ONLINE":"DEGRADED";
      $("monitor-status-note").textContent=data.model_loaded?"Application and CNN are loaded.":(data.error||"Model not loaded.");
      $("monitor-parameters").textContent=data.model_parameters?Number(data.model_parameters).toLocaleString():"—";
      $("monitor-uptime").textContent=data.uptime_seconds!=null?`${Math.floor(data.uptime_seconds/60)}m`:"—";
      $("monitor-input").textContent=data.model_input_shape?data.model_input_shape.slice(1).join("×"):"—";
      $("monitor-facts").innerHTML=`<div><small>Python</small><b>${data.python_version||"—"}</b></div><div><small>TensorFlow</small><b>${data.tensorflow_version||"—"}</b></div><div><small>Model input</small><b>${data.model_input_shape?data.model_input_shape.join(" × "):"—"}</b></div>`;
    }catch(error){$("monitor-status").textContent="UNAVAILABLE";$("monitor-status-note").textContent=error.message;}
  }
  $("monitor-refresh")?.addEventListener("click",refreshMonitoring);

  // AI PRACTICE MODE: session-only score; it never trains or modifies the CNN.
  const practiceCanvas=$("practice-canvas");let practiceCtx=null,practiceDrawing=false,practiceLast=null,practiceTarget=0,practiceAttempts=0,practiceMatches=0;
  if(practiceCanvas){
    practiceCtx=practiceCanvas.getContext("2d");practiceCtx.fillStyle="#000";practiceCtx.fillRect(0,0,280,280);
    function nextPractice(){practiceTarget=Math.floor(Math.random()*10);$("practice-target").textContent=String(practiceTarget);$("practice-feedback").textContent="Draw the requested digit, then check your answer.";}
    function practicePoint(e){const r=practiceCanvas.getBoundingClientRect();return{x:(e.clientX-r.left)*280/r.width,y:(e.clientY-r.top)*280/r.height};}
    practiceCanvas.addEventListener("pointerdown",e=>{practiceDrawing=true;practiceLast=practicePoint(e);practiceCanvas.setPointerCapture(e.pointerId);practiceCtx.strokeStyle="#fff";practiceCtx.fillStyle="#fff";practiceCtx.lineWidth=18;practiceCtx.lineCap="round";practiceCtx.beginPath();practiceCtx.arc(practiceLast.x,practiceLast.y,9,0,Math.PI*2);practiceCtx.fill();});
    practiceCanvas.addEventListener("pointermove",e=>{if(!practiceDrawing)return;const p=practicePoint(e);practiceCtx.beginPath();practiceCtx.moveTo(practiceLast.x,practiceLast.y);practiceCtx.lineTo(p.x,p.y);practiceCtx.stroke();practiceLast=p;});
    ["pointerup","pointercancel"].forEach(name=>practiceCanvas.addEventListener(name,()=>{practiceDrawing=false;practiceLast=null;}));
    $("practice-clear").addEventListener("click",()=>{practiceCtx.fillStyle="#000";practiceCtx.fillRect(0,0,280,280);});
    $("practice-new").addEventListener("click",()=>{practiceCtx.fillStyle="#000";practiceCtx.fillRect(0,0,280,280);nextPractice();});
    $("practice-check").addEventListener("click",async()=>{
      const image=practiceCanvas.toDataURL("image/png");
      try{
        const response=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({image})});const data=await response.json();if(!response.ok)throw new Error(data.error||"Prediction failed.");
        practiceAttempts++;const matched=data.predicted_digit===practiceTarget;if(matched)practiceMatches++;
        $("practice-attempts").textContent=String(practiceAttempts);$("practice-matches").textContent=String(practiceMatches);
        $("practice-feedback").textContent=`CNN predicted ${data.predicted_digit} (${(data.confidence*100).toFixed(1)}% confidence). ${matched?"Correct match!":"Not a match — try another drawing."}`;
      }catch(error){$("practice-feedback").textContent=error.message;}
    });
    nextPractice();
  }

  // REPORTS / EXPORT
  function downloadText(name,content,type){const blob=new Blob([content],{type:`${type};charset=utf-8`});const url=URL.createObjectURL(blob);const a=document.createElement("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  $("report-csv")?.addEventListener("click",()=>$("export-history").click());
  $("report-json")?.addEventListener("click",()=>downloadText("digitlab-predictions.json",JSON.stringify({exported_at:new Date().toISOString(),records:getPredictions()},null,2),"application/json"));
  $("report-print")?.addEventListener("click",async()=>{
    try{
      const response=await fetch("/api/model-info");const data=await response.json();const m=data.metadata||{};const metrics=m.test_metrics||{};
      const win=window.open("","_blank");if(!win){showBanner("error","Allow pop-ups to open the print report.");return;}
      win.document.write(`<!doctype html><html><head><title>DigitLab Project Summary</title><style>body{font:14px Arial;color:#17243a;max-width:850px;margin:40px auto;padding:0 24px}h1,h2{color:#174ea6}table{border-collapse:collapse;width:100%}td,th{padding:10px;border:1px solid #d8e1ef;text-align:left}.metric{display:inline-block;padding:14px;margin:6px;background:#edf4ff;border-radius:8px}</style></head><body><h1>DigitLab · Group 06</h1><p>Injibara University · Software Engineering · Machine Learning</p><h2>Model evaluation</h2><div class="metric"><b>${(Number(metrics.accuracy||0)*100).toFixed(2)}%</b><br>Test accuracy</div><div class="metric"><b>${Number(metrics.misclassified_count||0)}</b><br>Misclassified</div><div class="metric"><b>${Number(m.architecture_details?.parameters||0).toLocaleString()}</b><br>Parameters</div><h2>Model details</h2><p>${m.model_name||"CNN"} · 28 × 28 grayscale · 10 digit classes</p><h2>Prediction activity</h2><p>${getPredictions().length} browser-local prediction records. Exported ${new Date().toLocaleString()}.</p><p><small>Evaluation figures are reproduced from the supplied project metadata. Browser activity is not the held-out test-set evaluation.</small></p><script>window.onload=()=>window.print()<\/script></body></html>`);
      win.document.close();
    }catch(error){showBanner("error",error.message);}
  });

  // LOCAL DISPLAY PROFILE (not authentication).
  let profilePhotoBlob = null;
  let profilePhotoRemoveRequested = false;
  let profilePhotoObjectUrl = null;

  function openProfileDatabase() {
    return new Promise((resolve, reject) => {
      if (!window.indexedDB) {
        reject(new Error("Your browser does not support local photo storage."));
        return;
      }

      const request = indexedDB.open("digitlab-profile-db", 1);

      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains("profile")) {
          db.createObjectStore("profile");
        }
      };

      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  async function saveProfilePhoto(blob) {
    const db = await openProfileDatabase();

    return new Promise((resolve, reject) => {
      const transaction = db.transaction("profile", "readwrite");
      transaction.objectStore("profile").put(blob, "avatar");
      transaction.oncomplete = () => {
        db.close();
        resolve();
      };
      transaction.onerror = () => {
        const error = transaction.error;
        db.close();
        reject(error);
      };
    });
  }

  async function getProfilePhoto() {
    const db = await openProfileDatabase();

    return new Promise((resolve, reject) => {
      const transaction = db.transaction("profile", "readonly");
      const request = transaction.objectStore("profile").get("avatar");

      request.onsuccess = () => {
        const result = request.result || null;
        db.close();
        resolve(result);
      };

      request.onerror = () => {
        const error = request.error;
        db.close();
        reject(error);
      };
    });
  }

  async function deleteProfilePhoto() {
    const db = await openProfileDatabase();

    return new Promise((resolve, reject) => {
      const transaction = db.transaction("profile", "readwrite");
      transaction.objectStore("profile").delete("avatar");

      transaction.oncomplete = () => {
        db.close();
        resolve();
      };

      transaction.onerror = () => {
        const error = transaction.error;
        db.close();
        reject(error);
      };
    });
  }

  function profileInitials(name) {
    return name
      ? name.trim().split(/\s+/).slice(0, 2).map(part => part[0]).join("").toUpperCase()
      : "G6";
  }

  function renderProfilePhoto(blob, name) {
    const targets = [
      $("profile-photo-preview"),
      $("workspace-avatar")
    ].filter(Boolean);

    if (profilePhotoObjectUrl) {
      URL.revokeObjectURL(profilePhotoObjectUrl);
      profilePhotoObjectUrl = null;
    }

    const initials = profileInitials(name);

    if (blob) {
      profilePhotoObjectUrl = URL.createObjectURL(blob);
    }

    targets.forEach(target => {
      target.replaceChildren();

      if (profilePhotoObjectUrl) {
        const image = document.createElement("img");
        image.src = profilePhotoObjectUrl;
        image.alt = "Profile photo";
        image.style.width = "100%";
        image.style.height = "100%";
        image.style.objectFit = "cover";
        image.style.borderRadius = "inherit";
        target.appendChild(image);
      } else {
        target.textContent = initials;
      }
    });
  }

  async function loadProfile() {
    try {
      const profile = JSON.parse(
        localStorage.getItem("digitlab.profile.v1") || "{}"
      );

      $("profile-name").value = profile.name || "";
      $("profile-email").value = profile.email || "";
      $("profile-bio").value = profile.bio || "";

      $("profile-display-name").textContent = profile.name || "Your Name";
      $("profile-display-email").textContent =
        profile.email || "Add your email address";

      profilePhotoBlob = await getProfilePhoto();
      profilePhotoRemoveRequested = false;
      renderProfilePhoto(profilePhotoBlob, profile.name || "");

    } catch (error) {
      console.error("Profile loading failed:", error);
      $("profile-status").textContent =
        "Unable to load the saved profile or photo.";
    }
  }

  $("profile-photo-input")?.addEventListener("change", event => {
    const file = event.target.files?.[0];
    if (!file) return;

    const supportedTypes = ["image/jpeg", "image/png"];

    if (!supportedTypes.includes(file.type)) {
      showBanner("error", "Please select a JPG, JPEG or PNG image.");
      event.target.value = "";
      return;
    }

    profilePhotoBlob = file;
    profilePhotoRemoveRequested = false;

    const previewUrl = URL.createObjectURL(file);
    const preview = $("profile-photo-preview");

    if (preview) {
      preview.replaceChildren();
      const image = document.createElement("img");
      image.src = previewUrl;
      image.alt = "Selected profile photo preview";
      image.style.width = "100%";
      image.style.height = "100%";
      image.style.objectFit = "cover";
      image.style.borderRadius = "inherit";
      preview.appendChild(image);
    }

    $("profile-status").textContent =
      "Photo preview ready. Select Save Profile Changes to store it.";
  });

  $("profile-remove-photo")?.addEventListener("click", () => {
    profilePhotoBlob = null;
    profilePhotoRemoveRequested = true;

    const input = $("profile-photo-input");
    if (input) input.value = "";

    renderProfilePhoto(null, $("profile-name").value.trim());
    $("profile-status").textContent =
      "Photo removal selected. Save your profile to confirm.";
  });

  $("profile-save")?.addEventListener("click", async () => {
    const name = $("profile-name").value.trim();
    const email = $("profile-email").value.trim();
    const bio = $("profile-bio").value.trim();

    if (
      name.length > 80 ||
      bio.length > 300 ||
      (email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email))
    ) {
      showBanner("error", "Please enter a valid name, email and bio.");
      return;
    }

    const saveButton = $("profile-save");
    saveButton.disabled = true;
    saveButton.textContent = "Saving...";

    try {
      if (profilePhotoRemoveRequested) {
        await deleteProfilePhoto();
      } else if (profilePhotoBlob) {
        await saveProfilePhoto(profilePhotoBlob);
      }

      const profile = { name, email, bio };
      localStorage.setItem("digitlab.profile.v1", JSON.stringify(profile));

      profilePhotoBlob = profilePhotoRemoveRequested
        ? null
        : profilePhotoBlob;

      profilePhotoRemoveRequested = false;

      $("profile-display-name").textContent = name || "Your Name";
      $("profile-display-email").textContent =
        email || "Add your email address";

      renderProfilePhoto(profilePhotoBlob, name);

      $("profile-status").textContent =
        "Profile saved successfully in this browser.";

      showBanner("success", "Workspace profile saved.");

    } catch (error) {
      console.error("Profile save failed:", error);
      showBanner(
        "error",
        "Could not save the profile photo. Browser storage may be full or unavailable."
      );
      $("profile-status").textContent =
        "Save failed. Try a smaller image or check browser storage.";
    } finally {
      saveButton.disabled = false;
      saveButton.textContent = "Save Profile Changes";
    }
  });
  $("predict-btn").addEventListener("click",predictDigit);
  document.addEventListener("keydown",(event)=>{
    const tag=event.target?.tagName?.toLowerCase();
    if(["input","textarea"].includes(tag))return;
    if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==="z"){event.preventDefault();$("undo-btn").click();}
    else if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==="y"){event.preventDefault();$("redo-btn").click();}
    else if(event.key==="Delete" && $("page-studio").classList.contains("active"))clearCanvasWithUndo();
    else if(event.key==="Enter" && $("page-studio").classList.contains("active"))predictDigit();
  });
  updateHistoryCount();

  $("contact-form").addEventListener("submit",async(event)=>{
    event.preventDefault();const form=event.currentTarget;const button=$("contact-submit");const feedback=$("contact-feedback");
    button.disabled=true;button.textContent="Sending…";feedback.textContent="";
    const values=Object.fromEntries(new FormData(form).entries());
    try{
      const response=await fetch("/api/contact",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(values)});
      const data=await response.json();if(!response.ok)throw new Error(data.error||"Message could not be submitted.");
      feedback.textContent=data.message||"Message received.";form.reset();showBanner("success","Your contact message was received.");
    }catch(error){feedback.textContent=error.message;feedback.style.color="var(--red)";}
    finally{button.disabled=false;button.innerHTML='Send message <span>→</span>';}
  });
})();
