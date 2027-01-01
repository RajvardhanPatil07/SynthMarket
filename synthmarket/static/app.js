function setupResearchWorkspace() {
  const $ = (id) => document.getElementById(id);
  const status = $("researchStatus");
  const tabs = [...document.querySelectorAll("[data-research-tab]")];
  const views = {
    arenaPanel: {title: "Model Arena", description: "Select generators using rolling validation and reserve the final test for the winner.",
      output: "Model fidelity", subtitle: "Distribution, tail risk and temporal dependence on held-out data.",
      action: "Run the blind benchmark", detail: "Compare candidates on rolling validation only; the final holdout is reserved for the selected model."},
    scenarioPanel: {title: "Scenario Studio", description: "Explore conditional market shocks and the threshold needed to breach your risk limit.",
      output: "Scenario analysis", subtitle: "Empirical outcomes under your simulated assumptions.",
      action: "Generate a conditional scenario or reverse stress test", detail: "Inspect equity quantiles, loss frequencies, maximum drawdown and the finite shock search."},
    executionPanel: {title: "Strategy Stress Test", description: "Test strategy robustness under execution friction and chronological validation.",
      output: "Execution research", subtitle: "Compare net returns and adverse outcomes across independent paths.",
      action: "Run execution research to inspect robustness", detail: "Held-out execution, walk-forward folds and synthetic paths use next-bar fills and a cash ledger."},
    qualityPanel: {title:"Data Quality",description:"Detect malformed columns and ambiguous availability before training.",
      output:"Data quality report",subtitle:"Coverage checks are distinct from verified provenance.",action:"Inspect the selected dataset",detail:"Use the raw CSV inspector before proceeding."},
    portfolioPanel: {title:"Portfolio Risk",description:"Stress custom asset weights and reconcile tail-loss contributions.",
      output:"Portfolio risk",subtitle:"Hypothetical joint scenarios and concentration.",action:"Run a weighted portfolio scenario",detail:"Choose the Portfolio demo or upload aligned closes."},
    dynamicPanel: {title:"Dynamic Risk",description:"Compare dynamic and constant conditional covariance and check coverage.",
      output:"Dependence and scenario analysis",subtitle:"Training-only fit, separate calibration and holdout.",action:"Estimate dynamic dependence",detail:"Use Portfolio demo for multi-asset correlation."},
    factorsPanel: {title:"Factor Lab",description:"Select predeclared causal signals with separate validation and final test.",
      output:"Factor evidence",subtitle:"Cost-aware validation and overfitting diagnostics.",action:"Run factor exploration",detail:"Cross-sectional metrics require multiple assets."},
    replayPanel: {title:"Market Replay",description:"Reconcile simulated execution against an independent event ledger.",
      output:"Replay reconciliation",subtitle:"Trace positions, cash and fills.",action:"Run deterministic market replay",detail:"Select Market demo or upload OHLCV."},
    foundationPanel: {title:"Foundation Arena",description:"Evaluate forecast distributions and external-model eligibility.",
      output:"Forecast evidence",subtitle:"Statistical scoring and weights provenance.",action:"Run foundation benchmark",detail:"Only actual evaluated models appear in the score table."},
    reportsPanel: {title: "Experiment Reports", description: "Revisit completed experiments and export reproducible reports.",
      output: "Report preview", subtitle: "Open a report to inspect its results and provenance.",
      action: "Select a completed experiment", detail: "Run an experiment in the other workspaces first. Save reports explicitly on this device or export/import JSON."},
  };
  const names = {benchmark:"Legacy fidelity", blind:"Blind benchmark", scenario:"Scenario Studio", reverse:"Reverse stress", execution:"Strategy Stress Test", quality:"Data Quality", portfolio:"Portfolio Risk", dynamic:"Dynamic Risk", factors:"Factor Lab", replay:"Market Replay", foundation:"Foundation Arena"};
  const modelNames = {"block-bootstrap":"Block bootstrap","stationary-bootstrap":"Stationary bootstrap","garch":"Gaussian GARCH",
    "student-t-garch":"Student-t GARCH","gjr-garch":"GJR-GARCH","regime-switching":"Regime switching"};
  const toolView = tool => ({benchmark:"arenaPanel",blind:"arenaPanel",reverse:"scenarioPanel"})[tool] || tool+"Panel";
  let csv = null, demo = "market", report = null, activeView = "arenaPanel", runningView = null, selectedPoint = null;
  let fileRequest = 0;
  const history = [], latest = new Map(), errors = new Map(), reportInputs = new WeakMap();
  const formByTool = Object.fromEntries(Object.keys(names).map(tool=>[tool,toolView(tool).replace("Panel","Form")]));
  const canvas = $("researchChart");
  function el(tag, content, cls) {
    const node = document.createElement(tag);
    if (content !== undefined) node.textContent = String(content);
    if (cls) node.className = cls;
    return node;
  }
  function display(value) {
    if (value === null || value === undefined || (typeof value === "number" && !Number.isFinite(value))) return "—";
    if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toPrecision(5);
    return String(value);
  }
  const percent = (value) => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
  const numeric = (value, digits = 4) => Number.isFinite(value) ? value.toFixed(digits) : "—";
  const friendly = (key) => key.replaceAll("_", " ");
  function setStatus(text, state = "idle") {
    status.textContent = text; status.dataset.state = state;
    $("resultsPanel").setAttribute("aria-busy", String(state === "running"));
  }
  function activate(tab, userInitiated = false) {
    activeView = tab.dataset.researchTab;
    tabs.forEach((item) => {
      const active = item === tab;
      item.classList.toggle("active", active);
      item.setAttribute("aria-selected", String(active));
      item.tabIndex = active ? 0 : -1;
      $(item.dataset.researchTab).hidden = !active;
    });
    $("labGrid").dataset.view = activeView;
    const view = views[activeView];
    $("researchTitle").textContent = view.title;
    $("researchDescription").textContent = view.description; $("resultTitle").textContent = view.output;
    $("resultSubtitle").textContent = view.subtitle;
    updateResult();
    if (userInitiated) tab.scrollIntoView({block:"nearest",inline:"nearest"});
    if (userInitiated) window.scrollTo({top: 0, behavior: "instant"});
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activate(tab, true));
    tab.addEventListener("keydown", (event) => {
      const offsets = {ArrowLeft:-1,ArrowRight:1,ArrowUp:-1,ArrowDown:1};
      let next = index;
      if (event.key in offsets) next = (index + offsets[event.key] + tabs.length) % tabs.length;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = tabs.length - 1;
      else return;
      event.preventDefault(); activate(tabs[next], true); tabs[next].focus({preventScroll:true});
    });
  });
  const themeButton = $("researchTheme");
  function theme(value) {
    document.documentElement.dataset.theme = value === "dark" ? "dark" : "light";
    try { localStorage.setItem("synthmarket-theme", value); } catch (_) { /* storage unavailable */ }
    themeButton.textContent = value === "dark" ? "Light" : "Dark";
    themeButton.setAttribute("aria-label", value === "dark" ? "Switch to light theme" : "Switch to dark theme");
    drawChart();
    paintFixture();
  }
  let initial = "light";
  try { initial = localStorage.getItem("synthmarket-theme") || "light"; } catch (_) { /* storage unavailable */ }
  themeButton.addEventListener("click", () => theme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
  function datasetStatus(message, uploaded = false) {
    $("dataStatus").textContent = message;
    $("dataMeta").textContent = uploaded ? "Uploaded locally · validated when research runs" : demo==="portfolio" ? "420 observations · 3 aligned assets · synthetic fixture" : "420 observations · OHLCV · synthetic fixture";
    if (!report && !runningView) showEmpty();
    refreshReportContext();
  }
  let readingFile = false;
  function syncRunButtons() {
    document.querySelectorAll("form button[type=submit]").forEach(button => {
      button.disabled = readingFile || runningView !== null;
    });
    const prior=latest.get("arenaPanel"), used=prior&&reportInputs.get(prior);
    const now=inputSnapshot($("arenaForm"));
    $("evaluateFinal").disabled=readingFile||runningView!==null||prior?.tool!=="blind"||
      prior.result?.final?.status!=="not_run"||!prior.result?.selected||!used||
      used.csv!==now.csv||used.demo!==now.demo||used.seed!==now.seed||used.values!==now.values;
  }
  $("researchCsv").addEventListener("change", async () => {
    const file = $("researchCsv").files[0];
    if (!file) return;
    const sequence = ++fileRequest;
    readingFile = true;
    syncRunButtons();
    $("dataStatus").textContent = "Reading CSV…";
    try {
      if (file.size > 512000) throw new Error("File exceeds 512 KB");
      const content = await file.text();
      if (sequence !== fileRequest) return;
      if (!content.trim()) throw new Error("CSV is empty");
      csv = content;
      datasetStatus(file.name, true);
    } catch (error) {
      if (sequence !== fileRequest) return;
      $("researchCsv").value = "";
      csv = null;
      datasetStatus((error.message || "Cannot read CSV") + ". Demo selected.");
    } finally {
      if (sequence === fileRequest) {
        readingFile = false;
        syncRunButtons();
      }
    }
  });
  $("resetDataset").addEventListener("click", () => {
    fileRequest++;
    readingFile = false;
    syncRunButtons();
    csv = null; demo = "market";
    $("researchCsv").value = "";
    datasetStatus("Simulated market demo selected");
  });
  $("portfolioDemo").addEventListener("click", () => {
    fileRequest++; readingFile=false; syncRunButtons();
    csv=null; demo="portfolio"; $("researchCsv").value="";
    datasetStatus("Simulated portfolio demo selected");
  });
  function modelCount() {
    const count = document.querySelectorAll("#arenaForm input[name=models]:checked").length;
    $("modelCount").textContent = count < 1 || count > 4
      ? `${count} selected · Choose 1–4`
      : `${count} / 4 selected`;
    $("modelCount").style.color = count < 1 || count > 4 ? "var(--color-negative)" : "";
    if(count >= 1 && count <= 4 && errors.get("arenaPanel") === "Choose one to four models") { errors.delete("arenaPanel"); if(activeView === "arenaPanel") updateResult(); }
  }
  $("arenaForm").addEventListener("change", modelCount);
  function inputSnapshot(form) {
    return {csv,demo,seed:String($("researchSeed").value),values:JSON.stringify([...new FormData(form)])};
  }
  function refreshReportContext() {
    syncRunButtons();
    const notice = $("previousRunNotice");
    if(!notice||!report||activeView==="reportsPanel") return;
    if (errors.has(activeView)) return;
    const used=reportInputs.get(report), now=inputSnapshot($(formByTool[report.tool]));
    notice.hidden=!used || (used.csv===now.csv && used.demo===now.demo && used.seed===now.seed && used.values===now.values);
  }
  [...new Set(Object.values(formByTool))].forEach(id=>$(id).addEventListener("input",refreshReportContext));
  $("researchSeed").addEventListener("input",refreshReportContext);
  function table(obj) {
    const t = el("table"), tbody = el("tbody"); t.append(tbody);
    Object.entries(obj).forEach(([key, value]) => {
      const row = el("tr"), th = el("th", friendly(key)); th.scope = "row";
      row.append(th, el("td", display(value))); tbody.append(row);
    });
    return t;
  }
  function render(value, depth = 0) {
    const wrap = el("div");
    if (value === null || typeof value !== "object") { wrap.textContent = display(value); return wrap; }
    const entries = Object.entries(value);
    if (Array.isArray(value) && value.every((v) => v === null || typeof v !== "object")) {
      wrap.textContent = value.length > 15 ? `${value.length} observations · export JSON for full series` : value.map(display).join(", ");
      return wrap;
    }
    const scalar = Object.fromEntries(entries.filter(([,v]) => v === null || typeof v !== "object"));
    if (Object.keys(scalar).length) wrap.append(table(scalar));
    entries.filter(([,v]) => v !== null && typeof v === "object").forEach(([key,val]) => {
      const details = el("details"); details.append(el("summary", friendly(key)));
      if (depth >= 4 || (Array.isArray(val) && val.length > 40)) details.append(el("p", "Full details are available in the JSON report."));
      else details.append(render(val, depth + 1));
      wrap.append(details);
    });
    return wrap;
  }
  function download(value) {
    const blob = new Blob([JSON.stringify(value, null, 2)], {type:"application/json"});
    const href = URL.createObjectURL(blob), link = el("a");
    link.href = href; link.download = `synthmarket-${value.tool}.json`;
    document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(href), 1000);
  }
  function refreshHistory() {
    const h = $("researchHistory"); h.replaceChildren(); refreshCompareOptions();
    if (!history.length) { h.append(el("p", "No completed reports yet. Run a research workflow to create your first report.", "history-empty")); return; }
    history.forEach((item) => {
      const row = el("div", undefined, "research-history-row"), meta = el("div");
      meta.append(el("strong", names[item.tool] || item.tool, "history-name"),
        el("span", `${item.dataset.rows} observations · dataset ${item.dataset.version} · seed ${item.experiment.seed} · ${item.experiment.created_at.slice(11,19)} UTC`, "history-meta"));
      if(savedIds.has(item.experiment.experiment_id))meta.append(el("span","Saved on device","history-meta"));
      if(item.review_origin==="imported-unverified")meta.append(el("span","Imported · unverified","history-meta"));
      const view = el("button", "Open", "secondary-button"); view.type = "button";
      view.setAttribute("aria-label", `Open ${names[item.tool]} report from ${item.experiment.created_at}`);
      view.addEventListener("click", () => {
        show(item);
        setStatus(item.review_origin==="imported-unverified"?"Imported · unverified":"Complete", "complete");
        $("resultsPanel").focus({preventScroll:true});
        $("resultsPanel").scrollIntoView({block:"nearest"});
      });
      const save = el("button", "JSON", "secondary-button"); save.type = "button";
      save.setAttribute("aria-label", `Export ${names[item.tool]} JSON from ${item.experiment.created_at}`); save.addEventListener("click", () => download(item));
      row.append(meta,view,save); h.append(row);
    });
  }
  const libraryKey="synthmarket-report-library-v1";
  const savedIds=new Set();
  function validReport(item) {
    return item && typeof item==="object" && Object.hasOwn(names,item.tool) &&
      item.dataset && typeof item.dataset.version==="string" && Number.isFinite(item.dataset.rows) &&
      item.experiment && typeof item.experiment.experiment_id==="string" &&
      typeof item.experiment.created_at==="string" && typeof item.experiment.config_hash==="string" &&
      item.result && typeof item.result==="object" && !Array.isArray(item.result) && typeof item.source==="string";
  }
  function storedReports() {
    try {
      const values=JSON.parse(localStorage.getItem(libraryKey)||"[]");
      return Array.isArray(values)?values.filter(validReport).slice(0,12):[];
    } catch (_) { return []; }
  }
  function restoreReports(){
    for(const item of storedReports()){savedIds.add(item.experiment.experiment_id);history.push(item);}
  }
  function libraryStatus(text){$("reportStorageStatus").textContent=text;}
  function saveReport(){
    if(!report||!validReport(report))return;
    try {
      const id=report.experiment.experiment_id;
      const values=[report,...storedReports().filter(item=>item.experiment.experiment_id!==id)].slice(0,12);
      const json=JSON.stringify(values);
      if(json.length>4_000_000)throw new Error("Report library is too large; use Export JSON.");
      localStorage.setItem(libraryKey,json);
      savedIds.clear();values.forEach(item=>savedIds.add(item.experiment.experiment_id));
      libraryStatus("Saved on this device, not on the server.");refreshHistory();
    }catch(error){libraryStatus("Could not save: "+error.message);}
  }
  $("saveLocalReport").addEventListener("click",saveReport);
  $("clearSavedReports").addEventListener("click",()=>{
    const ids=new Set(savedIds);
    if(!ids.size){libraryStatus("No saved device reports.");return;}
    if(!window.confirm("Remove the saved experiment reports from this device?"))return;
    try{localStorage.removeItem(libraryKey);savedIds.clear();
      for(let i=history.length-1;i>=0;i--)if(ids.has(history[i].experiment.experiment_id)&&!reportInputs.has(history[i]))history.splice(i,1);
      libraryStatus("Saved device reports removed.");refreshHistory();updateResult();
    }catch(error){libraryStatus("Could not clear device storage: "+error.message);}
  });
  $("importReport").addEventListener("change",async(event)=>{
    const file=event.target.files[0];if(!file)return;
    try{
      if(file.size>2_000_000)throw new Error("Report exceeds 2 MB.");
      const item=JSON.parse(await file.text());
      if(!validReport(item))throw new Error("Invalid SynthMarket report format.");
      if(history.some(x=>x.experiment.experiment_id===item.experiment.experiment_id))throw new Error("Report ID is already open.");
      history.unshift(item);if(history.length>12)history.pop();
      try {show(item);}catch(error){history.shift();updateResult();throw new Error("Invalid report contents.");}
      item.review_origin="imported-unverified";refreshHistory();setStatus("Imported · unverified","complete");
      libraryStatus("Imported for inspection; provenance is not independently verified.");
    }catch(error){libraryStatus("Import failed: "+error.message);}
    finally{event.target.value="";}
  });
  function refreshCompareOptions(){
    for (const id of ["compareReportA","compareReportB"]){
      const select=$(id), previous=select.value;select.replaceChildren();
      history.forEach(item=>{
        const option=el("option",names[item.tool]+" · "+item.dataset.version.slice(0,8)+" · seed "+item.experiment.seed);
        option.value=item.experiment.experiment_id;select.append(option);
      });
      if([...select.options].some(o=>o.value===previous))select.value=previous;
      else if(id==="compareReportB"&&select.options.length>1)select.selectedIndex=1;
    }
    const first=$("compareReportA"),second=$("compareReportB");
    if(history.length>1&&first.value===second.value)second.value=history.find(item=>item.experiment.experiment_id!==first.value).experiment.experiment_id;
    $("compareReports").disabled=history.length<2;
  }
  $("compareReports").addEventListener("click",()=>{
    const find=id=>history.find(item=>item.experiment.experiment_id===$(id).value);
    const a=find("compareReportA"),b=find("compareReportB"),out=$("reportCompareOutput");
    out.replaceChildren();
    if(!a||!b||a===b){out.textContent="Choose two different reports.";return;}
    const comparable=a.tool===b.tool&&a.dataset.fingerprint===b.dataset.fingerprint;
    out.append(el("p",comparable?"Same workflow and dataset; inspect parameter differences before interpreting results.":"Different workflow or dataset; compare provenance only, not performance.", "field-note"));
    out.append(comparisonTable(["Field","First","Second"], [
      ["Workflow",names[a.tool],names[b.tool]],["Dataset",a.dataset.version,b.dataset.version],
      ["Seed",a.experiment.seed,b.experiment.seed],["Config hash",a.experiment.config_hash.slice(0,12),b.experiment.config_hash.slice(0,12)]
    ]));
    if(comparable) {
      const scalars=Object.keys(a.result).filter(key=>typeof a.result[key]==="number"&&typeof b.result[key]==="number");
      if(scalars.length)out.append(comparisonTable(["Outcome","First","Second"],scalars.map(k=>[friendly(k),a.result[k],b.result[k]])));
      const first=primaryMetrics(a),second=primaryMetrics(b);
      const keys=Object.keys(first).filter(k=>Object.hasOwn(second,k));
      if(keys.length)out.append(comparisonTable(["Metric","First","Second"],keys.map(k=>[k,first[k],second[k]])));
    }
  });
  function primaryMetrics(item){
    const r=item.result;
    if(item.tool==="blind")return {"Selected":r.selected,"Validation score":r.ranking?.[0]?.validation_score};
    if(item.tool==="portfolio")return {"Expected shortfall":r.portfolio?.expected_shortfall,"Median return":r.portfolio?.terminal_return?.p50};
    if(item.tool==="scenario")return {"Loss fraction":r.loss_fraction,"Median return":r.terminal_return?.p50};
    if(item.tool==="reverse")return {"Minimum shock":r.minimum_crash_fraction};
    if(item.tool==="foundation")return Object.fromEntries((r.models||[]).map(m=>[m.model+" CRPS",m.metrics?.crps]));
    if(item.tool==="factors")return {"Selected":r.selected_candidate,"Final total return":r.final_test?.metrics?.net_total_return};
    return {};
  }
  function comparisonTable(headers, rows) {
    const wrapper = el("div", undefined, "result-table-wrap");
    wrapper.tabIndex = 0; wrapper.setAttribute("role", "region"); wrapper.setAttribute("aria-label", "Scrollable research comparison table");
    const t = el("table"), thead = el("thead"), tr = el("tr"), tbody = el("tbody");
    headers.forEach((value) => { const th = el("th", value); th.scope = "col"; tr.append(th); });
    thead.append(tr); t.append(thead);
    rows.forEach(([key,...values]) => {
      const entry = el("tr"), heading = el("th", display(key));
      heading.scope = "row";
      entry.append(heading);
      values.forEach(value => entry.append(el("td", display(value))));
      tbody.append(entry);
    });
    t.append(tbody); wrapper.append(t); return wrapper;
  }
  function summary(items) {
    const box = el("div", undefined, "result-summary");
    items.forEach(([label, value, note]) => {
      const stat = el("div", undefined, "result-stat");
      stat.append(el("span",label), el("strong",value)); if(note) stat.append(el("small",note)); box.append(stat);
    });
    return box;
  }
  // Generated from sample_market().Close, indexed to the first close.
  // Keep the original static plot available if the data asset fails to load.
  const price = $("price");
  let bars = [], from = 0, to = 419, cursor = to;
  function setupFixture() {
    fetch("/api/research/fixture").then(response => {
      if (!response.ok) throw new Error("Fixture unavailable");
      return response.json();
    }).then(rows => {
      if (!Array.isArray(rows) || rows.length !== 420 || !rows.every(row =>
        Array.isArray(row) && typeof row[0] === "string" && Number.isFinite(row[1]) && row[1] > 0
      ) || !price.getContext("2d")) return;
      bars = rows;
      $("fixtureChart").querySelector("svg").setAttribute("hidden", "");
      document.querySelector(".quote").hidden = price.hidden = false;
      if (typeof ResizeObserver === "function") new ResizeObserver(paintFixture).observe(price);
      else window.addEventListener("resize", paintFixture);
      paintFixture();
    }).catch(() => { /* The static SVG is already visible. */ });
    const buttons = [...document.querySelectorAll(".ranges button")];
    buttons.forEach((button, i) => button.addEventListener("click", () => {
      [from,to] = [[0,419],[0,293],[294,356],[357,419]][i];
      buttons.forEach(b => b.setAttribute("aria-pressed", String(b === button)));
      cursor = to;
      paintFixture();
    }));
    function inspectPrice(event) {
      const fraction = (event.clientX - price.getBoundingClientRect().left - 17) / (price.clientWidth - 63);
      cursor = Math.max(from, Math.min(to, Math.round(from + (to - from) * fraction)));
      paintFixture();
    }
    price.addEventListener("pointermove", inspectPrice);
    price.addEventListener("pointerdown", inspectPrice);
    price.addEventListener("pointerleave", event => {
      if (event.pointerType !== "touch") { cursor = to; paintFixture(); }
    });
    price.addEventListener("keydown", event => {
      const targets = {ArrowLeft:cursor-1, ArrowRight:cursor+1, PageDown:cursor-10, PageUp:cursor+10, Home:from, End:to};
      if (!(event.key in targets)) return;
      event.preventDefault();
      cursor = Math.max(from, Math.min(to, targets[event.key]));
      paintFixture();
    });
  }
  function paintFixture() {
    if (!bars.length || !price.clientWidth) return;
    const [date,value] = bars[cursor], change = value / bars[from][1] - 1;
    $("closeValue").textContent = value.toFixed(2);
    $("closeDelta").textContent = (change > 0 ? "+" : "") + (change * 100).toFixed(2) + "%";
    $("closeDelta").style.color = change < 0 ? "var(--color-negative)" : "var(--color-positive)";
    $("closeDate").textContent = date + "   ·   Bar " + (cursor + 1) + "   ·   Change since bar " + (from + 1);
    const w = price.clientWidth, h = price.clientHeight, scale = Math.min(devicePixelRatio || 1, 2);
    price.width = w * scale;
    price.height = h * scale;
    const ctx = price.getContext("2d"), style = getComputedStyle(document.documentElement);
    const color = key => style.getPropertyValue("--chart-" + key).trim();
    ctx.scale(scale, scale);
    const values = bars.slice(from,to+1).map(row => row[1]);
    const step = values.length > 100 ? 10 : 5;
    const low = (to-from === 419 ? 70 : Math.floor(Math.min(...values)/step)*step), high = Math.max(low + step, Math.ceil(Math.max(...values)/step)*step);
    const x = i => 17 + (w-63)*(i-from)/(to-from);
    const y = v => 15 + (h-47)*(high-v)/(high-low);
    ctx.font = "12px IBM Plex Sans, sans-serif";
    ctx.fillStyle = color("muted");
    ctx.strokeStyle = color("grid");
    ctx.textAlign = "right";
    for (let v=low; v<=high; v+=step) {
      ctx.fillText(v,w-4,y(v)+4);
      ctx.beginPath(); ctx.moveTo(0,y(v)); ctx.lineTo(w-36,y(v)); ctx.stroke();
    }
    ctx.textAlign = "center";
    const all = to-from === 419;
    for (const i of all ? [0,104,209,294,357,419] : [from,Math.round((from+to)/2),to]) {
      ctx.fillText(i+1,x(i),h-7);
      if (all && (i===294 || i===357)) {
        ctx.setLineDash([4,4]); ctx.strokeStyle=color("muted");
        ctx.beginPath(); ctx.moveTo(x(i),15); ctx.lineTo(x(i),h-32); ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    ctx.beginPath();
    values.forEach((v,i) => ctx.lineTo(x(i+from), y(v)));
    ctx.strokeStyle = color("accent"); ctx.lineWidth = 1.8; ctx.lineJoin = "round"; ctx.stroke();
    ctx.lineTo(x(to),h-32); ctx.lineTo(x(from),h-32);
    ctx.fillStyle = color("accent"); ctx.globalAlpha = .045; ctx.fill(); ctx.globalAlpha = 1;
    if (cursor !== to) {
      ctx.beginPath(); ctx.moveTo(x(cursor),15); ctx.lineTo(x(cursor),h-32);
      ctx.lineWidth=1; ctx.strokeStyle=color("muted"); ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(x(cursor),y(value),4.5,0,2*Math.PI); ctx.fill();
    ctx.strokeStyle=color("bg"); ctx.lineWidth=1.5; ctx.stroke();
  }

  function methodGraphic() {
    const target = $("methodGraphic"); target.replaceChildren();
    if (activeView === "reportsPanel") return;
    if (activeView === "arenaPanel") {
      target.append(el("p","Blind selection methodology","method-title"));
      const steps=el("div",undefined,"method-steps");
      [["~40%","Initial training"],["Expanding folds","Validation only, with embargo"],["Final 20%","Selected model only"]].forEach(([title,desc])=>{const block=el("div");block.append(el("strong",title),el("span",desc));steps.append(block);});target.append(steps);
    } else if(["scenarioPanel","executionPanel"].includes(activeView)) {
      target.append(el("p",activeView==="scenarioPanel" ? "Scenario methodology" : "Execution methodology","method-title"));
      const steps = el("div",undefined,"method-steps");
      const copy = activeView==="scenarioPanel" ? [["Calibration","Contiguous return blocks"],["Shock","Loss, volatility and correlation"],["Distribution","Path-level outcome quantiles"]]
        : [["Training","Select within each fold"],["Execution","Next-bar fills and costs"],["Validation","Unseen data & synthetic paths"]];
      copy.forEach(([title,desc])=>{const div=el("div");div.append(el("strong",title),el("span",desc));steps.append(div);});target.append(steps);
    }
  }
  function showEmpty() {
    report = null; selectedPoint = null;
    $("researchEmpty").hidden = false; $("researchLoading").hidden = true; $("researchOutput").hidden = true;
    $("researchChartWrap").hidden = true; $("researchComparison").hidden = true; $("researchDetails").hidden = true; $("downloadResearch").disabled = true; $("saveLocalReport").disabled=true;
    const view = views[activeView];
    $("emptyAction").textContent = view.action; $("emptyDetail").textContent = view.detail;
    $("fixtureChart").hidden = csv !== null || demo==="portfolio" || activeView === "reportsPanel";
    $("emptyTitle").textContent = activeView === "reportsPanel" ? "Session report library" : csv === null ? (demo==="portfolio"?"Simulated portfolio fixture":"Simulated market fixture") : "Your uploaded dataset";
    $("emptyDescription").textContent = activeView === "reportsPanel" ? "Completed experiments appear in the report list." :
      csv === null ? (demo==="portfolio"?"Three deterministic aligned assets with different exposures. No real market data.":"Deterministic demo close series, rebased to 100. No real market data.") : "The uploaded data is validated by the research engine when you run an experiment.";
    $("datasetTag").textContent = activeView === "reportsPanel" ? `${history.length} reports` : csv === null ? (demo==="portfolio"?"420 bars · 3 assets":"420 bars") : "CSV selected";
    methodGraphic();
    paintFixture();
  }
  function updateResult() {
    if (runningView === activeView) {
      report = null; $("researchEmpty").hidden = true; $("researchOutput").hidden = true; $("researchChartWrap").hidden = true;
      $("researchDetails").hidden = true; $("researchComparison").hidden = true; $("researchLoading").hidden = false; $("downloadResearch").disabled = true;
      setStatus("Running research…", "running"); return;
    }
    const item = activeView === "reportsPanel" ? history[0] : latest.get(activeView);
    if (item) {
      show(item);
      setStatus(item.review_origin==="imported-unverified"?"Imported · unverified":"Complete", "complete");
    }
    else { showEmpty(); setStatus("Ready to run"); }
    if (errors.has(activeView)) {
      setStatus(errors.get(activeView),"error");
      if (item) {
        const notice = $("previousRunNotice");
        notice.textContent = "The latest request failed. The report and export still show the last completed run.";
        notice.hidden = false;
      }
    }
  }
  function show(item) {
    report = item; selectedPoint = null;
    const result = item.result, output = $("researchOutput"), comparison = $("researchComparison");
    comparison.replaceChildren(); comparison.hidden = false;
    document.querySelectorAll(".research-history-row").forEach((row, index) => {
      const selected = history[index] === item; row.classList.toggle("selected", selected);
      row.querySelector("button")?.setAttribute("aria-pressed", String(selected));
    });
    $("researchEmpty").hidden = true; $("researchLoading").hidden = true; output.hidden = false;
    $("researchDetails").hidden = false;
    const parameters=item.experiment.parameters||{};
    const runSettings=["benchmark","blind"].includes(item.tool)?`${parameters.n_paths} paths per seed · ${parameters.horizon} bars`:
      ["scenario","reverse"].includes(item.tool)?`${parameters.n_paths} paths · ${parameters.horizon} bars`:"Run settings recorded in experiment manifest";
    output.replaceChildren(el("p", `${item.source} · ${item.dataset.rows} observations · seed ${item.experiment.seed}`, "result-source"),
      el("p",runSettings+" · dataset "+item.dataset.version,"result-provenance"));
    if(item.review_origin==="imported-unverified")output.append(el("p","Imported report · source and results have not been independently verified.","field-note"));
    const notice=el("p","Inputs changed. These results and the export still represent the previous completed run.","previous-run-notice");
    notice.id="previousRunNotice";notice.hidden=true;output.append(notice);refreshReportContext();
    if(item.tool==="blind"){
      output.append(summary([["Validation candidates",String(result.ranking?.length||0),"Selection before final test"],["Selected model",modelNames[result.selected]||result.selected||"Unavailable","Validation only"],["Forecast horizon",String(result.horizon||parameters.horizon),"Bars"]]));
      comparison.append(el("h3","Rolling validation ranking"),comparisonTable(["Model","Score","Seed / fold spread","Completed","Status"],(result.ranking||[]).map(r=>[modelNames[r.model]||r.model,numeric(r.validation_score,5),numeric(r.validation_score_std,5),r.successful_runs,r.status])));
      comparison.append(el("h3","Final holdout · selected model only"));if(result.final?.status==="not_run")comparison.append(el("p","Selection complete. Use Evaluate selected model to reveal final results; keep the selected configuration fixed.","field-note"));else comparison.append(render(result.final));
    }else if(item.tool==="quality"){
      output.append(summary([["Status",result.status||"Unknown","Raw input inspection"],["Rows",String(result.rows??"—"),"Observed records"],["Columns",String(result.columns?.length??"—"),"Original schema"]]));
      for(const key of ["errors","warnings"]){
        comparison.append(el("h3",key==="errors"?"Blocking issues":"Warnings and caveats"));
        const messages=result[key]||[];if(!messages.length)comparison.append(el("p","None reported.","field-note"));
        else{const list=el("ul",undefined,"quality-list");messages.forEach(m=>list.append(el("li",typeof m==="string"?m:JSON.stringify(m))));comparison.append(list);}
      }
      comparison.append(el("h3","Availability and coverage"),render({coverage:result.coverage,point_in_time:result.point_in_time,provenance:result.provenance}));
    }else if(item.tool==="portfolio"){
      const risk=result.portfolio||{};
      output.append(summary([["Expected shortfall",percent(risk.expected_shortfall),"Empirical scenario tail"],["Median return",percent(risk.terminal_return?.p50),"Net of modeled rebalancing costs"],["Effective assets",numeric(result.concentration?.effective_asset_count,2),"Weight concentration"]]));
      comparison.append(el("h3","Tail loss attribution"),comparisonTable(["Asset","Weight","Component ES"],Object.entries(risk.es_components?.assets||{}).map(([asset,loss])=>[asset,percent(result.weights?.[asset]),percent(loss)]).concat([["Transaction costs","—",percent(risk.es_components?.transaction_cost)],["Reconciled ES","—",percent(risk.es_components?.total)]])));
      const assetNames=result.assets||[];
      if(result.correlation)comparison.append(el("h3","Historical correlation"),comparisonTable(["Asset",...assetNames],result.correlation.map((row,i)=>[assetNames[i],...row.map(v=>numeric(v,3))])));
      comparison.append(el("h3","Rebalance versus buy-and-hold"),render(result.comparison));
    }else if(item.tool==="dynamic"){
      output.append(summary([["DCC status",result.model?.dcc?.status||"Unavailable","Fit diagnostic"],["DCC mean NLL",numeric(result.comparison?.dcc?.mean_gaussian_nll,4),"Holdout, lower is better"],["Constant mean NLL",numeric(result.comparison?.constant?.mean_gaussian_nll,4),"Same holdout"]]));
      comparison.append(el("h3","Empirical calibration"),comparisonTable(["Target","Held-out coverage","Calibration windows","Test windows"],(result.calibration?.levels||[]).map(r=>[percent(r.confidence),percent(r.holdout_coverage),r.calibration_windows,r.holdout_windows])));
      const assets=result.assets||[];if(result.dependence?.latest_correlation)comparison.append(el("h3","Latest conditional correlation"),comparisonTable(["Asset",...assets],result.dependence.latest_correlation.map((row,i)=>[assets[i],...row.map(v=>numeric(v,3))])));
    }else if(item.tool==="factors"){
      output.append(summary([["Candidates",String(result.candidates?.length||0),"Predeclared causal signals"],["Selected",display(result.selected_candidate),"Validation only"],["Final net return",percent(result.final_test?.metrics?.net_total_return),"Selected candidate · simulated execution"]]));
      comparison.append(el("h3","Cost-aware validation"),comparisonTable(["Factor","Return","Turnover","Rank IC","Corrected q"],(result.candidates||[]).map(r=>[r.label||r.id,percent(r.validation?.net_total_return),percent(r.validation?.mean_turnover),numeric(r.validation?.information_coefficient,3),numeric(r.validation_q_value,4)])));
      comparison.append(el("h3","Overfitting and augmentation evidence"),render({pbo:result.pbo,augmentation_utility:result.augmentation_utility}));
    }else if(item.tool==="replay"){
      output.append(summary([["Ledger status",result.matches?"Reconciled":display(result.status),"Independent reference comparator"],["Events",display(result.compared_events),"Compared event records"],["Simulated fills",display(result.fill_count),"No broker connection"]]));
      comparison.append(el("h3","First divergence"),render(result.first_divergence||"None reported"),
        el("h3","Accounting reconciliation"),comparisonTable(["Ledger","Final equity"],[["Internal",numeric(result.final_equity,2)],["Reference",numeric(result.reference_final_equity,2)]]),
        el("h3","Engine verification"),comparisonTable(["Engine","Status","Scope"],(result.engine_checks||[]).map(r=>[r.engine,r.status,r.scope])));
    }else if(item.tool==="foundation"){
      output.append(summary([["Evaluated models",String(result.models?.length||0),"Actual statistical forecasts"],["Horizon",display(result.horizon),"Bars per origin"],["External models","Local only","Weights are not downloaded"]]));
      comparison.append(el("h3","Forecast scoring"),comparisonTable(["Model","CRPS","Pinball","90% coverage","Energy"],(result.models||[]).map(m=>[modelNames[m.model]||m.model,numeric(m.metrics?.crps,5),numeric(m.metrics?.pinball_loss,5),percent(m.metrics?.interval_90_coverage),numeric(m.metrics?.energy_score,5)])));
      comparison.append(el("h3","External weight eligibility"),comparisonTable(["Provider","Status","Reason"],(result.external||[]).map(m=>[m.model,m.status,m.reason])));
    }else if (item.tool === "benchmark" && Array.isArray(result.summary)) {
      const metrics = ["test_ks_statistic","test_var99_abs_error","test_es99_abs_error","test_squared_return_acf_mae","test_cross_asset_correlation_mae","test_regime_frequency_mae"];
      const ranked = result.summary.filter(row => Number.isFinite(row.metrics[metrics[0]]?.mean)).slice().sort((a,b)=>a.metrics[metrics[0]].mean-b.metrics[metrics[0]].mean);
      const best = ranked[0];
      output.append(summary([["Models compared",String(result.summary.length),"Identical held-out split"],
        ["Lowest KS statistic",numeric(best?.metrics[metrics[0]]?.mean),best ? modelNames[best.model] || best.model : "Unavailable"],
        ["Test methodology","70 / 15 / 15","Chronological split"]]));
      comparison.append(el("h3","Held-out fidelity · seed mean"),el("p","Lower error is better. The lowest KS statistic is not an overall model recommendation.","field-note"));
      comparison.append(comparisonTable(["Model","KS","VaR error","ES error","Vol. ACF error","Correlation error","Regime error"],
        result.summary.map(row => [modelNames[row.model]||row.model,...metrics.map(key=>numeric(row.metrics[key]?.mean,5))])));
    } else if (item.tool === "reverse" && Array.isArray(result.evaluated)) {
      const minimum = result.minimum_crash_fraction;
      output.append(summary([["Smallest tested crash",minimum === null ? "Not reached" : percent(minimum),"Finite grid, not prediction"],
        ["Shocks evaluated",String(result.evaluated.length),"Tested shock grid points"]]));
      comparison.append(el("h3","Reverse stress grid"),comparisonTable(["Crash fraction","Breach fraction","Median max drawdown"],
        result.evaluated.map(row=>[percent(row.crash_fraction),percent(row.breach_fraction),percent(row.median_maximum_drawdown)])));
    } else if (item.tool === "scenario") {
      output.append(summary([["Loss frequency",percent(result.loss_fraction),"Of simulated paths"],
        ["Median terminal return",percent(result.terminal_return?.p50),"Across paths"],
        ["Median max drawdown",percent(result.maximum_drawdown?.p50),"Positive loss magnitude"]]));
      output.append(el("p","Scenario frequencies are empirical results from the chosen simulation, not forecast probabilities.","field-note"));
    } else if (item.tool === "execution") {
      const models = result.synthetic_execution_robustness || {};
      const entries = Object.entries(models);
      output.append(summary([["Stress models",String(entries.length),"Training-only bootstrap"],
        ["Synthetic paths",String(entries.reduce((sum,[,v])=>sum+(v.path_count||0),0)),"Independent simulations"],
        ["Held-out strategy","SMA crossover","Next-bar execution"]]));
      comparison.append(el("h3","Synthetic strategy robustness"),el("p","Hypothetical OHLCV paths and fills; not a prediction of real liquidity.","field-note"));
      comparison.append(comparisonTable(["Model","Paths","Median return","Return p05","Worst drawdown","Profitable fraction"],
        entries.map(([name,v])=>[modelNames[name]||name,v.path_count,percent(v.median_return),percent(v.return_p05),percent(v.worst_drawdown),percent(v.profitable_fraction)])));
    }
    const detail = $("researchDetails"); detail.replaceChildren();
    const all = el("details"); all.append(el("summary","Full result, dataset provenance and experiment parameters"));
    all.append(render({result, dataset:item.dataset, experiment:item.experiment}));detail.append(all);
    comparison.hidden = !comparison.childElementCount;
    $("downloadResearch").disabled = false; $("saveLocalReport").disabled=false;
    drawChart();
  }
  function chartLegend(items) {
    const legend = $("chartLegend"); legend.replaceChildren();
    items.forEach(([label,cls])=>{const span = el("span");span.append(el("i",undefined,`legend-swatch ${cls||""}`),el("span",label));legend.append(span);});
  }
  let chartPoints = [], chartGeometry = null;
  function drawChart() {
    const wrap = $("researchChartWrap"); chartPoints = []; chartGeometry = null;
    if (!report || $("researchOutput").hidden) { wrap.hidden = true; return; }
    const result = report.result; let kind, points = [], series, chartTitle, description, labelY, legends = [];
    const fan=report.tool==="scenario"?result.equity_fan:report.tool==="portfolio"?result.portfolio?.equity_fan:report.tool==="dynamic"?result.scenario?.equity_fan:null;
    if (Array.isArray(fan?.p50)) {
      kind = "fan"; series = ["p05","p25","p50","p75","p95"].map(key=>fan[key]);
      if (series.some(v=>!Array.isArray(v)||v.length<2||v.some(x=>!Number.isFinite(x)))) {wrap.hidden=true;return;}
      points = series[2].map((value,i)=>({label:`Bar ${i}`,value,x:i,read:`Median ${value.toFixed(3)}× · p05 ${series[0][i].toFixed(3)}× · p95 ${series[4][i].toFixed(3)}×`}));
      chartTitle="Portfolio equity fan";description="Rebased wealth · 5–95% and 25–75% empirical quantile bands";labelY=v=>v.toFixed(2)+"×";legends=[["5–95% band","band-wide"],["25–75% band","band-inner"],["Median",""]];
    } else if(report.tool==="reverse" && Array.isArray(result.evaluated)) {
      kind="line"; points=result.evaluated.filter(row=>Number.isFinite(row.crash_fraction)&&Number.isFinite(row.breach_fraction)).map(row=>({label:percent(row.crash_fraction),x:row.crash_fraction,value:row.breach_fraction,read:`Breach ${percent(row.breach_fraction)} · median drawdown ${percent(row.median_maximum_drawdown)}`}));
      chartTitle="Breach frequency by crash fraction";description="Finite shock grid · empirical breach frequency";labelY=v=>percent(v);legends=[["Breach frequency",""],["Required breach fraction","threshold"]];
    } else if(report.tool==="blind" && Array.isArray(result.ranking)){
      kind="bars";points=result.ranking.filter(r=>Number.isFinite(r.validation_score)).map(r=>({label:modelNames[r.model]||r.model,value:r.validation_score,read:numeric(r.validation_score,5)}));
      chartTitle="Validation-only model scores";description="Predeclared score across validation folds; lower is better.";labelY=v=>v.toFixed(3);legends=[["Validation score",""]];
    } else if(report.tool==="factors"){
      kind="bars";points=(result.candidates||[]).filter(r=>Number.isFinite(r.validation?.net_total_return)).map(r=>({label:r.label||r.id,value:r.validation.net_total_return,read:percent(r.validation.net_total_return)}));chartTitle="Validation net return";description="Predeclared factor strategies · modeled transaction costs";labelY=v=>percent(v);legends=[["Validation return",""]];
    } else if(report.tool==="foundation"){
      kind="bars";points=(result.models||[]).filter(r=>Number.isFinite(r.metrics?.crps)).map(r=>({label:modelNames[r.model]||r.model,value:r.metrics.crps,read:numeric(r.metrics.crps,5)}));chartTitle="Forecast distribution error";description="Empirical CRPS on matched forecast origins · lower is better";labelY=v=>v.toFixed(4);legends=[["CRPS",""]];
    } else if(report.tool==="benchmark" && Array.isArray(result.summary)) {
      kind="bars";points=result.summary.filter(row=>Number.isFinite(row.metrics?.test_ks_statistic?.mean)).map(row=>({label:modelNames[row.model]||row.model,value:row.metrics.test_ks_statistic.mean})).sort((a,b)=>a.value-b.value);points.forEach(p=>p.read=numeric(p.value,5));
      chartTitle="Distribution fidelity by model";description="Mean held-out KS statistic · lower is better";labelY=v=>v.toFixed(3);legends=[["KS statistic",""]];
    } else if(report.tool==="execution") {
      kind="bars";points=Object.entries(result.synthetic_execution_robustness||{}).filter(([,v])=>Number.isFinite(v.median_return)).map(([name,v])=>({label:modelNames[name]||name,value:v.median_return,read:percent(v.median_return)}));
      chartTitle="Median return across synthetic paths";description="Net strategy return under the selected execution assumptions";labelY=v=>percent(v);legends=[["Median return",""]];
    }
    if(!points.length){wrap.hidden=true;return;}
    wrap.hidden=false; $("researchChartTitle").textContent=chartTitle; $("researchChartDescription").textContent=description;
    canvas.setAttribute("aria-label",chartTitle+". Use left and right arrow keys to inspect values; full data available in the result table or report.");
    chartLegend(legends);
    canvas.style.height=kind==="bars"?`${Math.max(150,points.length*52+32)}px`:"";
    const width=Math.max(180,canvas.clientWidth||600),height=canvas.clientHeight||272,dpr=Math.min(window.devicePixelRatio||1,2);
    canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
    const ctx=canvas.getContext("2d");if(!ctx)return;ctx.scale(dpr,dpr);ctx.clearRect(0,0,width,height);
    const vars=getComputedStyle(document.documentElement),color=k=>vars.getPropertyValue(k).trim();
    const accent=color("--chart-accent"), muted=color("--chart-muted"), grid=color("--chart-grid"), ink=color("--chart-text"), danger=color("--chart-danger");
    ctx.font="12px IBM Plex Sans, sans-serif";ctx.lineWidth=1;ctx.fillStyle=muted;ctx.strokeStyle=grid;
    if(kind==="bars"){
      const left=Math.max(85,Math.min(155,width*.38)),right=52,top=10,usable=width-left-right;
      const min=Math.min(0,...points.map(p=>p.value)),max=Math.max(0,...points.map(p=>p.value)),range=(max-min)||1;
      const zero=left+(0-min)/range*usable, step=Math.min(62,(height-25)/points.length);
      points.forEach((p,i)=>{
        const y=top+step*i+step/2;const x=left+(p.value-min)/range*usable;
        ctx.fillStyle=ink;ctx.textAlign="right";ctx.textBaseline="middle";let label=p.label;while(ctx.measureText(label).width>left-9&&label.length>2)label=label.slice(0,-2)+"…";ctx.fillText(label,left-8,y);
        ctx.fillStyle=p.value<0?danger:accent;ctx.globalAlpha=selectedPoint===i?1:.84;ctx.fillRect(Math.min(zero,x),y-10,Math.max(1,Math.abs(x-zero)),20);ctx.globalAlpha=1;
        ctx.fillStyle=muted;ctx.textAlign="left";ctx.fillText(labelY(p.value),Math.min(width-48,Math.max(zero,x)+7),y);
        chartPoints.push({...p,px:x,py:y});
      });
      ctx.strokeStyle=grid;ctx.beginPath();ctx.moveTo(zero,top);ctx.lineTo(zero,top+step*points.length);ctx.stroke();
      chartGeometry={kind,top,left,step};
    } else {
      const left=57,right=17,top=18,bottom=30,plotWidth=width-left-right,plotHeight=height-top-bottom;
      const values=kind==="fan"?series.flat():[0,1,...points.map(p=>p.value)];
      let min=Math.min(...values),max=Math.max(...values);if(max===min){min-=.01;max+=.01}
      const minX=points[0].x,maxX=points.at(-1).x;
      const px=x=>left+(x-minX)/(maxX-minX||1)*plotWidth,py=y=>top+(max-y)/(max-min)*plotHeight;
      ctx.textAlign="right";ctx.textBaseline="middle";
      for(let i=0;i<=4;i++){const v=min+(max-min)*i/4,y=py(v);ctx.strokeStyle=grid;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(width-right,y);ctx.stroke();ctx.fillStyle=muted;ctx.fillText(labelY(v),left-8,y);}
      ctx.textAlign="center";ctx.textBaseline="top";const tickCount=width<360?3:5;
      for(let i=0;i<=tickCount;i++){const idx=Math.round((points.length-1)*i/tickCount);const p=points[idx];ctx.fillText(kind==="fan"?String(p.x):p.label,px(p.x),height-bottom+8);}
      function line(values){ctx.beginPath();values.forEach((v,i)=>i?ctx.lineTo(px(points[i].x),py(v)):ctx.moveTo(px(points[i].x),py(v)));ctx.stroke();}
      if(kind==="fan"){
        function band(low,high,alpha){ctx.fillStyle=accent;ctx.globalAlpha=alpha;ctx.beginPath();low.forEach((v,i)=>i?ctx.lineTo(px(points[i].x),py(v)):ctx.moveTo(px(points[i].x),py(v)));high.slice().reverse().forEach((v,i)=>ctx.lineTo(px(points[high.length-1-i].x),py(v)));ctx.closePath();ctx.fill();ctx.globalAlpha=1;}
        band(series[0],series[4],.14);band(series[1],series[3],.28);
      } else {
        const threshold=report.experiment.parameters?.breach_probability;
        if(Number.isFinite(threshold)){ctx.strokeStyle=danger;ctx.setLineDash([5,4]);ctx.beginPath();ctx.moveTo(left,py(threshold));ctx.lineTo(width-right,py(threshold));ctx.stroke();ctx.setLineDash([]);}
      }
      ctx.strokeStyle=accent;ctx.lineWidth=2;line(points.map(p=>p.value));
      chartPoints=points.map(p=>({...p,px:px(p.x),py:py(p.value)}));
      if(selectedPoint!==null&&chartPoints[selectedPoint]){
        const p=chartPoints[selectedPoint];ctx.strokeStyle=muted;ctx.setLineDash([4,4]);ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(p.px,top);ctx.lineTo(p.px,height-bottom);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle=accent;ctx.beginPath();ctx.arc(p.px,p.py,4,0,Math.PI*2);ctx.fill();
      }
      chartGeometry={kind};
    }
    $("chartReadout").textContent=selectedPoint!==null&&chartPoints[selectedPoint]?`${chartPoints[selectedPoint].label}: ${chartPoints[selectedPoint].read}`:"Tap or use ← → to inspect";
  }
  function inspectResult(e) {
    if(!chartPoints.length||!chartGeometry)return;const rect=canvas.getBoundingClientRect();
    const position=chartGeometry.kind==="bars"?e.clientY-rect.top:e.clientX-rect.left;
    const key=chartGeometry.kind==="bars"?"py":"px";
    let closest=0;chartPoints.forEach((p,i)=>{if(Math.abs(p[key]-position)<Math.abs(chartPoints[closest][key]-position))closest=i;});
    if(selectedPoint!==closest){selectedPoint=closest;drawChart();}
  }
  canvas.addEventListener("pointermove", inspectResult);
  canvas.addEventListener("pointerdown", inspectResult);
  canvas.addEventListener("pointerleave", event => {
    if (event.pointerType !== "touch") { selectedPoint = null; drawChart(); }
  });
  canvas.addEventListener("keydown", event => {
    if (!chartPoints.length) return;
    const last = chartPoints.length - 1;
    const previous = selectedPoint === null ? last : Math.max(0, selectedPoint - 1);
    const next = selectedPoint === null ? 0 : Math.min(last, selectedPoint + 1);
    const positions = {
      ArrowLeft: previous, ArrowUp: previous, ArrowRight: next, ArrowDown: next,
      Home: 0, End: last, Escape: null,
    };
    if (!Object.hasOwn(positions, event.key)) return;
    event.preventDefault();
    selectedPoint = positions[event.key];
    drawChart();
  });
  async function run(tool,form) {
    const finalRequest=tool==="blind-final"; if(finalRequest)tool="blind";
    if(runningView || readingFile)return;
    if(!$("researchSeed").reportValidity())return;
    const submitted=inputSnapshot(form), values=new FormData(form),payload={csv,demo,seed:Number($("researchSeed").value)};
    for(const [key,value] of values){if(key==="models")continue;payload[key]=form.elements[key].type==="number"?Number(value):value;}
    const view=toolView(tool);
    if(tool==="benchmark"||tool==="blind"){
      payload.models=values.getAll("models");
      if(!payload.models.length||payload.models.length>4){errors.set(view,"Choose one to four models");setStatus(errors.get(view),"error");
        form.querySelector("[name=models]").focus();
        return;}
    }
    if(tool==="blind"){
      payload.evaluate_final=finalRequest;
      if(finalRequest){
        const prior=latest.get("arenaPanel"), used=prior&&reportInputs.get(prior);
        if(prior?.tool!=="blind"||!used||used.csv!==submitted.csv||used.demo!==submitted.demo||
           used.seed!==submitted.seed||used.values!==submitted.values||!prior.result.selected){
          errors.set(view,"Select on validation with the current settings first.");updateResult();return;
        }
        payload.expected_selection_manifest_sha256=prior.result.protocol.selection_manifest_sha256;
        payload.expected_selected=prior.result.selected;
      }
    }
    runningView=view;errors.delete(view);
    syncRunButtons(); updateResult();
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 65000);
    try {
      const response = await fetch(`/api/research/${tool}`, {
        method: "POST", headers: {"Content-Type":"application/json"},
        body: JSON.stringify(payload), signal: controller.signal,
      });
      const result = await response.json().catch(() => null);
      if (!response.ok) {
        const message = typeof result?.detail === "string" ? result.detail : result?.error;
        throw new Error(message || `Server returned ${response.status}. Check inputs and retry.`);
      }
      if (result?.tool !== tool || !result.dataset || !result.result || !result.experiment) {
        throw new Error("Incomplete research response. Retry the experiment.");
      }
      reportInputs.set(result,submitted);
      latest.set(view,result);
      history.unshift(result);
      if (history.length > 12) history.pop();
      refreshHistory();
    } catch (error) {
      const reason = controller.signal.aborted ? "Request timed out. Try fewer paths." : error.message;
      errors.set(view, `Research failed: ${reason}`);
    }
    finally{
      clearTimeout(timer);
      runningView=null; syncRunButtons(); updateResult();
      if(activeView===view && matchMedia("(max-width: 850px)").matches) {
        $("resultsPanel").scrollIntoView({block:"start",behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"instant":"smooth"});
      }
    }
  }
  [["arenaForm","blind"],["scenarioForm","scenario"],["executionForm","execution"],...["quality","portfolio","dynamic","factors","replay","foundation"].map(tool=>[tool+"Form",tool])].forEach(([id,tool])=>{
    $(id).addEventListener("submit",event=>{event.preventDefault();run(event.submitter?.value||tool,event.currentTarget);});
  });
  $("downloadResearch").addEventListener("click",()=>{if(report)download(report);});
  window.addEventListener("resize",drawChart);
  setupFixture();
  restoreReports();modelCount();refreshHistory();theme(initial);activate(tabs[0]);syncRunButtons();
}
if (document.getElementById("researchWorkspace")) {
  setupResearchWorkspace();
} else {
const form = document.querySelector("#runForm");
const runButton = document.querySelector("#runButton");
const healthDot = document.querySelector("#healthDot");
const statusBadge = document.querySelector("#statusBadge");
const runMessage = document.querySelector("#runMessage");
const stageText = document.querySelector("#stageText");
const elapsedText = document.querySelector("#elapsedText");
const progressBar = document.querySelector("#progressBar");
const metricStatus = document.querySelector("#metricStatus");
const metricKs = document.querySelector("#metricKs");
const metricVol = document.querySelector("#metricVol");
const metricMemo = document.querySelector("#metricMemo");
const downloadActions = document.querySelector("#downloadActions");
const warningList = document.querySelector("#warningList");
const outputHint = document.querySelector("#outputHint");
const plotGrid = document.querySelector("#plotGrid");
const pathChart = document.querySelector("#pathChart");
const returnChart = document.querySelector("#returnChart");
const equityChart = document.querySelector("#equityChart");
const strategyReturnChart = document.querySelector("#strategyReturnChart");
const drawdownChart = document.querySelector("#drawdownChart");
const pathHint = document.querySelector("#pathHint");
const btRobustness = document.querySelector("#btRobustness");
const btMedian = document.querySelector("#btMedian");
const btProfitable = document.querySelector("#btProfitable");
const btDrawdown = document.querySelector("#btDrawdown");
const worstPathRows = document.querySelector("#worstPathRows");
const strategyTemplate = document.querySelector("#strategyTemplate");
const strategyName = document.querySelector("#strategyName");
const strategyParamGrid = document.querySelector("#strategyParamGrid");
const templatePalette = document.querySelector("#templatePalette");
const builderDropZone = document.querySelector("#builderDropZone");
const builderTemplateName = document.querySelector("#builderTemplateName");
const builderTemplateDescription = document.querySelector("#builderTemplateDescription");
const advancedCode = document.querySelector("#advancedCode");
const saveStrategyButton = document.querySelector("#saveStrategyButton");
const strategySaveStatus = document.querySelector("#strategySaveStatus");
const runRows = document.querySelector("#runRows");
const strategyLibrary = document.querySelector("#strategyLibrary");
const strategyLibraryCount = document.querySelector("#strategyLibraryCount");
const compareSelector = document.querySelector("#compareSelector");
const compareButton = document.querySelector("#compareButton");
const compareStatus = document.querySelector("#compareStatus");
const compareRows = document.querySelector("#compareRows");
const themeToggle = document.querySelector("#themeToggle");
const themeIcon = document.querySelector("#themeIcon");
const activeStrategyLabel = document.querySelector("#activeStrategyLabel");
const savedBacktestBar = document.querySelector("#savedBacktestBar");
const savedBacktestLabel = document.querySelector("#savedBacktestLabel");
const savedBackButton = document.querySelector("#savedBackButton");
const savedPrevRunButton = document.querySelector("#savedPrevRunButton");
const savedNextRunButton = document.querySelector("#savedNextRunButton");

let activeJobId = null;
let pollTimer = null;
let lastJob = null;
let strategyTemplates = [];
let savedRuns = [];
let selectedSavedRunId = null;
let savedBacktestReturnTab = "projectsTab";

let storedTheme = null;
try { storedTheme = localStorage.getItem("synthmarket-theme"); } catch (_) { /* storage unavailable */ }
const preferredDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
applyTheme(storedTheme || (preferredDark ? "dark" : "light"));

const presets = {
  fast: {
    ticker: "SPY,QQQ",
    generation_mode: "correlated_multi_asset",
    period: "1y",
    epochs: 1,
    window_size: 10,
    n_paths: 2,
    length: 30,
    hidden_dim: 8,
    batch_size: 4,
    n_critic: 1,
    noise_dim: 4,
    num_layers: 1,
    sma_short: 3,
    sma_long: 8,
  },
  balanced: {
    ticker: "SPY,QQQ",
    generation_mode: "correlated_multi_asset",
    period: "5y",
    epochs: 10,
    window_size: 60,
    n_paths: 100,
    length: 126,
    hidden_dim: 64,
    batch_size: 32,
    n_critic: 3,
    noise_dim: 16,
    num_layers: 1,
    sma_short: 20,
    sma_long: 50,
  },
  quality: {
    ticker: "SPY,QQQ",
    generation_mode: "correlated_multi_asset",
    period: "10y",
    epochs: 100,
    window_size: 252,
    n_paths: 1000,
    length: 252,
    hidden_dim: 128,
    batch_size: 64,
    n_critic: 5,
    noise_dim: 16,
    num_layers: 2,
    sma_short: 20,
    sma_long: 50,
  },
};

const plotLabels = {
  return_distribution: "Return Distribution",
  qq: "QQ Plot",
  return_acf: "Return ACF",
  squared_return_acf: "Squared Return ACF",
  rolling_volatility: "Rolling Volatility",
  path_preview: "Path Preview",
};

const tabButtons = [...document.querySelectorAll(".tab-button")];

tabButtons.forEach((button, index) => {
  button.addEventListener("click", () => setActiveTab(button.dataset.tabTarget));
  button.addEventListener("keydown", (event) => {
    const keyOffsets = { ArrowRight: 1, ArrowLeft: -1 };
    let nextIndex = index;
    if (event.key in keyOffsets) {
      nextIndex = (index + keyOffsets[event.key] + tabButtons.length) % tabButtons.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = tabButtons.length - 1;
    } else {
      return;
    }
    event.preventDefault();
    const nextButton = tabButtons[nextIndex];
    setActiveTab(nextButton.dataset.tabTarget);
    nextButton.focus({ preventScroll: true });
    nextButton.scrollIntoView({block:"nearest", inline:"nearest"});
  });
});

document.querySelectorAll(".preset-button[data-preset]").forEach((button) => {
  button.addEventListener("click", () => applyPreset(button.dataset.preset));
});

strategyTemplate.addEventListener("change", () => renderStrategyTemplate(strategyTemplate.value));
saveStrategyButton.addEventListener("click", saveCurrentStrategy);
compareButton.addEventListener("click", compareSelectedRuns);
savedBackButton.addEventListener("click", backToSavedRuns);
savedPrevRunButton.addEventListener("click", () => viewAdjacentSavedRun(-1));
savedNextRunButton.addEventListener("click", () => viewAdjacentSavedRun(1));
themeToggle.addEventListener("click", () => {
  const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(nextTheme);
  redrawCharts();
});

builderDropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  builderDropZone.classList.add("dragging");
});

builderDropZone.addEventListener("dragleave", () => {
  builderDropZone.classList.remove("dragging");
});

builderDropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  builderDropZone.classList.remove("dragging");
  const templateId = event.dataTransfer.getData("text/plain");
  if (templateId) {
    strategyTemplate.value = templateId;
    renderStrategyTemplate(templateId);
  }
});

// Native validation runs before submit, including controls in inactive tabs.
form.addEventListener("invalid", event => {
  const panel = event.target.closest(".tab-panel");
  if (!panel || form.querySelector(":invalid") !== event.target) return;
  setActiveTab(panel.id);
  const label = event.target.labels?.[0]?.querySelector("span")?.textContent || event.target.name;
  setMessage(`${label}: ${event.target.validationMessage}`);
}, true);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const params = Object.fromEntries(new FormData(form).entries());
  params.tickers = params.ticker;
  params.strategy_spec = buildStrategySpec();
  params.portfolio_spec = buildPortfolioSpec(params);
  selectedSavedRunId = null;
  hideSavedBacktestBar();
  setBusy(true);
  setMessage("Starting run…");
  resetOutputs();

  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Unable to start run");
    }
    activeJobId = payload.job.job_id;
    renderJob(payload.job);
    startPolling();
  } catch (error) {
    setBusy(false);
    setStatus("failed");
    setMessage(error.message);
    pathHint.textContent = "Run failed";
    drawAllEmpty("Correct the run settings and retry");
  }
});

async function bootstrap() {
  runButton.disabled = true;
  try {
    await loadStrategyTemplates();
    await loadWorkspace().catch(() => setMessage("Saved runs are unavailable. Reload to retry."));
    const health = await fetch("/api/health");
    healthDot.classList.toggle("online", health.ok);
    const latest = await fetch("/api/latest");
    if (!latest.ok) throw new Error("Could not restore the latest job");
    const payload = await latest.json();
    if (payload.job) {
      activeJobId = payload.job.job_id;
      renderJob(payload.job);
      if (["queued", "running"].includes(payload.job.status)) {
        setBusy(true);
        startPolling();
        return;
      }
    } else {
      drawAllEmpty();
    }
    setBusy(false);
  } catch (error) {
    healthDot.classList.remove("online");
    setMessage(`Local workspace unavailable. Reload to retry. ${error.message}`);
  }
}

function setActiveTab(targetId) {
  tabButtons.forEach((button) => {
    const isActive = button.dataset.tabTarget === targetId;
    button.classList.toggle("active", isActive);
    button.setAttribute("aria-selected", String(isActive));
    button.tabIndex = isActive ? 0 : -1;
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    const isActive = panel.id === targetId;
    panel.classList.toggle("active", isActive);
    panel.hidden = !isActive;
  });
  redrawCharts();
}

function showGenerator(mode) {
  document.getElementById("generatorLabel").textContent =
    mode === "single_asset" ? "Single-asset WGAN" : "Correlated WGAN";
}

function showConfiguredGenerator() {
  const tickers = form.elements.ticker.value.split(/[,;]/).filter(part => part.trim());
  showGenerator(tickers.length < 2 ? "single_asset" : form.elements.generation_mode.value);
}
form.elements.ticker.addEventListener("input", showConfiguredGenerator);
form.elements.generation_mode.addEventListener("change", showConfiguredGenerator);

function applyPreset(name) {
  const preset = presets[name];
  if (!preset) {
    return;
  }
  Object.entries(preset).forEach(([key, value]) => {
    const control = form.elements.namedItem(key);
    if (control) {
      control.value = String(value);
    }
  });
  showConfiguredGenerator();
  if (strategyTemplate.value === "sma_crossover") {
    setStrategyParam("short_window", preset.sma_short);
    setStrategyParam("long_window", preset.sma_long);
  }
}

function startPolling() {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(fetchActiveJob, 1200);
}

async function fetchActiveJob() {
  const jobId = activeJobId;
  if (!jobId) return;
  try {
    const response = await fetch(`/api/jobs/${jobId}`);
    const payload = await response.json();
    if (jobId !== activeJobId) return;
    if (!response.ok) throw new Error(payload.error || "Unable to load job");
    renderJob(payload.job);
    if (["queued", "running"].includes(payload.job.status)) {
      startPolling();
      return;
    }
    setBusy(false);
    activeJobId = null;
    loadWorkspace().catch(() => setMessage("Run finished. Reload to refresh saved runs."));
  } catch (error) {
    if (jobId !== activeJobId) return;
    setBusy(false);
    setMessage(`Lost contact with run ${jobId}. Reload to reconnect. ${error.message}`);
  }
}

function renderJob(job) {
  lastJob = job;
  if (job.params?.generation_mode) showGenerator(job.params.generation_mode);
  setStatus(job.status);
  setMessage(job.message || job.stage);
  stageText.textContent = labelize(job.stage);
  elapsedText.textContent = `${Number(job.elapsed_seconds || 0).toFixed(2)}s`;
  const progress = Math.round((job.progress || 0) * 100);
  progressBar.style.transform = `scaleX(${progress / 100})`;
  progressBar.setAttribute("aria-valuenow", String(progress));

  if (job.metrics && Object.keys(job.metrics).length) {
    renderMetrics(job.metrics);
  }
  if (job.preview && Object.keys(job.preview).length) {
    pathHint.textContent = `${job.params?.n_paths || "-"} path(s), ${job.params?.length || "-"} bars`;
    drawPathChart(job.preview);
    drawReturnChart(job.preview);
  }
  if (job.backtest && Object.keys(job.backtest).length) {
    renderBacktest(job.backtest);
  }
  if (job.files && Object.keys(job.files).length) {
    renderFiles(job);
  }
  if (job.status === "failed") {
    pathHint.textContent = "Run failed";
    redrawCharts();
  } else if (job.stage === "saved_backtest") {
    pathHint.textContent = "Saved run · Download the synthetic CSV for paths";
  }
  renderWarnings(job.warnings || []);
}

function renderMetrics(metrics) {
  metricStatus.textContent = String(metrics.status || "-").toUpperCase();
  metricKs.textContent = fmt(metrics.ks_statistic);
  metricVol.textContent = fmt(metrics.rolling_volatility_ratio);
  metricMemo.textContent = fmt(metrics.memorization?.near_duplicate_rate);
}

function renderBacktest(backtest) {
  const aggregate = backtest.aggregate || {};
  btRobustness.textContent = pct(aggregate.robustness_score);
  btMedian.textContent = pct(aggregate.median_return);
  btProfitable.textContent = pct(aggregate.percent_profitable);
  btDrawdown.textContent = pct(aggregate.worst_drawdown);
  drawEquityChart(backtest);
  drawHistogram(strategyReturnChart, [{ label: "Return", data: backtest.return_histogram, color: alphaColor("accent", 0.58) }]);
  drawHistogram(drawdownChart, [{ label: "Drawdown", data: backtest.drawdown_histogram, color: alphaColor("danger", 0.52) }]);
  renderWorstPaths(backtest.worst_paths || []);
}

function viewSavedRun(runId, targetTab = "backtestTab", returnTab = null) {
  const run = savedRuns.find((item) => String(item.run_id) === String(runId));
  if (!run) {
    return;
  }
  const activeTab = document.querySelector(".tab-button.active")?.dataset.tabTarget || "projectsTab";
  savedBacktestReturnTab = returnTab || (activeTab === "backtestTab" ? savedBacktestReturnTab : activeTab);
  selectedSavedRunId = run.run_id;
  const job = savedRunToJob(run);
  renderJob(job);
  renderRunRows(savedRuns);
  renderCompareSelector(savedRuns);
  showSavedBacktestBar(run);
  setMessage(`Viewing saved backtest ${run.run_id}`);
  setStatus("succeeded");
  setBusy(false);
  activeJobId = null;
  clearTimeout(pollTimer);
  setActiveTab(targetTab);
}

function showSavedBacktestBar(run) {
  const index = savedRuns.findIndex((item) => String(item.run_id) === String(run.run_id));
  savedBacktestBar.classList.remove("hidden");
  savedBacktestLabel.textContent = `${run.strategy_name || "Strategy"} | ${run.run_id}`;
  savedBackButton.textContent = savedBacktestReturnTab === "compareTab" ? "Back to compare" : "Back to saved runs";
  savedPrevRunButton.disabled = index <= 0;
  savedNextRunButton.disabled = index < 0 || index >= savedRuns.length - 1;
}

function hideSavedBacktestBar() {
  savedBacktestBar.classList.add("hidden");
}

function backToSavedRuns() {
  setActiveTab(savedBacktestReturnTab || "projectsTab");
  renderRunRows(savedRuns);
  renderCompareSelector(savedRuns);
}

function viewAdjacentSavedRun(direction) {
  const index = savedRuns.findIndex((item) => String(item.run_id) === String(selectedSavedRunId));
  const next = savedRuns[index + direction];
  if (next) {
    viewSavedRun(next.run_id, "backtestTab", savedBacktestReturnTab);
  }
}

function savedRunToJob(run) {
  return {
    job_id: run.run_id,
    status: "succeeded",
    stage: "saved_backtest",
    message: `Viewing saved backtest ${run.run_id}`,
    elapsed_seconds: 0,
    progress: 1,
    params: run.params_json || {},
    metrics: run.metrics_json || {},
    backtest: run.backtest_json || {},
    files: run.files_json || {},
    warnings: [],
  };
}

function renderWorstPaths(rows) {
  if (!rows.length) {
    worstPathRows.innerHTML = '<tr><td colspan="6">-</td></tr>';
    return;
  }
  worstPathRows.innerHTML = rows
    .map(
      (row) => `
        <tr>
          <td>${escapeHtml(row.path_id)}</td>
          <td>${pct(row.total_return)}</td>
          <td>${fmt(row.sharpe)}</td>
          <td>${pct(row.max_drawdown)}</td>
          <td>${fmt(row.trade_count)}</td>
          <td>${money(row.final_equity)}</td>
        </tr>
      `,
    )
    .join("");
}

function renderFiles(job) {
  outputHint.textContent = `artifacts/web/${job.job_id}`;
  downloadActions.innerHTML = "";

  if (job.files.synthetic_csv) {
    downloadActions.appendChild(fileLink(job.job_id, "synthetic_csv", "Synthetic CSV"));
  }
  if (job.files.backtest_csv) {
    downloadActions.appendChild(fileLink(job.job_id, "backtest_csv", "Backtest CSV"));
  }
  for (const [key, label] of [
    ["execution_csv", "Execution paths CSV"],
    ["execution_fills", "Execution fills CSV"],
    ["experiment_manifest", "Experiment JSON"],
  ]) {
    if (job.files[key]) downloadActions.appendChild(fileLink(job.job_id, key, label));
  }
  if (job.files.strategy_json) {
    downloadActions.appendChild(fileLink(job.job_id, "strategy_json", "Strategy JSON"));
  }
  if (job.files.vectorbt_csv) {
    downloadActions.appendChild(exportLink(job.job_id, "vectorbt", "VectorBT CSV"));
  }
  if (job.files.backtrader_zip) {
    downloadActions.appendChild(exportLink(job.job_id, "backtrader", "Backtrader ZIP"));
  }
  if (job.files.checkpoint) {
    downloadActions.appendChild(fileLink(job.job_id, "checkpoint", "Checkpoint"));
  }

  plotGrid.innerHTML = "";
  Object.keys(plotLabels).forEach((key) => {
    if (!job.files[key]) {
      return;
    }
    const link = document.createElement("a");
    link.href = `/api/files/${job.job_id}/${key}`;
    link.target = "_blank";
    const img = document.createElement("img");
    img.src = `/api/files/${job.job_id}/${key}`;
    img.alt = plotLabels[key];
    const span = document.createElement("span");
    span.textContent = plotLabels[key];
    link.append(img, span);
    plotGrid.appendChild(link);
  });
}

function fileLink(jobId, key, label) {
  const link = document.createElement("a");
  link.href = `/api/files/${jobId}/${key}`;
  link.download = "";
  link.textContent = label;
  return link;
}

function exportLink(jobId, key, label) {
  const link = document.createElement("a");
  link.href = `/api/export/${jobId}/${key}`;
  link.textContent = label;
  return link;
}

function renderWarnings(warnings) {
  warningList.innerHTML = "";
  warnings.forEach((warning) => {
    const node = document.createElement("div");
    node.className = "warning";
    node.textContent = warning;
    warningList.appendChild(node);
  });
}

async function loadStrategyTemplates() {
  const response = await fetch("/api/strategies/templates");
  if (!response.ok) throw new Error("Could not load strategy templates");
  const payload = await response.json();
  strategyTemplates = payload.templates || [];
  strategyTemplate.innerHTML = strategyTemplates
    .map((template) => `<option value="${escapeHtml(template.id)}">${escapeHtml(template.label)}</option>`)
    .join("");
  strategyTemplate.value = "sma_crossover";
  renderTemplatePalette();
  renderStrategyTemplate(strategyTemplate.value || strategyTemplates[0]?.id || "sma_crossover");
}

function renderTemplatePalette() {
  templatePalette.innerHTML = strategyTemplates
    .map(
      (template) => `
        <button class="template-chip" type="button" draggable="true" data-template-id="${escapeHtml(template.id)}">
          ${escapeHtml(template.label)}
        </button>
      `,
    )
    .join("");
  templatePalette.querySelectorAll(".template-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      strategyTemplate.value = chip.dataset.templateId;
      renderStrategyTemplate(chip.dataset.templateId);
    });
    chip.addEventListener("dragstart", (event) => {
      event.dataTransfer.setData("text/plain", chip.dataset.templateId);
    });
  });
}

function renderStrategyTemplate(templateId) {
  const template = strategyTemplates.find((item) => item.id === templateId);
  if (!template) {
    return;
  }
  activeStrategyLabel.textContent = template.label;
  builderTemplateName.textContent = template.label;
  builderTemplateDescription.textContent = template.description;
  strategyParamGrid.innerHTML = "";
  Object.entries(template.parameters || {}).forEach(([name, spec]) => {
    const label = document.createElement("label");
    const span = document.createElement("span");
    span.textContent = spec.label || name;
    const input = document.createElement("input");
    input.name = `strategy_param_${name}`;
    input.dataset.paramName = name;
    input.type = "number";
    input.min = spec.min;
    input.max = spec.max;
    input.step = spec.type === "int" ? "1" : "0.1";
    input.value = spec.default;
    label.append(span, input);
    strategyParamGrid.appendChild(label);
  });
}

function buildStrategySpec() {
  const template = strategyTemplate.value || "sma_crossover";
  const parameters = {};
  strategyParamGrid.querySelectorAll("input[data-param-name]").forEach((input) => {
    parameters[input.dataset.paramName] = Number(input.value);
  });
  return {
    name: strategyName.value || "Strategy",
    template,
    parameters,
    long_only: true,
    description: "",
    advanced_code: advancedCode.value || "",
  };
}

function buildPortfolioSpec(params) {
  return {
    initial_cash: Number(params.initial_cash || 10000),
    fee_bps: Number(params.fee_bps || 1),
    weights: parseWeights(params.portfolio_weights),
    rebalance_frequency: params.rebalance_frequency || "daily",
  };
}

function parseWeights(value) {
  if (!value || !value.trim()) {
    return null;
  }
  const weights = {};
  value.split(",").forEach((part) => {
    const trimmed = part.trim();
    if (!trimmed) {
      return;
    }
    const [ticker, weight] = trimmed.includes(":") ? trimmed.split(":") : [null, null];
    if (ticker && weight) {
      weights[ticker.trim().toUpperCase()] = Number(weight);
    }
  });
  return Object.keys(weights).length ? weights : null;
}

function setStrategyParam(name, value) {
  const input = strategyParamGrid.querySelector(`input[data-param-name="${name}"]`);
  if (input && value !== undefined) {
    input.value = String(value);
  }
}

async function saveCurrentStrategy() {
  strategySaveStatus.textContent = "Saving…";
  try {
    const response = await fetch("/api/strategies", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strategy: buildStrategySpec() }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Unable to save strategy");
    }
    strategySaveStatus.textContent = "Saved";
    await loadWorkspace();
  } catch (error) {
    strategySaveStatus.textContent = error.message;
  }
}

async function loadWorkspace() {
  const [runsResponse, strategiesResponse] = await Promise.all([fetch("/api/runs"), fetch("/api/strategies")]);
  if (!runsResponse.ok || !strategiesResponse.ok) throw new Error("Could not load saved work");
  const runsPayload = await runsResponse.json();
  const strategiesPayload = await strategiesResponse.json();
  savedRuns = runsPayload.runs || [];
  renderRunRows(savedRuns);
  renderStrategyLibrary(strategiesPayload.strategies || []);
  renderCompareSelector(savedRuns);
}

function renderRunRows(runs) {
  if (!runs.length) {
    runRows.innerHTML = '<tr><td colspan="6">No saved runs yet</td></tr>';
    return;
  }
  runRows.innerHTML = runs
    .map((run) => {
      const aggregate = run.backtest_json?.aggregate || {};
      const selected = String(run.run_id) === String(selectedSavedRunId);
      return `
        <tr class="${selected ? "selected-row" : ""}">
          <td>${escapeHtml(run.run_id)}</td>
          <td>${escapeHtml(run.strategy_name || "-")}</td>
          <td>${escapeHtml(labelize(run.strategy_template || "-"))}</td>
          <td>${pct(aggregate.median_return)}</td>
          <td>${pct(aggregate.robustness_score)}</td>
          <td>
            <button class="inline-button" type="button" data-view-run-id="${escapeHtml(run.run_id)}">
              ${selected ? "Viewing" : "View"}
            </button>
          </td>
        </tr>
      `;
    })
    .join("");
  runRows.querySelectorAll("[data-view-run-id]").forEach((button) => {
    button.addEventListener("click", () => viewSavedRun(button.dataset.viewRunId, "backtestTab", "projectsTab"));
  });
}

function renderStrategyLibrary(strategies) {
  strategyLibraryCount.textContent = `${strategies.length} saved`;
  if (!strategies.length) {
    strategyLibrary.innerHTML = '<div class="empty-note">No saved strategies yet</div>';
    return;
  }
  strategyLibrary.innerHTML = strategies
    .map(
      (strategy) => `
        <article class="library-card">
          <strong>${escapeHtml(strategy.name)}</strong>
          <span>${escapeHtml(labelize(strategy.template))}</span>
        </article>
      `,
    )
    .join("");
}

function renderCompareSelector(runs) {
  if (!runs.length) {
    compareSelector.innerHTML = '<div class="empty-note">Run at least two jobs to compare them.</div>';
    return;
  }
  compareSelector.innerHTML = runs
    .slice(0, 12)
    .map(
      (run) => `
        <div class="check-row ${String(run.run_id) === String(selectedSavedRunId) ? "selected-row" : ""}">
          <label>
            <input type="checkbox" value="${escapeHtml(run.run_id)}" />
            <span>${escapeHtml(run.strategy_name || "Strategy")} | ${escapeHtml(run.run_id)}</span>
          </label>
          <button class="inline-button" type="button" data-view-run-id="${escapeHtml(run.run_id)}">View</button>
        </div>
      `,
    )
    .join("");
  compareSelector.querySelectorAll("[data-view-run-id]").forEach((button) => {
    button.addEventListener("click", () => viewSavedRun(button.dataset.viewRunId, "backtestTab", "compareTab"));
  });
}

async function compareSelectedRuns() {
  const runIds = [...compareSelector.querySelectorAll('input[type="checkbox"]:checked')].map((input) => input.value);
  if (runIds.length < 2) {
    compareStatus.textContent = "Select at least two runs";
    return;
  }
  compareStatus.textContent = "Comparing…";
  compareButton.disabled = true;
  renderCompareRows([]);
  try {
    const response = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_ids: runIds }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Unable to compare");
    renderCompareRows(payload.comparison?.runs || []);
    compareStatus.textContent = `${payload.comparison?.count || 0} run(s) compared`;
  } catch (error) {
    compareStatus.textContent = `Comparison failed. Retry when connected. ${error.message}`;
  } finally {
    compareButton.disabled = false;
  }
}

function renderCompareRows(rows) {
  if (!rows.length) {
    compareRows.innerHTML = '<tr><td colspan="6">No comparison yet</td></tr>';
    return;
  }
  compareRows.innerHTML = rows
    .map(
      (row) => `
        <tr>
          <td>${escapeHtml(row.run_id)}</td>
          <td>${escapeHtml(row.strategy)}</td>
          <td>${pct(row.median_return)}</td>
          <td>${pct(row.return_p05)}</td>
          <td>${pct(row.worst_drawdown)}</td>
          <td>${pct(row.robustness_score)}</td>
        </tr>
      `,
    )
    .join("");
}

function drawPathChart(preview) {
  const real = preview.real_close || [];
  const generated = preview.synthetic_paths || [];
  const series = [
    { label: "Real", values: real, color: themeColor("text"), width: 2.5 },
    ...generated.map((path, index) => ({
      label: `Path ${path.path_id}`,
      values: path.close,
      color: palette(index),
      width: 1.4,
    })),
  ];
  drawLineSeries(pathChart, series);
}

function drawReturnChart(preview) {
  drawHistogram(returnChart, [
    { label: "Real", data: preview.real_returns || { x: [], y: [] }, color: alphaColor("text", 0.62) },
    { label: "Synthetic", data: preview.synthetic_returns || { x: [], y: [] }, color: alphaColor("positive", 0.52) },
  ]);
}

function drawEquityChart(backtest) {
  const series = (backtest.equity_preview || []).map((path, index) => ({
    label: `Path ${path.path_id}`,
    values: path.equity,
    color: palette(index),
    width: 1.5,
  }));
  drawLineSeries(equityChart, series);
}

function redrawCharts() {
  if (["running", "queued"].includes(lastJob?.status) || (!lastJob && runButton.disabled)) {
    drawAllEmpty("Training in progress");
    return;
  }
  if (lastJob?.status === "failed") {
    drawAllEmpty("Run failed. Check the status message.");
    return;
  }
  if (!lastJob) {
    drawAllEmpty();
    return;
  }
  if (lastJob.preview && Object.keys(lastJob.preview).length) {
    drawPathChart(lastJob.preview);
    drawReturnChart(lastJob.preview);
  } else {
    drawEmpty(pathChart, "Run a model to inspect generated paths");
    drawEmpty(returnChart, "Run a model to compare return distributions");
  }
  if (lastJob.backtest && Object.keys(lastJob.backtest).length) {
    renderBacktest(lastJob.backtest);
  } else {
    [equityChart,strategyReturnChart,drawdownChart].forEach(canvas=>drawEmpty(canvas,"Run a model to inspect backtest results"));
  }
}

function localLegend(canvas, series) {
  let legend = canvas.nextElementSibling;
  if (!legend?.classList.contains("local-chart-legend")) {
    legend = document.createElement("div"); legend.className = "local-chart-legend"; canvas.after(legend);
  }
  legend.replaceChildren();
  series.forEach(item => {
    const label = document.createElement("span");
    const swatch = document.createElement("i"); swatch.style.backgroundColor = item.color;
    label.append(swatch, document.createTextNode(item.label)); legend.append(label);
  });
}
function drawLineSeries(canvas, series) {
  if (!canvas.clientWidth || !canvas.clientHeight) return;
  const ctx = fitCanvas(canvas), width = canvas.clientWidth, height = canvas.clientHeight;
  ctx.clearRect(0, 0, width, height);
  const values = series.flatMap(item=>item.values||[]).filter(v=>Number.isFinite(v));
  if (!values.length) { drawEmpty(canvas,"Run a model to inspect generated paths"); return; }
  let min=Math.min(...values),max=Math.max(...values);
  if(max===min){min-=Math.max(1,Math.abs(min)*.01);max+=Math.max(1,Math.abs(max)*.01);}
  const bounds=chartAxes(ctx,width,height,min,max,v=>fmt(v), "Preview sample", 0,
    Math.max(...series.map(item=>item.values?.length||0))-1, v=>String(Math.round(v)));
  series.forEach(item=>{
    const data=item.values||[]; if(!data.length)return;
    ctx.beginPath();ctx.strokeStyle=item.color;ctx.lineWidth=item.width;
    let drawing=false;
    data.forEach((value,i)=>{
      if(!Number.isFinite(value)){drawing=false;return;}
      const x=bounds.x(i),y=bounds.y(value);
      if(!drawing){ctx.moveTo(x,y);drawing=true;}else ctx.lineTo(x,y);
    });ctx.stroke();
  });
  localLegend(canvas,series.filter(item=>item.values?.length));
}
function drawHistogram(canvas, series) {
  if (!canvas.clientWidth || !canvas.clientHeight) return;
  const ctx=fitCanvas(canvas),width=canvas.clientWidth,height=canvas.clientHeight;
  ctx.clearRect(0,0,width,height);
  const xx=series.flatMap(item=>item.data?.x||[]).filter(v=>Number.isFinite(v));
  const yy=series.flatMap(item=>item.data?.y||[]).filter(v=>Number.isFinite(v));
  if(!xx.length||!yy.length){drawEmpty(canvas,"Run a model to inspect the distribution");return;}
  let minX=Math.min(...xx),maxX=Math.max(...xx),maxY=Math.max(...yy);
  if(minX===maxX){minX-=.01;maxX+=.01;}if(maxY<=0)maxY=1;
  const bounds=chartAxes(ctx,width,height,0,maxY,v=>fmt(v),"Return / drawdown · density",minX,maxX,v=>pct(v));
  series.forEach(item=>{
    const xs=item.data?.x||[],ys=item.data?.y||[];
    const binWidth=xs.length>1?Math.abs(bounds.x(xs[1])-bounds.x(xs[0])):8;
    ctx.fillStyle=item.color;
    xs.forEach((v,i)=>{
      if(!Number.isFinite(v)||!Number.isFinite(ys[i]))return;
      const x=bounds.x(v),y=bounds.y(ys[i]);
      const x0=Math.max(bounds.left,x-binWidth*.46),x1=Math.min(bounds.right,x+binWidth*.46);
      ctx.fillRect(x0,y,Math.max(1,x1-x0),Math.max(0,bounds.y(0)-y));
    });
  });
  localLegend(canvas,series.filter(item=>item.data?.x?.length));
}
function chartAxes(ctx,width,height,minY,maxY,formatY,xName,minX,maxX,formatX) {
  const left=54,right=width-16,top=16,bottom=height-44;
  const x=v=>left+(v-minX)/(maxX-minX||1)*(right-left),y=v=>bottom-(v-minY)/(maxY-minY||1)*(bottom-top);
  ctx.font="12px IBM Plex Sans, sans-serif";ctx.strokeStyle=themeColor("grid");ctx.fillStyle=themeColor("muted");ctx.lineWidth=1;
  ctx.textBaseline="middle";ctx.textAlign="right";
  for(let i=0;i<=4;i++){const value=minY+(maxY-minY)*i/4,py=y(value);ctx.beginPath();ctx.moveTo(left,py);ctx.lineTo(right,py);ctx.stroke();ctx.fillText(formatY(value),left-6,py);}
  ctx.textAlign="center";ctx.textBaseline="top";
  const ticks=width<370?3:5;
  for(let i=0;i<=ticks;i++){const value=minX+(maxX-minX)*i/ticks;ctx.fillText(formatX(value),x(value),bottom+7);}
  ctx.fillText(xName,(left+right)/2,height-16);
  return {x,y,left,right};
}
function drawEmpty(canvas, text) {
  if(!canvas.clientWidth||!canvas.clientHeight)return;
  const ctx=fitCanvas(canvas),width=canvas.clientWidth,height=canvas.clientHeight;
  ctx.clearRect(0,0,width,height);ctx.strokeStyle=themeColor("grid");ctx.lineWidth=1;
  for(let i=1;i<=4;i++){const y=height*i/5;ctx.beginPath();ctx.moveTo(20,y);ctx.lineTo(width-20,y);ctx.stroke();}
  ctx.fillStyle=themeColor("bg");ctx.fillRect(width*.08,height/2-20,width*.84,40);
  ctx.fillStyle=themeColor("muted");ctx.font="13px IBM Plex Sans, sans-serif";
  ctx.textAlign="center";ctx.textBaseline="middle";ctx.fillText(text,width/2,height/2,width-36);
  localLegend(canvas,[]);
}

function fitCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 1;
  const height = canvas.clientHeight || 1;
  if (canvas.width !== width * ratio || canvas.height !== height * ratio) {
    canvas.width = width * ratio;
    canvas.height = height * ratio;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return ctx;
}

function resetOutputs() {
  lastJob = null;
  metricStatus.textContent = "-";
  metricKs.textContent = "-";
  metricVol.textContent = "-";
  metricMemo.textContent = "-";
  btRobustness.textContent = "-";
  btMedian.textContent = "-";
  btProfitable.textContent = "-";
  btDrawdown.textContent = "-";
  worstPathRows.innerHTML = '<tr><td colspan="6">-</td></tr>';
  outputHint.textContent = "No files yet";
  downloadActions.innerHTML = "";
  warningList.innerHTML = "";
  plotGrid.innerHTML = "";
  pathHint.textContent = "Running";
  drawAllEmpty("Training in progress");
}

function drawAllEmpty(text = "Waiting for data") {
  [pathChart, returnChart, equityChart, strategyReturnChart, drawdownChart].forEach((canvas) => drawEmpty(canvas, text));
}

function setBusy(isBusy) {
  runButton.disabled = isBusy;
  runButton.setAttribute("aria-busy", String(isBusy));
  runButton.textContent = isBusy ? "Running…" : "Run model";
}

function setStatus(status) {
  statusBadge.className = `status-badge ${status || "idle"}`;
  statusBadge.textContent = labelize(status || "idle");
}

function setMessage(message) {
  runMessage.textContent = message;
}

function fmt(value) {
  if (value === null || value === undefined || value === "") return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) {
    return "-";
  }
  if (Math.abs(number) >= 10) {
    return number.toFixed(1);
  }
  if (Math.abs(number) >= 1) {
    return number.toFixed(2);
  }
  return number.toFixed(4);
}

function pct(value) {
  if (value === null || value === undefined || value === "") return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) {
    return "-";
  }
  return `${(number * 100).toFixed(1)}%`;
}

function money(value) {
  if (value === null || value === undefined || value === "") return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) {
    return "-";
  }
  return `$${number.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
}

function escapeHtml(value) {
  return String(value ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function labelize(value) {
  return String(value || "idle")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function palette(index) {
  return themeColor(`series-${(index % 8) + 1}`);
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem("synthmarket-theme", theme); } catch (_) { /* storage unavailable */ }
  themeIcon.textContent = theme === "dark" ? "Light" : "Dark";
  themeToggle.setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
  window.dispatchEvent(new CustomEvent("synthmarket-theme-change", { detail: { theme } }));
}

function themeColor(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(`--chart-${name}`).trim();
}

function alphaColor(name, alpha) {
  const color = themeColor(name);
  if (color.startsWith("oklch(") && color.endsWith(")")) {
    return `${color.slice(0, -1)} / ${alpha})`;
  }
  if (/^#[0-9a-f]{6}$/i.test(color)) {
    const rgb=color.slice(1).match(/.{2}/g).map(part=>parseInt(part,16));
    return `rgba(${rgb.join(",")}, ${alpha})`;
  }
  return color;
}

window.addEventListener("resize", redrawCharts);

setActiveTab(document.querySelector(".tab-button.active")?.dataset.tabTarget || "dataTab");
bootstrap();

}
