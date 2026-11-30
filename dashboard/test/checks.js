
// ===================== dashboard consistency checks (run by dashboard/test/run.js after the page script) =====================
(async () => { const fs = require("fs");
 D = JSON.parse(fs.readFileSync(process.env.DASH_STATUS || "dashboard/status.json", "utf8"));
 try { D.limits_md = fs.readFileSync(process.env.DASH_LIMITS || "notes/한계 현황.md", "utf8"); } catch (e) {}
 globalThis.figFor = window.figFor; globalThis.figCost = window.figCost;
 const unesc = s => String(s).replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, "&");
 const strip = h => unesc(String(h).replace(/<[^>]+>/g, " ")).replace(/\s+/g, " ").trim();
 const H = id => String(document.getElementById(id).innerHTML);
 let bad = 0, warn = 0; const fail = (...a) => { bad++; console.log("FAIL", ...a); }, note = (...a) => { warn++; console.log("WARN", ...a); }, doc = (...a) => console.log("DOC", ...a);
 const C = D.notes.filter(n => n.type === "candidate"), periods = [...new Set(C.map(n => n.version.split("_")[0]))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));   // by number: 0.10 after 0.9 (2026-11-29 20:3x)
 { const pp = [...new Set(C.map(n => n.version.split("_")[0]).concat(D.notes.filter(n => n.type === "period" && n.status === "running").map(n => n.version)))]; TAB = "overview"; OPEN = null; OVP = null; render();   // every running period (one that has just started, with no candidate yet, too) has its tab, newest first, and the overview shows the newest
   const priority = H("tabs").indexOf('data-tab="priority"'), overview = H("tabs").indexOf('data-tab="overview"');
   if (priority < 0 || priority >= overview) fail("PRIORITY separate tab missing or out of order");
   for (const key of ["priority","overview","lineage"]) {
     const selected = String(key === TAB);
     if (!H("tabs").includes(`data-tab="${key}" role="tab" aria-controls="pane-${key}" aria-selected="${selected}"`)) fail("TAB missing selected state or pane",key);
   }
   const tabs = [...H("tabs").matchAll(/data-tab="p([\d.]+)"/g)].map(m => m[1]), want = pp.sort((a, b) => b.localeCompare(a, undefined, { numeric: true }));
   for (const p of pp) if (!tabs.includes(p)) fail("PERIOD tab missing", p);
   if (tabs.join() !== tabs.slice().sort((a, b) => b.localeCompare(a, undefined, { numeric: true })).join()) fail("PERIOD tabs not newest first by number", tabs.join());
   for (const p of pp) { const pn = D.notes.find(n => n.type === "period" && n.version === p); if (pn && !H("periodPanes").includes(`<span class="tag">${p}</span><h2>${esc(pn.title.replace(p + " ", ""))}</h2>`)) fail("PERIOD pane without its period note title", p); } }
 const rowsOf = html => { const out = {}; for (const m of String(html).matchAll(/<tr data-v="([^"]+)"[^>]*>([\s\S]*?)<\/tr>/g)) out[m[1]] = m[2]; return out; };
 const chip = h => { const m = String(h).match(/<span class="st [^"]*"[^>]*>([^<]*)<\/span>/); return m ? unesc(m[1]) : null; };
 const cardsOf = html => { const out = {}; for (const m of String(html).matchAll(/<article class="card cc" data-v="([^"]+)">([\s\S]*?)<\/article>/g)) out[m[1]] = m[2]; return out; };
 const RUNWORDS = /실행 중|학습 중|해당 없음/;
 // a value the page computed is never "undefined" or NaN: in an attribute (figure coordinates, data-*) or as a number with its unit. A note may still mention "NaN" in its prose.
 const genBad = h => /undefined/.test(String(h)) || /="[^"]*\bNaN\b|[\d.,]\s*NaN|\bNaN\s*(%|배|ms|GiB|°C|개|step)/.test(String(h));
 // ---- wording rules for every generated sentence: no internal codes, no slash-packed numbers, no shorthand defined elsewhere
 const BADTXT = [[/`/, "backtick"], [/\b[a-z][a-z0-9]*_[a-z0-9_]+\b/, "internal row code"], [/찾는 문제/, "shorthand '찾는 문제'"], [/\d+%\s*\/\s*\d+%/, "'A% / B%'"], [/\S+\s*\/\s*\S+\s*→\s*\S+\s*\/\s*\S+/, "arrow between slash pairs"], [/undefined|NaN/, "undefined/NaN"], [/[①-⑳]/, "circled number needing a legend"]];
 const checkTxt = (where, t) => { for (const [re, what] of BADTXT) if (re.test(String(t))) fail("TEXT", where, what, "|", String(t).slice(0, 160)); };
 const checkSent = (where, t) => { checkTxt(where, t); if (!/다\.$|다\([^()]*\)\.$/.test(String(t).trim())) fail("SENTENCE does not end in '다.'", where, "|", String(t).slice(-80)); };
 const hasResult = c => c.kind === "cost" ? !!(c.cost && (Object.keys(c.cost.byR).length || Object.keys(c.cost.series || {}).length)) : !!(c.main && c.main.nFin > 0 && c.bands.some(b => c.main.vals[b.key]));   // our own setting has finished numbers
 for (const n of C) { const c = candState(n);
   [...c.brief, ...c.full, ...c.progSents].forEach((s, i) => checkSent(`${n.version} sentence ${i + 1}`, s));
   if (!c.decided && !c.hasData) checkSent(`${n.version} stage sentence`, c.sentence);
   checkTxt(`${n.version} kind`, c.kindLab); checkTxt(`${n.version} stage`, c.stage[0]); checkTxt(`${n.version} key number`, c.keyNum);
   c.rows.forEach(r => checkTxt(`${n.version} row name`, r.name));
   // a result is never computed from a row without finished runs
   if (c.hasData && c.kind !== "cost") [c.main, c.ref].forEach(r => { if (r && c.bands.some(b => r.vals[b.key]) && !(r.nFin > 0)) fail("RESULT from a row without finished runs", n.version, r.k); });
   c.rows.forEach(r => c.bands.forEach(b => { const v = r.vals[b.key]; if (v && v.s.length > r.nFin && r.k !== "__base") fail("RESULT has more values than finished runs", n.version, r.k, b.key); }));
   // the stage chip says "실행 중" only while a run is alive, or between two phases as the collector recorded it
   if (c.running && !c.live) fail("STAGE running without a live process", n.version);
   if (c.live && !c.running && !(c.decided && c.stage[0] === "판정 끝 · 분석 파일 쓰는 중")) fail("STAGE a run is alive but the stage is", c.stage[0], n.version);
   if (c.decided && c.live) note("decided but a run is still alive", n.version);
   if (c.decided && c.kind === "cost" && c.cost && c.cost.val != null && n.gain_s && !String(n.gain_s).includes(c.cost.val.toFixed(2))) note("decided cost candidate: the note's gain_s does not carry the judged value", n.version, c.cost.val.toFixed(2));
 }
 // ---- the overview of every period
 for (const p of periods) { try { TAB = "overview"; OPEN = null; OVP = p; render();
     const P = C.filter(n => n.version.startsWith(p + "_")).map(candState);
     const board = rowsOf(H("board")), perf = rowsOf(H("perf")), hero = H("hero"), heroT = strip(hero);
     for (const c of P) { const b = board[c.v], f = perf[c.v];
       if (!b) { fail("BOARD missing", c.v); continue; } if (!f) { fail("PERF missing", c.v); continue; }
       const sb = chip(b), sf = chip(f);
       if (sb !== c.stage[0] || sf !== c.stage[0]) fail("STAGE differs between panels", c.v, "| verdict table:", sb, "| metrics panel:", sf, "| state:", c.stage[0]);
       if (c.decided && !c.running) [strip((b.match(/<td data-l="진행">([\s\S]*?)<\/td>/) || [])[1] || ""), strip(f)].forEach(t => { if (RUNWORDS.test(t)) fail("DECIDED shown as running/learning/n.a.", c.v, "|", t.slice(0, 120)); });
       if (!c.running && /실행 중/.test(sb + sf)) fail("NOT RUNNING shown as running", c.v);
       const pt = strip(f); checkTxt(`${c.v} metrics panel`, pt);
       if (c.hasData && !c.aside && !c.unpaired && !/data-(val|ref)="[^"]+"/.test(f)) fail("PERF shows no number for a candidate that has results", c.v);
       // main-screen table cells are short labels, not sentences
       for (const m of b.matchAll(/<td data-l="([^"]+)">([\s\S]*?)<\/td>/g)) { const t = strip(m[2]);
         if (m[1] === "아이디어와 실험") { const ls = [...m[2].matchAll(/<div class="bl[12]">([\s\S]*?)<\/div>/g)].map(x => strip(x[1]));   // exactly two short lines: idea_short / exp_short (user 2026-11-30 10:47)
           if (ls.length !== 2 || ls[0].length > 25 || ls[1].length > 34 || ls.some(x => /다\.|다$/.test(x))) fail("BOARD idea/experiment is not two short lines", c.v, "|", ls.join(" / "));
           if (c.n.idea_short && !ls[0].includes(strip(esc(c.n.idea_short)).slice(0, 20))) fail("BOARD ignores the note's idea_short", c.v);
           if (c.n.exp_short && !ls[1].includes(strip(esc(c.n.exp_short)).slice(0, 20))) fail("BOARD ignores the note's exp_short", c.v);
           if (c.gdnMain && !ls[1].includes(gdnSign(c.gdnMain.mean))) fail("BOARD lacks the % vs GDN", c.v); continue; }
         if (/다\.|다$/.test(t) || t.length > 45 || /\(\d+\.\d+_[A-Z]/.test(t)) fail("MAIN cell is a sentence, too long or refers to a candidate", c.v, m[1], "|", t); }
       for (const m of f.matchAll(/<td[^>]*data-col="(\w+)"[^>]*>([\s\S]*?)<\/td>/g)) { const t = strip(m[2]); if (/다\.|다$/.test(t) || t.length > 70) fail("PERF cell is a sentence or too long", c.v, m[1], "|", t);
         if ((m[2].match(/<small>/g) || []).length > 2) fail("PERF cell lists more than one comparison", c.v, m[1], "|", t); }
       if (!strip(b).includes(c.line)) fail("BOARD text is not the state's line", c.v);
     }
     if (Object.keys(board).some(v => !v.startsWith(p + "_")) || Object.keys(perf).some(v => !v.startsWith(p + "_"))) fail("OVERVIEW shows another period", p);
     if (/찾는 문제/.test(String(document.getElementById("perfDesc").textContent))) fail("TEXT metrics panel explanation uses shorthand", p);
     // the summary card: its candidate and its number belong together; its counts equal the table and the run records
     const cand = (hero.match(/data-cand="([^"]*)"/) || [])[1];
     if (cand == null) fail("HERO without data-cand", p);
     else if (cand) { const c = candState(C.find(n => n.version === cand)), big = strip((hero.match(/<div class="big"[^>]*>([\s\S]*?)<small/) || [])[1] || "");
       if (big !== pct(c.headVal)) fail("HERO number does not belong to its candidate", p, cand, big, pct(c.headVal));
       if (!strip((hero.match(/<div class="who">([\s\S]*?)<\/div>/) || [])[1] || "").includes(heroName(c))) fail("HERO name is not the candidate's row", p, cand); }
     const nDecT = +((hero.match(/data-dec="(\d+)"/) || [])[1]), nLiveT = +((hero.match(/data-run="(\d+)"/) || [])[1]);
     const nDecB = P.filter(c => /<td data-l="판정" data-decision="final">/.test(board[c.v])).length, nLiveB = P.filter(c => chip(board[c.v]) === "실행 중").length;
     if (nDecT !== nDecB || nLiveT !== nLiveB) fail("HERO counts differ from the verdict table", p, nDecT, nDecB, nLiveT, nLiveB);
     { const liveC = P.filter(c => c.stage[0] !== "판정 끝 · 분석 파일 쓰는 중" && D.runs.some(r => r.tag === c.v && r.status === "running")).length, perfRun = P.filter(c => chip(perf[c.v]) === "실행 중").length;   // every panel shows exactly the candidates with a live process as running
       if (nLiveT !== liveC || nLiveB !== liveC || perfRun !== liveC) fail("RUNNING count differs from live processes", p, "| summary", nLiveT, "| table", nLiveB, "| metrics", perfRun, "| live", liveC); }
     const tm = heroT.match(/학습 실행 · [\d.]+ (\d+) \/ (\d+)개 끝남 · (\d+)개 학습 중/), liveRuns = new Set(D.runs.filter(r => r.status === "running" && r.kind !== "nb" && r.sft_phase!=="generation" && C.some(n => n.version === r.tag && n.version.startsWith(p + "_"))).map(r => r.tag + "|" + r.name + (r.sft_mode ? "|"+r.host+"|"+r.source_sha : ""))).size;   // one run name counts once even when two servers run it (the page shows one row per run)
     if (!tm) fail("HERO training tile not found", p); else if (+tm[3] !== liveRuns) fail("HERO live trainings differ from the run records", p, tm[3], liveRuns);
     checkTxt(`summary card ${p}`, heroT); ["board", "perf", "limits", "ovp", "hr"].forEach(id => { if (genBad(H(id))) fail("TEXT undefined/NaN in", id, p); });
   } catch (e) { fail("RENDER ERROR overview", p, e.stack.split("\n").slice(0, 3).join(" | ")); } }
 OVP = null; TAB = "overview"; render();
 const modelsLive = () => D.runs.filter(r => r.status === "running" && r.kind !== "nb" && r.sft_phase!=="generation").length;   // the model count is running runs only; a training probe is shown apart as "측정 N"
 const hdr = strip(H("hr")), hm = hdr.match(/학습 중 모델 (\d+)개/), all = modelsLive();
 if (!hm || +hm[1] !== all) fail("HEADER model count", hm && hm[1], all);
 if (D.gpus_penguin && /(\d+) %/.test(D.gpus_penguin) && !/data-host="penguin">penguin \d+%/.test(H("hr"))) fail("HEADER penguin GPU use missing");
 { const pc = strip((H("hr").match(/<span class="pill[^"]*" data-host="penguin"[^>]*>([^<]*)<\/span>/) || [])[1] || ""); if (!/응답 없음/.test(pc) && !/\d+°C|온도 –/.test(pc)) fail("HEADER penguin chip without a temperature", "|", pc); }
 for (const m of H("hr").matchAll(/<span class="pill( warnp| errp)?" data-host="(\w+)"[^>]*>([^<]*)<\/span>/g)) { const cls = (m[1] || "").trim(), h = m[2], t = m[3], tc = (t.match(/([\d.]+)°C/) || [])[1];   // red = no answer, yellow = 90°C or above, else plain
   const down = !!(D.hosts && D.hosts[h] && D.hosts[h].unreachable), want = down ? "errp" : tc && +tc >= 90 ? "warnp" : "";
   if (cls !== want) fail("HEADER server chip colour", h, "|", t, "| class", cls || "none", "| expected", want || "none"); }
 { const vis = strip(H("hr").replace(/<span class="upd[^"]*"[^>]*>[\s\S]*?<\/span>/g, "").replace(/<span class="pill[^"]*" data-mlml="total"[^>]*>[^<]*<\/span>/g, ""));   // the header stays one short line: at most about 60 characters besides the update time (the MLML chip, asked for on 2026-11-29, is checked on its own below)
   if (vis.length > 160) fail("HEADER too long", vis.length, "|", vis);
   for (const m of H("hr").matchAll(/<span class="pill[^"]*" data-host="cs103" data-gpu="\d+"[^>]*>([^<]*)<\/span>/g)) if (!/^GPU\d+ \d+% \d+G$/.test(strip(m[1]))) fail("HEADER GPU chip format", "|", strip(m[1]));   // seven cs103 cards of ours since 2026-11-29 20:2x: one short chip each (use and memory in use; the card's total in the chip's tooltip) if (/\d+\.\d+_[A-Z]|실행 중/.test(vis.replace(/^.*?모델 \d+개/, ""))) fail("HEADER shows notebook names or run states per server", "|", vis);
   { const okU = new Set((fs.readFileSync("scripts/cs103.sh", "utf8").match(/^GPU[67]=(GPU-[0-9a-f-]+)/gm) || []).map(l => l.split("=")[1]));   // our cards: GPU 6, GPU 7 and the unexpired grants in gpu_grant.txt (1, 2, 3 and, since 2026-11-29 20:2x, 4 and 5); GPU 0 never
     (fs.existsSync("gpu_grant.txt") ? fs.readFileSync("gpu_grant.txt", "utf8").split("\n") : []).forEach(l => { const m = l.match(/^(GPU-[0-9a-f-]+)\s+(\d{4}-\d\d-\d\d \d\d:\d\d)/); if (m && Date.parse(m[2].replace(" ", "T") + ":00+09:00") > Date.now()) okU.add(m[1]); });
     const okI = new Set([...String(D.gpus || "").matchAll(/(?:^|;)\s*(\d+), (GPU-[\w-]+),/g)].filter(m => okU.has(m[2])).map(m => m[1]));
     for (const m of H("hr").matchAll(/data-gpu="(\d+)"/g)) if (m[1] === "0" || !okI.has(m[1])) fail("HEADER shows a GPU that is not ours", m[1]); } }
 // ---- metrics panel: every number cell is the state's number (finished runs only), "–" only where the state has none
 for (const p of periods) { OVP = p; TAB = "overview"; render(); const perfH = H("perf");
   for (const [v, row] of Object.entries(rowsOf(perfH))) { const c = candState(C.find(n => n.version === v)); if (c.aside || c.unpaired) { if (/data-val="[^"]+"/.test(row)) fail("PERF row shows a side-branch or unpaired comparison", v); continue; }   // judged by a record on another problem: the row shows the verdict's own numbers, its cells stay empty
     for (const m of row.matchAll(/<td[^>]*data-col="(\w+)" data-val="([^"]*)"[^>]*>([\s\S]*?)<\/td>/g)) { const col = PERF_COLS.find(x => x.k === m[1]), want = perfCell(c, col);
       const exp = want && want.rec ? want.val : !col.cost && !col.whole && col.key(c) && c.main && c.main.nFin > 0 && c.main.vals[col.key(c)] ? c.main.vals[col.key(c)].m : col.cost && c.cost ? (c.cost.val != null ? c.cost.val : want && want.val) : col.whole && c.whole ? c.whole.lo : null;
       if (String(m[2]) !== String(exp == null ? "" : exp)) fail("PERF cell is not the state's number", v, m[1], m[2], exp);
       if (strip(m[3]) === "–" && want) fail("PERF cell empty but the state has a number", v, m[1]);
       checkTxt(`${v} metrics cell`, strip(m[3])); } } }
 // ---- lineage: one group per period, newest first; node chips equal the state
 try { TAB = "lineage"; OVP = null; render();
 { const lin = H("lineage"), order = [...lin.matchAll(/class="glab" data-p="([\d.]+)"/g)].map(m => m[1]);
   if (order.join() !== periods.slice().reverse().join()) fail("LINEAGE period order is not newest first", order.join());
   for (const m of lin.matchAll(/<div class="nd" data-v="([^"]+)"[^>]*>([\s\S]*?)<\/div><div class="tt">/g)) { const c = candState(C.find(n => n.version === m[1])); if (chip(m[2]) !== c.stage[0]) fail("LINEAGE stage differs", m[1]); }
   if (genBad(lin)) fail("LINEAGE undefined/NaN"); } } catch (e) { fail("RENDER ERROR lineage", e.stack.split("\n").slice(0, 3).join(" | ")); }
 TAB = "overview"; render();
 // ---- server lines: a server with a running run is never shown as waiting or idle
 for (const h of ["cs103", "penguin"]) { const pill = strip((H("hr").match(new RegExp(`<span class="pill[^"]*" data-host="${h}"[^>]*>([\\s\\S]*?)</span>`)) || [])[1] || "");
   if (!pill) fail("HEADER chip missing for", h);
   if (D.runs.some(r => r.host === h && r.status === "running") && /대기|쉬는 중|없음/.test(pill)) fail("HEADER shows a busy server as waiting", h, "|", pill); }
 // ---- limit tiles: the running count agrees with the live processes (every candidate of the limit with a live process counts; nothing closed or stopped counts)
 for (const x of limItems()) { const ns = limNotes(x), op = limOpen(ns), live = ns.filter(n => candState(n).live);
   for (const n of live) if (!op.includes(n)) fail("TILE running count misses a live candidate", x.name, n.version);
   for (const n of ns) {const c=candState(n);if(!c.decided && c.stage[0]==="일부 끝남 · 나머지 대기" && !op.includes(n))fail("TILE partial assessment was treated as closed",x.name,n.version);}
   for (const n of op) { const c = candState(n); if (!c.live && /넘김|멈춤|보류|^끝남$/.test(c.stage[0])) fail("TILE running count includes a closed candidate", x.name, n.version, c.stage[0]); } }
 for (const x of limItems()){
   const selected=limNotes(x).map(n=>n.version),expected=[...new Set(x.cands||[])].filter(v=>D.notes.some(n=>n.type==="candidate" && n.version===v)).sort((a,b)=>vcmp(b.split("_")[0],a.split("_")[0])||a.split("_")[1].localeCompare(b.split("_")[1]));
   const history=limitHistory(x);
   if(history.some(v=>selected.includes(v)))fail("LIMIT archive duplicates a current candidate",x.name);
   if(history.length){openLimit(limItems().findIndex(a=>a.name===x.name));const detail=H("mbody"),archive=(detail.match(/<details[^>]*data-limit-history[^>]*>([\s\S]*?)<\/details>/)||[])[1]||"";
     if(!archive || /<details[^>]*data-limit-history[^>]* open/.test(detail))fail("LIMIT archive must be collapsible",x.name);
     for(const v of history)if(!archive.includes(v))fail("LIMIT archive misses",x.name,v);
     closeModal();}
   if (JSON.stringify(selected)!==JSON.stringify(expected)) fail("LIMIT selected roster or order",x.name,selected,expected);
 }
 for (const x of limItems()) { const c = limCalc(x), ks = c && c.big ? [c.big.a, c.big.b].filter(Boolean).map(b => b.key).filter(k => /^std@/.test(String(k))) : [];   // a report-only record never sets a tile's value or target
   for (const k of ks) { const v = k.slice(4), r = (D.std_results || []).filter(q => q.version === v && q.limit === x.name).sort((p, q) => String(p.time).localeCompare(String(q.time))).pop(); if (r && r.report_only && !(D.std_results || []).some(q => q.version === v && q.limit === x.name && !q.report_only)) fail("TILE uses a report-only record", x.name, v); } }
 // ---- limit tiles: glanceable (no sentences, no explanations in parentheses, short); the sentences live in the detail view
 for (const m of H("limits").matchAll(/<div class="lim" data-v="lim(\d+)"><div class="k">([^<]*)<\/div>([\s\S]*?)<\/div><\/div>(?=<div class="lim"|$)/g)) { const t = strip(m[3]);
   if (t.length > 95) fail("TILE text too long", m[2], t.length, "|", t);   // numbers, tiny labels (with seed counts and the interim mark), the target with its source, and the bottom line
   if (/다\.|이다|한다/.test(t)) fail("TILE contains a sentence", m[2], "|", t);
   if (/\(/.test(t)) fail("TILE contains parentheses", m[2], "|", t);
   checkTxt(`tile ${m[2]}`, t); }
 // ---- a tile's comparison: both sides from the same metric and the same setting
 limItems().forEach((x, i) => { const c = limCalc(x); if (c && c.big && c.big.a && c.big.a.key && c.big.b && c.big.b.key && c.big.a.key !== c.big.b.key) fail("TILE compares different settings", x.name, c.big.a.key, c.big.b.key); });
 limItems().forEach(x => { const c = limCalc(x), bigs = c && c.big ? [c.big.a, c.big.b].filter(Boolean).map(b => b.v) : [x.num];   // a tile's big text is a number or "비교 대기", never a phrase
   bigs.forEach(v => { if (!/\d/.test(String(v)) && !["비교 대기", "측정 중"].includes(v)) fail("TILE big text is a phrase without a number", x.name, "|", v); }); });
 // ---- a tile's number is its source candidate's own recorded number; its status is one of four words from one rule
 limItems().forEach(x => { const c = limCalc(x); if (!c) return;
   if (!["해결됨", "아직 부족함"].includes(c.st)) fail("TILE status word", x.name, c.st);
   if (c.big && c.big.b && /\d/.test(c.big.b.v) && !(c.prog > 0) && c.meets !== false) note("TILE bar empty although a number exists", x.name);
   const bn = c.big && (c.big.b && c.big.b.goal ? c.big.a : c.big.b);   // the measured number (the right-hand side may be the goal itself)
   const sn = c.src && D.notes.find(n => n.version === c.src); if (!sn || !bn || !/\d/.test(bn.v)) return; const s = candState(sn), have = new Set();
   { const cn = costNow(); if (cn && cn.src === c.src) have.add(`${cn.v.toFixed(2)}배`); }
   (D.std_results || []).filter(r => r.version === c.src && r.value != null).forEach(r => { have.add(pct(r.value)); have.add(`${(+r.value).toFixed(2)}배`); have.add(`${(+r.value).toFixed(3)}배`); for (const dg of [3, 4]) have.add(`${+r.value < 0 ? "−" : +r.value > 0 && r.better === "lower" ? "+" : ""}${Math.abs(+r.value).toFixed(dg)}`); if (r.compare != null) for (const dg of [3, 4]) have.add(`${+r.compare < 0 ? "−" : +r.compare > 0 && r.better === "lower" ? "+" : ""}${Math.abs(+r.compare).toFixed(dg)}`); if (/\(%\)/.test(String(r.metric))) have.add(`${+r.value < 0 ? "−" : ""}${Math.abs(+r.value).toFixed(1)}%`); if (r.compare != null && r.better === "lower") { const dd = +r.value - +r.compare; have.add(`${dd < 0 && Math.abs(dd) >= .0005 ? "−" : "+"}${Math.abs(dd).toFixed(3)}`); } if (r.compare != null) { have.add(pct(r.compare)); have.add(`${(+r.compare).toFixed(2)}배`); have.add(`${(+r.compare).toFixed(3)}배`); } });   // the standard result record (period 0.7 on) is the candidate's own record
   (D.std_results || []).filter(r => r.version === c.src).forEach(r => { const q = recallIn(r); if (q) { have.add(q.text); have.add(q.num); } if (r.better === "lower" && r.compare != null && +r.value > 1 && +r.compare > 1) { have.add(lmPct(+r.value - +r.compare)); have.add(lmPct(+r.value - +r.compare).split(" ")[0]); } });   // the recall result and a loss difference in % (main 22:1x)
   (D.std_results || []).filter(r => r.version === c.src && r.value != null && recPts(r)).forEach(r => { have.add((+r.value).toFixed(1)); if (r.compare != null) have.add((+r.compare).toFixed(1)); });   // a score in points (0.9_C dev F1), one decimal
   s.rows.forEach(r => Object.values(r.vals || {}).forEach(v => { if (v) { have.add(pct(v.m)); have.add(lmNum(v.m)); } }));
   if (s.cost) Object.values(s.cost.byR).forEach(v => have.add(`${v.toFixed(2)}배`)); ["1", "2", "3"].forEach(r => { const v = costAtR(sn, r); if (v != null) have.add(`${v.toFixed(2)}배`); });
   { const g = {};   // question-set summaries the notebook itself recorded per run (lm_result.sets_<set>_d12, e.g. 0.6_C seen / unseen frames): the seed mean of each run setting (a single run is its own mean)
     D.runs.filter(r => r.tag === c.src && r.status === "done" && r.lm_result).forEach(r => Object.entries(r.lm_result).forEach(([k, v]) => { const m = k.match(/^sets_(\w+)_d12$/); if (!m || typeof v !== "number") return;
       const gk = String(r.name || "").replace(/_s\d+$/, "") + "|" + m[1]; (g[gk] = g[gk] || []).push(v); }));
     Object.values(g).forEach(l => have.add(pct(l.reduce((t, x) => t + x, 0) / l.length))); }
   { const rs = D.runs.filter(r => r.tag === c.src && r.kind === "lm" && (r.curve || []).length), isB = r => /^(?:[^/]*\/)?gdn(?:_w)?_s\d+$/.test(String(r.name)), own = rs.filter(isB), byRow = {};
     const base = own.length ? own : (() => { for (const v of ruleVers(x)) { const b = D.runs.filter(r => r.tag === v && r.kind === "lm" && (r.curve || []).length && isB(r)); if (b.length) return b; } return []; })();   // an interim language-model tile: the matched-seed difference at the same evaluation step, from the source candidate's own run curves
     rs.filter(r => !isB(r)).forEach(r => { const b = base.find(q => q.seed === r.seed); if (!b) return; const bm = new Map(b.curve.map(p => [p[0], p[1]])), cm = r.curve.filter(p => bm.has(p[0])).pop(); if (cm) (byRow[String(r.name).replace(/_s\d+$/, "")] = byRow[String(r.name).replace(/_s\d+$/, "")] || []).push(cm[1] - bm.get(cm[0])); });
     Object.values(byRow).forEach(l => { const m = l.reduce((a, b) => a + b, 0) / l.length; have.add(`${m < 0 && Math.abs(m) >= .0005 ? "−" : "+"}${Math.abs(m).toFixed(3)}`); have.add(lmPct(m)); have.add(lmPct(m).split(" ")[0]); }); }
   { const done = D.runs.filter(r => r.tag === c.src && r.status === "done" && r.lm_result && typeof r.lm_result.val_loss === "number"), isG = r => /^(?:[^/]*\/)?gdn_s\d+$/.test(String(r.name)), byR = {};   // the finished runs' final validation loss against the existing layer of the same seed (the tile's mean while the record lags)
     done.filter(r => !isG(r)).forEach(r => { const g = done.find(q => isG(q) && q.seed === r.seed); if (g) (byR[String(r.name).replace(/_s\d+$/, "")] = byR[String(r.name).replace(/_s\d+$/, "")] || []).push(r.lm_result.val_loss - g.lm_result.val_loss); });
     Object.values(byR).forEach(l => { const m = l.reduce((a, b) => a + b, 0) / l.length; have.add(`${m < 0 && Math.abs(m) >= .0005 ? "−" : "+"}${Math.abs(m).toFixed(3)}`); have.add(lmPct(m)); have.add(lmPct(m).split(" ")[0]); }); }
   if (!have.has(bn.v)) fail("TILE number is not in its source candidate's record", x.name, bn.v, c.src);
   if (c.big.b.goal && c.big.b.v !== `${(String(x.metric).match(/^\w+(?:<=|>=)([\d.]+)/) || [])[1]}배`) fail("TILE goal is not the limit's target", x.name, c.big.b.v);
   if (!c.big.b.goal && s.decided && !placeholderTxt(sn.gain_s) && !/% 나(음|쁨)$/.test(String(bn.v)) && !/기존 대비/.test(String(bn.lab)) && !String(sn.gain_s + " " + sn.headline).includes(bn.v.replace(/%$/, ""))) note("TILE number not in the source candidate's verdict text", x.name, bn.v, c.src); });
 // ---- limit detail tables: each limit's own metric
 limItems().forEach((x, i) => { const k = (String(x.metric).match(/^(\w+)/) || [])[1]; limNotes(x).forEach(n => { const t = limRowNum(x, n);
   if (k === "cost" && t !== "–" && !/배/.test(t)) fail("LIMIT table shows another metric", x.name, n.version, t);
   if (/^(chain12|synth58|vs)$/.test(k) && t !== "–" && !/%/.test(t)) fail("LIMIT table shows another metric", x.name, n.version, t); checkTxt(`limit table ${x.name}`, t); }); });
 // ---- a decided candidate's row in its limit table: a number from its own record (run records or its recorded verdict); "–" only when the record has no number of that limit's metric
 limItems().forEach(x => { const k = (String(x.metric).match(/^(\w+)/) || [])[1], rr = (String(x.metric).match(/@r(\d)/) || [])[1] || "2";
   limNotes(x).forEach(n => { const c = candState(n); if (!/^(채택|일부 채택|기각)$/.test(n.verdict || "")) return;
     const t = limRowNum(x, n), nums = new Set();
     c.rows.forEach(r => Object.values(r.vals || {}).forEach(v => { if (v && r.nFin > 0) { nums.add(pct(v.m)); nums.add(lmNum(v.m)); } }));
     ["1", "2", "3"].forEach(r => { const v = costAtR(n, r); if (v != null) nums.add(`${v.toFixed(2)}배`); });
     wholeRecs(n).forEach(e => nums.add(`${e.fused.toFixed(2)}배`)); if (c.whole) nums.add(`${c.whole.lo.toFixed(2)}배`);
     (D.std_results || []).filter(r => r.version === n.version && r.value != null).forEach(r => { nums.add(pct(+r.value)); if (r.compare != null) nums.add(pct(+r.compare)); });   // the candidate's own standard result record
     const has = k === "cost" ? ["1", "2", "3"].some(r => costAtR(n, r) != null) || !!c.whole : k === "chain12" ? c.rows.some(r => r.nFin > 0 && r.vals.d12) : k === "synth58" ? c.kind === "synth" && c.rows.some(r => r.nFin > 0 && r.vals.a)
       : k === "vs" ? c.kind === "synth" && c.rows.some(r => /^(tied_noaux|ours)/.test(r.k) && r.nFin > 0) : k === "lm" ? c.kind === "lm" && c.rows.some(r => r.nFin > 0 && r.vals.ppl) : false;
     const verdictTxt = String((n.gain_s || "") + " " + (n.headline || "")), shown = (String(t).match(/\d+(?:\.\d+)?(?:%|배)?/g) || []).filter(s => /%|배/.test(s));
     if (t === "–" && has) fail("LIMIT row of a decided candidate shows – although its record has the number", x.name, n.version);
     if (/다\.?$/.test(String(t).trim())) fail("LIMIT row of a decided candidate is a sentence", x.name, n.version, "|", t);
     shown.forEach(s => { if (!nums.has(s) && !verdictTxt.includes(s.replace(/%$/, "")) && !verdictTxt.includes(s)) fail("LIMIT row number not in the candidate's record", x.name, n.version, s); }); }); });
 // ---- limit tiles' detail text: short number, plain sentences, computed from finished runs
 limItems().forEach((x, i) => { const c = limCalc(x); if (!c) return; checkTxt(`limit ${i + 1} number`, c.num); checkTxt(`limit ${i + 1} text`, c.goal);
   String(c.goal).split(/(?<=다\.|다\([^()]*\)\.)\s+/).forEach(s => checkSent(`limit ${i + 1}`, s)); });
 {
   const values=["— · 층 시간 / 1.22× · 전체 시간 / 1.03× · 전체 FLOPs","—","45.5점 · F1 / +3.0% · GDN 대비","—","4.18% 낮음 · PPL/GDN"];
   const rows=[["0.10_C stack_nowin · 창 없는 조합",...values],["0.10_C stack_nowin_plain · 반복 읽기",...values],["0.8_J plain · 부분 반복 읽기",...values]];
   const h=topComparisonTable({headers:["종합","비용","표현 용량","정답률","다른 구조와 비교","언어 모델 안에서 이득"],rows});
   if(!h.includes('data-combination="0.10_C stack_nowin"')||!h.includes('data-combination="0.10_C stack_nowin_plain"')||!h.includes('data-combination="0.8_J plain"'))fail("RANK variant identity was merged");
   for(const text of ["1.22×","전체 시간","1.03×","전체 FLOPs","45.5점","+3.0%","4.18% 낮음","PPL/GDN","층 시간"])if(!h.includes(text))fail("RANK missing value or scope",text);
 }
 {const model={headers:["종합","비용","표현 용량","정답률","다른 구조와 비교","언어 모델 안에서 이득"],rows:[["1위 · 0.10_C x · 후보","1.22× · 전체 시간·공유 · GDN 1.000×","— · MQAR · GDN 84.85%","34.25% · 합성 사슬 (+7.87%) · GDN 31.75%","34.83 · PPL (+0.66%) · GDN 34.60","1.141 · 회상 bpb (−9.86%) · GDN 1.266"]]};
   const h=topComparisonTable({...model,rows:Array(3).fill(model.rows[0])});for(const [v,cl] of [["1.22×","down"],["34.25%","up"],["34.83","down"],["1.141","up"],["—",""]])if(!h.includes('<b class="'+cl+'">'+v+'</b>'))fail("RANK wrong direction or color",v,cl);
   for(const ref of ["GDN 1.000×","GDN 84.85%","GDN 31.75%","GDN 34.60","GDN 1.266"])if(!h.includes(ref))fail("RANK reference not visible",ref);
 }
 if(D.top_comparison){
   const rank=topComparisonTable(D.top_comparison);
   for(const sourceRow of D.top_comparison.rows)sourceRow.slice(1).forEach((cell,i)=>{
     for(const part of cell.split(/\s+\/\s+|<br\s*\/?\s*>/i)){
       const value=part.split(/\s*·\s*/)[0].trim();
       if(value==="—")continue;
       if((i===0)!==value.includes("×"))fail("RANK unit must match metric",i,value);
       if(!rank.includes(esc(value)))fail("RANK lost source value",i,value);
     }
   });
 }
 { const r=(name,seed,log,host="cs103",group="same")=>({name:"same/"+name+"_s"+seed,kind:"lm",tag:"0.5_X",group,seed,total:100,host,curve:log});
   const rr=[r("mine",0,[[1,1],[2,1],[3,1]]),r("mine",1,[[1,2],[2,2]]),r("gdn",0,[[1,1.2],[2,1.1],[4,3]]),r("gdn",1,[[1,2.2],[2,2.1]]),r("gdn",0,[[1,50],[2,50]],"other")];
   const data=pairedLossCurves(rr,"0.5_X mine","0.5_X gdn");
   if(!data || data.points.map(p=>p.step).join()!=="1,2" || data.seeds.join()!=="0,1" || Math.abs(data.points[1].change-100*Math.expm1(-.1))>1e-7)fail("CURVE mismatched seed, step, host or comparison");
   if(pairedLossCurves(rr.filter(q=>q.host==="other"),"0.5_X mine","0.5_X gdn"))fail("CURVE fabricated comparison");
   for(const [key,ref] of Object.entries(D.top_comparison?.references||{})){
     if(!D.runs.some(r=>r.tag===key.split(" ")[0] && (r.curve||[]).length))continue;
     const actual=pairedLossCurves(D.runs,key,ref.baseline);if(!actual)continue;
     const pane=pairedCurveFigure(key.split(" ")[0],key),val=actual.points.at(-1).change.toFixed(2).replace("-","−")+"%";
     if(!pane.includes(val)||!pane.includes("data-curve-point")||!pane.includes("검증 손실 (nats/token)"))fail("CURVE real panel lacks matching trend, delta or interactions",key,val);
   }
 }
 for(const n of C){
   if(vcmp(n.version.split("_")[0],"0.9")<0)continue;
   const stages={"측정 완료":"measured","보류":"hold","실행 대기":"queued","다음 단계 대기":"queued","준비 중":"building","다음 기간으로 넘김":"carried"};
   if(D.stage_schema===2 && !isDecided(n) && stages[n.stage] && n.status!==stages[n.stage])fail("BOARD data and screen disagree",n.version,n.stage,n.status);
   if(n.analysis_complete && n.stage==="측정 완료")fail("BOARD measured stage hides a final verdict",n.version);
   for(const fact of n.completed_measurements||[])if(fact.adopt && (!isDecided(n)||!n.verdict?.includes("채택")||!measurementPanel(n).includes(fact.effect_pct.toFixed(2))))fail("BOARD predeclared adoption not attached",n.version,fact.adopt);
   if(n.completed_measurements?.length){const panel=measurementPanel(n);for(const e of n.completed_measurements)if(!panel.includes(esc(e.source))||!panel.includes(esc(e.label)))fail("BOARD completed measurement missing",n.version,e.source);}
 }
 // Official period notes are the candidate roster, including queued, held and still-building entries.
 for (const pp of periods) {
   OVP=pp; render();
   const expected=C.filter(n=>n.version.startsWith(pp+"_")).map(n=>n.version).sort(vcmp);
   const actual=[...H("board").matchAll(/<tr data-v="([^"]+)"/g)].map(m=>m[1]);
   if(JSON.stringify(expected)!==JSON.stringify(actual))fail("ROSTER missing or misordered",pp,expected,actual);
 }
 OVP=null;render();
 // ---- period tabs: the same chips as the state; a compact results figure on every card that has a result
 for (const p of periods) { try { TAB = "p" + p; render(); } catch (e) { fail("RENDER ERROR tab", p, e.stack.split("\n").slice(0, 3).join(" | ")); } }
 const cards = cardsOf(H("periodPanes"));
 for (const n of C) { const c = candState(n), h = cards[n.version]; if (!h) { fail("CARD missing", n.version); continue; }
   if (chip(h) !== c.stage[0]) fail("CARD stage differs", n.version, chip(h), c.stage[0]);
   if (genBad(h)) fail("CARD undefined/NaN", n.version);
   if(n.note_markdown){
     for(const key of ["idea_s","exp_s"]){
       if(n[key] && !h.includes(esc(n[key]))) fail("CARD authored idea or experiment missing",n.version,key);
     }
     if(/>작성 ?중</.test(h))fail("CARD placeholder hides authored text",n.version);
   }
   if (hasResult(c) && !c.aside && !/class="chart rfig"[\s\S]*?<svg/.test(h)) fail("CARD without a results figure", n.version); }   // judged by a record of another evaluation: no run-log figure on purpose
 if (/아이디어<\/span><span class="txt empty">결과가 나오면/.test(H("periodPanes"))) fail("CARD results placeholder on an idea line");
 // ---- a record's numbers in their own unit, and one record behind a tile and its candidate's line (main 21:0x: 0.10_A "0% · 비교 200%"; 0.9_B tile −1.2% against card 3.7%)
 for (const n of C) { const c = candState(n); if (c.decided) continue; const fr = (D.std_results || []).filter(r => r.version === n.version && !r.interim && r.value != null).sort((p, q) => String(p.time).localeCompare(String(q.time))), r = fr[fr.length - 1]; if (r && recUnit(r) === "nd" && /\d%/.test(c.line)) fail("RECORD load N/d shown as a percent", n.version, "|", c.line); }   // the latest final record of an open candidate is the one its line shows
 for (const n of C) { const c = candState(n); if ((D.std_results || []).some(r => r.version === n.version && recDropped(r) && r.value != null) && /다단계 QA/.test(String(c.line))) fail("RECORD dropped zero-shot multi-hop measure on the main screen", n.version, "|", c.line); }
 limItems().forEach(x => { if (!/^realqa/.test(String(x.metric || ""))) return; const lc = limCalc(x); if (lc && lc.src && (D.std_results || []).some(r => r.version === lc.src && recDropped(r)) && !(D.std_results || []).some(r => r.version === lc.src && limSame(r.limit, x.name) && recPts(r))) fail("TILE 배운 깊이 reads the dropped measure", lc.src); });
 for (const n of C) { const c = candState(n); if (n.part_done && !c.decided && !/오류|응답 없음/.test(c.stage[0]) && (D.std_results || []).some(r => r.version === n.version && !r.interim && r.value != null) && !String(c.line).includes(`${n.part_next}부`)) fail("PART the next part is not named in the line", n.version, "|", c.line); }
 limItems().forEach(x => { const lc = limCalc(x), b = lc && lc.big && lc.big.b, n = lc && lc.src && C.find(q => q.version === lc.src); if (!b || !n) return; const c = candState(n);
   if (!c.decided && /\d/.test(String(b.v)) && /중간/.test(String(b.lab)) && / · 중간$/.test(String(c.line)) && !String(c.line).includes(String(b.v))) fail("TILE number is not in its candidate's line", x.name, lc.src, b.v, "|", c.line); });
 // ---- detail windows of every candidate and every limit
 const vs = C.map(n => n.version).concat(limItems().map((_, i) => "lim" + i));
 for (const v of vs) { try { document.getElementById("mbody")._h = null; openModal(v); const h = String(document.getElementById("mbody")._h || "");
     { const nn = C.find(x => x.version === v) || {}, own = [nn.idea, nn.exp, nn.result, nn.analysis, nn.next, nn.note_markdown, nn.headline].join(" ");   // "NaN" written in the note itself (a divergence rule) is text, not a failed number
       if (genBad(/NaN/.test(own) ? h.replace(/NaN/g, "") : h)) fail("WINDOW undefined/NaN", v); }
     const n = C.find(x => x.version === v); if (!n) continue; const c = candState(n);
     if (chip(h.split('<div class="mt">')[0]) !== c.stage[0]) fail("WINDOW stage differs", v);
     if (hasResult(c) && !/class="chart rfig"[\s\S]*?<svg/.test(h) && !(c.aside && /class="md nofig"/.test(h))) fail("WINDOW without a results figure", v);
     if (c.decided && !/class="chart rfig"[\s\S]*?<svg/.test(h) && !/class="mdfig"/.test(h)) {   /* the notebook's own result figure shown from the note counts as the result figure */ if (periods.slice(-2).includes(v.split("_")[0]) && !/class="md nofig"/.test(h)) fail("JUDGED candidate without a result figure in its window", v, c.verdict); else if (rowsOfTag(v).length || String(v).localeCompare("0.4", undefined, { numeric: true }) >= 0) doc(rowsOfTag(v).some(r => r.status === "done") ? `${v}: 판정(${c.verdict})이 났는데 상세 창에 기록에서 그린 결과 그림이 없다.` : `${v}: 판정(${c.verdict})은 노트에만 있고 그림을 그릴 끝난 실행 기록이 없다.`); }
     { const ri = h.indexOf('<h4>결과</h4>'), fi = h.indexOf('class="chart rfig"', ri), mi = h.indexOf('<div class="md">', ri + 1);   // under 결과 the figure comes before the note's own text
       if (c.decided && ri >= 0 && fi > 0 && mi > 0 && mi < fi && !h.slice(ri, fi).includes("autores")) fail("RESULT text before the figure in the window", v); }
     for (const m of h.matchAll(/<div class="chart rfig"><h4>([^<]*)<\/h4>/g)) { const t = unesc(m[1]); if (!/ — .*\d/.test(t)) fail("FIGURE title does not give the answer in numbers", v, "|", t); checkTxt(`${v} figure title`, t); }
     if (c.liveTrain && !/class="chart lfig"/.test(h)) fail("WINDOW without a learning-curve or progress figure while training", v);
     for (const m of h.matchAll(/<div class="chart [rl]fig">[\s\S]*?<\/svg>/g)) for (const t of m[0].matchAll(/<text[^>]*>([^<]*)<\/text>/g)) checkTxt(`${v} figure label`, unesc(t[1]));
     if (n.diagram === false && !/구조 그림 없음/.test(h)) fail("WINDOW without diagram and without the notice", v);
     try { const body = fs.readFileSync(n.file, "utf8"), plain = t => String(t).replace(/\*\*|`|\$/g, "").replace(/\[\[|\]\]/g, "").trim(), wt = strip(h);   // every ### heading of the note is in the rendered window
       for (const m of body.matchAll(/^### (.+)$/gm)) { const hd = plain(m[1]); if (hd && !wt.replace(/\s+/g, "").includes(strip(mdInline(hd)).replace(/\s+/g, ""))) fail("WINDOW drops a part of the note", v, "|", hd); } /* spaces ignored: inline code tags become spaces in strip() */ } catch (e) {}
     { const txt = String(h).replace(/<[^>]+>/g, " "), txtNoCode = String(h).replace(/<code[^>]*>[\s\S]*?<\/code>/g, " ").replace(/<[^>]+>/g, " ");   // rendered document: no raw markdown or markup left in the visible text
       for (const [re, what] of [[/\*\*/, "**"], [/\|\s*:?-{3,}/, "|---|"], [/!\[[^\]]*\]\(/, "![...]("], [/\$[^$\s]/, "$...$"], [/^#{1,4} |\n#{1,4} /, "# heading"]]) { const t = what === "$...$" ? txtNoCode : txt; if (re.test(t)) fail("WINDOW shows raw markup", v, what, "|", (t.match(re) || [""])[0]); }
       { const re = /&lt;\/?(?:br|sub|sup|b|i|u|s|span|div|p|img|a|em|strong|code|pre|table|tr|td|th|small|details|summary|font|hr|li|ul|ol|h[1-6])(?:\s[^&]*)?\/?&gt;/i; if (re.test(txtNoCode)) fail("WINDOW shows raw markup", v, "raw <tag>", "|", (txtNoCode.match(re) || [""])[0]); } }   // an HTML tag written in a note shows as text; a placeholder in code (<UUID 하나>) or a comparison in a formula (j<i≤t) is text by intent
   } catch (e) { fail("MODAL ERROR", v, e.stack.split("\n").slice(0, 3).join(" | ")); } }
 // ---- runs: a run shown as running has a fresh log; a run counts once (no stale copy from another server); a paused launcher is never "측정 중"
 { const now = Date.now() / 1000;
   D.runs.filter(r => r.status === "running" && r.kind !== "nb" && typeof r.mtime === "number" && now - r.mtime > (r.total && r.step >= r.total ? 3600 : 1800) + 120).forEach(r => fail("RUN shown as running but its log has been quiet", r.tag, r.name, r.host, Math.round((now - r.mtime) / 60) + " min"));
   for (const n of C) { const c = candState(n), seeds = seedsPlanned(n);
     if (periods.slice(-2).includes(n.version.split("_")[0])) c.rows.forEach(r => { const m = (n.models || {})[r.k] || (n.models || {})[String(r.k).replace(/_hs[\d-]+$/, "")], p = (m && +m.seeds) || seeds; if (p > 0 && r.nAll > p) fail("ROW counts more runs than the note plans", n.version, r.k, r.nAll, ">", p); });
     const rs = rowsOfTag(n.version), names = rs.filter(r => r.kind !== "nb").map(r => [r.group||"",r.name,...(r.sft_mode?[r.host,r.source_sha]:[])].join("|")); if (new Set(names).size !== names.length) fail("RUN counted twice", n.version);
     if (rs.some(r => r.status === "paused") && !rs.some(r => r.status === "running") && /측정 중/.test(c.progShort + " " + c.stage[0])) fail("PAUSED launcher shown as measuring", n.version, c.progShort); } }
 // ---- the header's update time: older than 2 minutes -> warning colour and "수집 멈춤"; fresh -> "자동"
 { const D0 = D, kst = s => new Date(Date.now() - s * 1000 + 9 * 3600e3).toISOString().slice(0, 19).replace("T", " ") + " KST";
   try { D = Object.assign({}, D0, { updated: kst(300) }); OVP = null; TAB = "overview"; render(); if (!/data-stale="1"[^>]*color:var\(--warn\)[^>]*>\d\d:\d\d 갱신 · 수집 멈춤</.test(H("hr"))) fail("HEADER does not say 수집 멈춤 for data 5 minutes old");
     D = Object.assign({}, D0, { updated: kst(10) }); render(); if (/수집 멈춤/.test(H("hr")) || !/\d\d:\d\d 갱신 · 자동/.test(H("hr"))) fail("HEADER says 수집 멈춤 for fresh data"); } catch (e) { fail("HEADER staleness check error", String(e)); }
   D = D0; render(); }
 // ---- live refresh: the 15-second data refresh re-renders the header chips and the limit tiles without a reload; a new page stamp reloads the tab once, never in a loop
 try { const D0 = D, cp = x => JSON.parse(JSON.stringify(x)); let next = D0; fetch = async () => ({ json: async () => cp(next), headers: { get() { return null; } } });
   OVP = null; TAB = "overview"; location.reloads = 0; sessionStorage.clear(); PAGE_V = null;
   await tick(); const hr1 = H("hr"), lim1 = H("limits");
   const D2 = cp(D0), m = String(D2.gpus || "").match(/(\d+) %/); if (m) D2.gpus = D2.gpus.replace(m[0], `${(+m[1] + 7) % 100} %`);
   const kb = D2.bench && D2.bench["0.6_K"], hk = kb && kb.verdict && Object.keys(kb.verdict.ratios || {}).filter(x => /head의 절반/.test(x)); if (hk) hk.forEach(x => kb.verdict.ratios[x] *= 1.1);
   const sr = (D2.std_results || []).filter(r => typeof r.value === "number"); sr.forEach(r => { r.value *= 1.1; });   // period 0.7 on: the tiles read the standard result records, so a changed record must re-render them too
   D2.top_comparison={headers:["종합","비용","표현 용량","정답률","다른 구조와 비교","언어 모델 안에서 이득"],rows:Array.from({length:3},(_,i)=>["후보 "+(i+1),"시간 근거","용량 근거","정답률 근거","구조 비교","언어 모델 근거"]),asof:"2026-11-30 00:00:00"};
   next = D2; await tick(); const hr2 = H("hr"), lim2 = H("limits");
   if (m && hr2 === hr1) fail("REFRESH: a changed GPU value did not re-render the header chip");
   if (m && !strip(hr2).includes(`${(+m[1] + 7) % 100}%`)) fail("REFRESH: the header does not show the new GPU value");
   if (lim2===lim1 || (lim2.match(/<td>/g)||[]).length!==18 || (lim2.match(/scope="row"/g)||[]).length!==3 || (lim2.match(/scope="col"/g)||[]).length!==7 || !lim2.includes("같은 가중치 제거 대조") || !lim2.includes("후보 3") || lim2.includes('class="lim"')) fail("REFRESH: top three candidate rows or seven columns not synced");
   if (location.reloads) fail("REFRESH: the data refresh reloaded the page");
   const D3 = cp(D2); D3.page_stamp = String(D2.page_stamp || "x") + "-new"; next = D3; await tick(); await tick(); await tick();
   if (D2.page_stamp && location.reloads !== 1) fail("RELOAD: a new page stamp should reload the tab exactly once, it reloaded", location.reloads, "times");
   next = D0; D = D0; PAGE_V = null; location.reloads = 0; sessionStorage.clear(); render(); } catch (e) { fail("REFRESH check error", e.stack.split("\n").slice(0, 3).join(" | ")); }
 for (const record of [{verdict:"기각", solves_limit:true}, {verdict:"채택", interim:true, solves_limit:true},
   {verdict:"채택", report_only:true, solves_limit:true}, {verdict:"채택", solves_limit:false}]) {
   if (acceptedGain(record)) fail("Report-only, interim, or rejected result shown as an accepted gain", record.verdict);
 }
 {
   const fixture=[{tag:"0.11_C",variant:"base_lora",sft_mode:"probe",sft_phase:"retry",seed:0},
                  {tag:"0.11_C",variant:"full_sft",sft_mode:"train",sft_phase:"training",seed:1,step:32},
                  {tag:"0.11_C",variant:"square",sft_mode:"train",sft_phase:"generation",seed:0,step:64},
                  {tag:"0.11_C",variant:"all_lora",sft_mode:"train",sft_phase:"evaluated",seed:0,sft_metrics:{em:0,f1:.45,bpb:.625,dev_questions:128}}];
   const panel=sftPanel(fixture);
   for (const text of ["재실측 대기","두 선형층만 LoRA","전체 SFT","32/64회","생성 평가 중","전체 텍스트 층 LoRA","EM 0.00%","F1 45.00점","정답 bpb 0.625"]) if (!panel.includes(text)) fail("SFT phase or score missing",text);
   if (sftPanel([])) fail("SFT panel shown with no source record");
 }
 // ---- missing pieces in the notes (DOC lines; not page failures): the newest two periods
 const recent = periods.slice(-2);
 for (const n of C.filter(n => recent.includes(n.version.split("_")[0]))) { const c = candState(n);
   if (n.notebook && n.diagram === false) doc(`${n.version}: 노트북은 있는데 구조 그림 파일 dashboard/figs/${n.version}.svg가 없다.`);
   if (c.decided && placeholderTxt(String(n.result || "").replace(/^\s+/, ""))) doc(`${n.version}: 판정(${c.verdict})이 났는데 노트의 결과 칸이 아직 비어 있다.`); }
 // ---- cs103 GPUs: no UUID other than GPU 6, GPU 7 and the unexpired grants in gpu_grant.txt, neither in status.json nor on the page
 try { const ok = new Set((fs.readFileSync("scripts/cs103.sh", "utf8").match(/^GPU[67]=(GPU-[0-9a-f-]+)/gm) || []).map(l => l.split("=")[1]));
   (fs.existsSync("gpu_grant.txt") ? fs.readFileSync("gpu_grant.txt", "utf8").split("\n") : []).forEach(l => { const m = l.match(/^(GPU-[0-9a-f-]+)\s+(\d{4}-\d\d-\d\d \d\d:\d\d)/); if (m && Date.parse(m[2].replace(" ", "T") + ":00+09:00") > Date.now()) ok.add(m[1]); });
   ok.add("GPU-19c4fd37-eca1-02a0-67ab-4d6951ec50dc");   // penguin: its own single GPU (ours), e.g. in a note's penguin queue line (0.10_H, main 21:5x); the cs103 list above stays GPUs of cs103.sh and grants only
   OVP = null; TAB = "overview"; render();
   const seen = new Set([...(JSON.stringify(D) + H("hr") + H("periodPanes") + H("board") + H("perf")).matchAll(/GPU-[0-9a-f]{8}-[0-9a-f-]{27}/g)].map(m => m[0]));
   [...seen].filter(u => !ok.has(u)).forEach(u => fail("GPU UUID that is not ours in status.json or on the page", u)); } catch (e) { fail("GPU UUID check error", String(e)); }
 // ---- fixture: one server unreachable. Its runs are "lost": no candidate of it renders "실행 중", the counts exclude them, its chip says "응답 없음"
 if (!Object.entries(D.hosts || {}).some(([h, s]) => h !== "penguin" && s.unreachable)) try { const D0 = D; D = JSON.parse(JSON.stringify(D0)); const host = "penguin";   // (skipped while another server is down: the fixture assumes only this one is)
   D.hosts = Object.assign({}, D.hosts || {}, { [host]: { unreachable: true, ok_at: "20:45", ok_ts: 0 } }); D.gpus_penguin = "";
   const onlyHere = t => D.runs.filter(r => r.tag === t && r.status === "running").every(r => r.host === host);   // a candidate whose live runs are all on this server
   let tag = (D.runs.find(r => r.host === host && (r.status === "running" || r.status === "lost") && onlyHere(r.tag)) || {}).tag;
   if (!tag) { const n = D.notes.filter(n => n.type === "candidate" && !isDecided(n) && !D.runs.some(r => r.tag === n.version && r.status === "running")).pop(); tag = n.version; D.runs.push({ tag, name: "notebook", group: "", kind: "nb", status: "running", host, step: 0, verdict: [], table: [] }); }
   D.runs.forEach(r => { if (r.host === host && r.status === "running") { r.orig_status = "running"; r.status = "lost"; } });
   D.notes.forEach(n => { if (n.type === "candidate" && D.runs.some(r => r.tag === n.version && r.status === "lost") && !D.runs.some(r => r.tag === n.version && r.status === "running") && !isDecided(n)) Object.assign(n, { stage: "서버 응답 없음", stage_cls: "bad", stage_why: `${host} 응답 없음 · 마지막 확인 20:45` }); });
   OVP = tag.split("_")[0]; TAB = "overview"; render();
   const b = rowsOf(H("board"))[tag], hr = H("hr"), hero = H("hero"), Pp = D.notes.filter(n => n.type === "candidate" && n.version.startsWith(OVP + "_")).map(candState);
   if (!b || chip(b) !== "서버 응답 없음") fail("FIXTURE unreachable host: stage is not '서버 응답 없음'", tag, b && chip(b));
   if (b && !strip(b).includes(`${host} 응답 없음 · 마지막 확인 20:45`)) fail("FIXTURE unreachable host: progress text missing", tag);
   if (!new RegExp(`class="pill errp" data-host="${host}"[^>]*>${host} 응답 없음<`).test(hr)) fail("FIXTURE unreachable host: chip is not the red '응답 없음'");
   const liveC = Pp.filter(c => c.stage[0] !== "판정 끝 · 분석 파일 쓰는 중" && D.runs.some(r => r.tag === c.v && r.status === "running")).length, run = +((hero.match(/data-run="(\d+)"/) || [])[1]);   // as in the overview check: a judged candidate whose notebook still writes its files is not counted as running (0.9_H, 22:2x)
   if (run !== liveC) fail("FIXTURE unreachable host: running count includes lost runs", run, liveC);
   const hm2 = strip(hr).match(/학습 중 모델 (\d+)개/); if (!hm2 || +hm2[1] !== modelsLive()) fail("FIXTURE unreachable host: model count includes lost runs");
   D = D0; OVP = null; render();
 } catch (e) { fail("FIXTURE error", e.stack.split("\n").slice(0, 3).join(" | ")); }
 // ---- fixture: the collector's server-side process rule (dashboard/collect.sh, the remote script), run here on a fake process list in a folder without logs.
 // A live launcher shell that runs a notebook through scripts/nbrun.sh (a retry loop between its attempts, an eval-only or measure-only notebook) makes that
 // notebook a running record, so its stage is "실행 중", never "측정 중 · 곧 실행"; a stopped launcher (state T) does not; a notebook process itself still counts.
 try { const col = fs.readFileSync(process.env.DASH_COLLECT || "dashboard/collect.sh", "utf8"), mm = col.match(/^REMOTE='python3 - <<"PY"\n([\s\S]*?)\nPY'$/m);
   if (!mm) fail("FIXTURE launcher: the collector's remote script was not found in dashboard/collect.sh");
   else { const ps = [` 1001     1 S    bash -c for t in $(seq 1 45); do CUDA_VISIBLE_DEVICES=GPU-x NB_MODE=eval scripts/nbrun.sh "code/9.9/9.9_B eval only.ipynb" > logs/nb_9.9_B_x.out 2>&1; sleep 60; done`,
       ` 1002  1001 S    sleep 60`, ` 1003     1 T    bash -c NB_MODE=train scripts/nbrun.sh "code/9.9/9.9_C paused launcher.ipynb"`, ` 1004     1 Sl   python /data/x/tmp/nbrun/nb_9.9_D_0123456789.py`].join("\n");
     const remote = mm[1].replace("DASH_RAW_PROGRESS_MODULE", fs.readFileSync("dashboard/artifact_progress.py").toString("base64"));
     const out = JSON.parse(require("child_process").execFileSync("python3", ["-I", "-c", remote], { cwd: "dashboard/test", env: Object.assign({}, process.env, { DASH_PS_FIXTURE: ps }), encoding: "utf8", timeout: 30000 }));
     const st = t => (out.find(r => r.tag === t && r.status === "running") || {}).status || "none";
     if (st("9.9_B") !== "running") fail("FIXTURE launcher: a live nbrun.sh launcher between attempts does not make its notebook running", st("9.9_B"));
     if (st("9.9_C") === "running") fail("FIXTURE launcher: a stopped (state T) launcher makes its notebook running");
     if (st("9.9_D") !== "running") fail("FIXTURE launcher: a live notebook process is not running", st("9.9_D")); } }
 catch (e) { fail("FIXTURE launcher error", String(e && e.stack || e).split("\n").slice(0, 3).join(" | ")); }
 // ---- MLML lab servers: ONE header chip "MLML GPU <total>/4 · hinton <n> · bengio <n> · lecun <n>" (user 2026-11-29: the box took too much room). Each number is the sum of
 // that server's jobs' GPUs, an unreachable server says "연결 안 됨" in place of its number and turns the chip red, as does a total above the limit; no job list -> "–";
 // the job list lives only in the chip's tooltip; no mlml record -> no chip. The live record is checked the same way.
 try { const D0 = D, M0 = D0.mlml, SV = ["hinton", "bengio", "lecun"];
   const chk = (M, where) => { D = Object.assign({}, D0, { mlml: M }); OVP = null; TAB = "overview"; render(); const hr = H("hr"), cm = hr.match(/<span class="pill( errp)?" data-mlml="total" title="([^"]*)">([^<]*)<\/span>/);
     if (!M) { if (/data-mlml/.test(hr)) fail("MLML chip shown without a record", where); return null; }
     if (!cm) { fail("MLML chip missing from the header", where); return null; }
     const txt = unesc(cm[3]), tip = unesc(cm[2]);
     if (genBad(cm[0])) fail("MLML chip undefined/NaN", where);
     if (txt.length > 70) fail("MLML chip too long", txt.length, "|", txt, where);
     if ((hr.match(/data-mlml=/g) || []).length !== 1) fail("MLML chip appears more than once", where);
     const tot = M.total == null ? "–" : String(M.total), lim = M.limit || 4;
     if (!txt.startsWith(`MLML GPU ${tot}/${lim} · `)) fail("MLML total differs from the record", where, "|", txt);
     const down = SV.some(s => !(M.servers[s] || {}).reachable), red = down || (M.total != null && M.total > lim);
     if (!!cm[1] !== red) fail("MLML chip colour", where, "| red", !!cm[1], "| expected", red);
     for (const s of SV) { const x = M.servers[s] || {}, m = txt.match(new RegExp(`(?:^|· )${s} (연결 안 됨|–|\\d+)(?= ·|$)`));
       if (!m) { fail("MLML server missing from the chip", s, where, "|", txt); continue; }
       if (!x.reachable) { if (m[1] !== "연결 안 됨") fail("MLML unreachable server does not say 연결 안 됨", s, where); continue; }
       if (x.jobs == null) { if (m[1] !== "–") fail("MLML GPU count shown without a job list", s, where); continue; }
       const sum = x.jobs.reduce((a, j) => a + (+j.gpus || 0), 0); if (+m[1] !== sum || +x.gpus !== sum) fail("MLML server GPU count is not the sum of its jobs", s, m[1], sum, where);
       for (const j of x.jobs) if (!tip.includes(`${s} ${j.id} ${j.name} · `)) fail("MLML job missing from the chip's tooltip", s, j.id, where); }
     if (/sa_|\d+:\d+:\d+/.test(txt)) fail("MLML job details on the main screen (they belong in the tooltip)", where, "|", txt);
     return { txt, tip }; };
   const J = (id, name, state, gpus, el, node, mem) => ({ id, name, state, gpus, elapsed: el, node, mem_gb: mem });
   const F = { limit: 4, total: 2, servers: { hinton: { reachable: true, ok_at: "16:20", gpus: 1, jobs: [J("1201", "sa_0.9_C", "RUNNING", 1, "1:23:45", "hinton", 6.3)] },
     bengio: { reachable: true, ok_at: "16:20", gpus: 1, jobs: [J("1202", "sa_0.9_D", "PENDING", 1, "0:00", "bengio", null)] }, lecun: { reachable: false, ok_at: "15:58", gpus: null, jobs: null } }, other: [] };
   const r1 = chk(F, "fixture");
   if (r1) { if (r1.txt !== "MLML GPU 2/4 · hinton 1 · bengio 1 · lecun 연결 안 됨") fail("MLML fixture: chip text", "|", r1.txt);
     if (!r1.tip.includes("hinton 1201 sa_0.9_C · 실행 중 · GPU 1장 · 1시간 23분 · 메모리 6.3 GB")) fail("MLML fixture: hinton job in the tooltip", "|", r1.tip);
     if (!r1.tip.includes("bengio 1202 sa_0.9_D · 대기 · GPU 1장 · 1분 미만")) fail("MLML fixture: bengio pending job in the tooltip", "|", r1.tip); }
   const FA = JSON.parse(JSON.stringify(F)); FA.servers.lecun = { reachable: true, ok_at: "16:20", gpus: 0, jobs: [] }; const r2 = chk(FA, "fixture all reachable");
   if (r2 && r2.txt !== "MLML GPU 2/4 · hinton 1 · bengio 1 · lecun 0") fail("MLML fixture: chip text when all answer", "|", r2.txt);
   const F5 = JSON.parse(JSON.stringify(FA)); F5.total = 5; F5.servers.hinton.jobs.push(J("1203", "x", "RUNNING", 3, "2-03:04:05", "hinton", null)); F5.servers.hinton.gpus = 4; const r3 = chk(F5, "fixture over the limit");
   if (r3 && !r3.tip.includes("2일 3시간")) fail("MLML fixture: elapsed time in days");
   const FU = JSON.parse(JSON.stringify(FA)); FU.total = null; Object.values(FU.servers).forEach(x => { x.jobs = null; x.gpus = null; }); chk(FU, "fixture without a job list");
   const F3 = JSON.parse(JSON.stringify(F)); F3.total = null; Object.values(F3.servers).forEach(x => { x.reachable = false; x.jobs = null; x.gpus = null; }); chk(F3, "fixture all unreachable");
   chk(null, "no record"); if (M0) chk(M0, "live record");
   D = D0; OVP = null; TAB = "overview"; render(); } catch (e) { fail("MLML check error", e.stack.split("\n").slice(0, 3).join(" | ")); }
 // ---- the language-model tile against the latest standard record of its source (main 19:5x): when the source has a record of final losses, the tile number is that record's difference or the mean of the deciding row's finished runs, never an interim curve value of another row
 limItems().forEach(x => { if (!/^lm\b/.test(String(x.metric))) return; const c = limCalc(x); if (!c || !c.src || !c.big || !c.big.b) return;
   const r = stdRec(c.src, x.name); if (!(r && r.value != null && r.compare != null && r.better === "lower" && +r.value > 1 && +r.compare > 1)) return;
   const f3 = v => `${v < 0 && Math.abs(v) >= .0005 ? "−" : "+"}${Math.abs(v).toFixed(3)}`, ok = new Set([f3(+r.value - +r.compare)]);
   const nn = D.notes.find(q => q.version === c.src), row = nn && ([nn.exp_s, nn.exp, nn.headline].map(String).join(" ").match(/판정 행 ([a-z][a-z0-9_]*)/) || [])[1];
   if (row) { const done = D.runs.filter(q => q.tag === c.src && q.status === "done" && q.lm_result && typeof q.lm_result.val_loss === "number"), ds = done.filter(q => new RegExp(`^(?:[^/]*/)?${row}(?:_hs[\\d-]+)?_s\\d+$`).test(String(q.name))).map(q => { const g = done.find(z => z.seed === q.seed && /^(?:[^/]*\/)?gdn_s\d+$/.test(String(z.name))); return g ? q.lm_result.val_loss - g.lm_result.val_loss : null; }).filter(v => v != null);
     if (ds.length) { ok.add(f3(ds.reduce((a, b) => a + b, 0) / ds.length)); ok.add(lmPct(ds.reduce((a, b) => a + b, 0) / ds.length)); ok.add(lmPct(ds.reduce((a, b) => a + b, 0) / ds.length).split(" ")[0]); } }
   ok.add(lmPct(+r.value - +r.compare)); ok.add(lmPct(+r.value - +r.compare).split(" ")[0]);   // the same difference as perplexity % against the old layer (main 22:1x)
   if (!ok.has(c.big.b.v)) fail("TILE LM number disagrees with the latest record of its source", c.src, c.big.b.v, [...ok].join(" or ")); });
 // ---- evaluation-only runners (0.9_B's benchmark evaluations, counted by the collector as eval_procs): the progress line counts them, never just "측정 중"
 for (const n of D.notes.filter(n => n.type === "candidate")) { const c = candState(n); if (c.decided || c.liveTrain) continue; const k = D.runs.filter(r => r.tag === n.version && r.kind === "nb" && r.status === "running").reduce((s, r) => s + (+r.eval_procs || 0), 0);
   if (k && c.progShort !== `평가 ${k}개 도는 중` && !/응답 없음/.test(c.progShort)) fail("PROGRESS evaluation runners not counted", n.version, k, "|", c.progShort); }
 // ---- every other tile against the latest standard record of its source (2026-11-29 20:3x, main: the same cross-check beyond the language-model tile): when the source has a record with a value for this limit, the tile's measured number is that latest record's value (a report-only record counts only when the source has no other)
 limItems().forEach(x => { if (/^lm\b/.test(String(x.metric))) return; const c = limCalc(x); if (!c || !c.src || !c.big) return; const bn = c.big.b && c.big.b.goal ? c.big.a : c.big.b; if (!bn || !/\d/.test(String(bn.v))) return;
   const all = (D.std_results || []).filter(r => r.version === c.src && r.limit === x.name && r.value != null).sort((p, q) => String(p.time).localeCompare(String(q.time))), main = all.filter(r => !r.report_only), r = (main.length ? main : all).pop(); if (!r) return;
   const v = +r.value, ok = new Set([pct(v), `${v.toFixed(2)}배`, `${v.toFixed(3)}배`]); for (const dg of [3, 4]) ok.add(`${v < 0 ? "−" : r.better === "lower" && v > 0 ? "+" : ""}${Math.abs(v).toFixed(dg)}`);
   if (/\(%\)|%/.test(String(r.metric))) { ok.add(`${v < 0 ? "−" : ""}${Math.abs(v).toFixed(1)}%`); ok.add(`${v < 0 ? "−" : v > 0 ? "+" : ""}${Math.abs(v).toFixed(1)}%`); }
   [r].concat(all).forEach(q => { const ri = recallIn(q); if (ri) { ok.add(ri.text); ok.add(ri.num); } });   // the answer-in-context recall result of the same record (0.10_A part B)
   if (!ok.has(String(bn.v))) fail("TILE number disagrees with the latest record of its source", x.name, c.src, bn.v, `기록 ${r.time} ${r.host} 값 ${r.value}`); });
 // ---- the 현 상황 정리 button (user request 2026-11-29 18:45): it is in the header and its window renders every heading of notes/현 상황 정리.md
 try { if (!D.situation_md) { try { D.situation_md = fs.readFileSync("notes/현 상황 정리.md", "utf8"); } catch (e) {} }
   if (D.situation_md) { TAB = "overview"; OPEN = null; OVP = null; render();
     if (!/<header>[\s\S]*data-open="sit"[^>]*>현 상황 정리<\/button>[\s\S]*<\/header>/.test(fs.readFileSync(process.env.DASH_PAGE || "dashboard/index.html", "utf8"))) fail("SITUATION button missing in the header");
     openModal("sit"); const w = strip(String(document.getElementById("mbody").innerHTML)).replace(/\s+/g, "");
     for (const m of D.situation_md.matchAll(/^#{1,4} (.+)$/gm)) { const hd = strip(mdInline(m[1].replace(/\*\*/g, ""))).replace(/\s+/g, ""); if (!w.includes(hd)) fail("SITUATION window drops a section", m[1]); }
     for (const [re, what] of [[/\*\*/, "**"], [/\|\s*:?-{3,}/, "|---|"], [/(^|\s)#{1,4}\s/, "# heading"]]) if (re.test(strip(String(document.getElementById("mbody").innerHTML)))) fail("SITUATION window shows raw markup", what);
     OPEN = null; } }
 catch (e) { fail("SITUATION check error", String(e && e.stack || e).split("\n").slice(0, 3).join(" | ")); }
// ---- critic prompt panel (user 2026-11-30 10:35): collapsed, with its period, file time and a copy button; the leaderboard title word (user 10:5x)
try { OVP = null; TAB = "overview"; render();
  if (D.critic_md && D.critic_md.text) { if (!/외부 크리틱 프롬프트 \(\d+\.\d+\)/.test(strip(H("criticSum"))) || !/복사/.test(H("criticSum")) || !H("criticBody")) fail("CRITIC panel missing title, period, copy button or body"); }
  if (/우선순위/.test(H("tabs"))) fail("TAB still says 우선순위 instead of 리더보드");
} catch (e) { fail("CRITIC check error", String(e.stack || e).split("\n").slice(0, 3).join(" | ")); }
// ---- audit 11:25: the leaderboard title line comes from its note, row names keep the row, secondary values stay; old or held candidates are never "실행 대기"
try { OVP = null; TAB = "priority"; render();
  if (/원 GDN 대비 검증된 언어 성능 우위 없음/.test(H("limConc") + (document.getElementById("limConc").textContent || "")) && !/원 GDN 대비 검증된 언어 성능 우위 없음/.test(String(D.top_comparison?.intro || ""))) fail("LEADERBOARD title line is hard-coded, not the note's intro");
  if (/연구 중단/.test(String(document.getElementById("researchClock").textContent || ""))) fail("LEADERBOARD shows the stopped research clock");
  for (const row of (D.top_comparison?.rows || [])) { const m = row[0].replace(/^\d+위\s*·\s*/, "").match(/^(\d+\.\d+_[A-Z])\s+([^·]+?)\s*(?:·|$)/); if (m && !H("limits").includes(`<span class="ver">${esc(m[1] + " " + m[2].trim())}</span>`)) fail("LEADERBOARD row name without its row", m[1], m[2]); }
  const curP = (C.find(n => n.type === "period" && n.status === "running") || {}).version;
  for (const n of C.filter(n => n.type === "candidate")) { const c = candState(n);
    if (["stopped", "dropped", "hold", "on_hold"].includes(n.status) && /실행 대기/.test(c.stage[0])) fail("STAGE: a stopped, dropped or held note shows 실행 대기", n.version);
    if (curP && vcmp(n.version.split("_")[0], curP) < 0 && c.stage[0] === "실행 대기") fail("STAGE: a candidate of an older period shows 실행 대기", n.version); }
  OVP = null; TAB = "overview"; render(); } catch (e) { fail("AUDIT 11:25 check error", String(e.stack || e).split("\n").slice(0, 3).join(" | ")); }
 console.log(bad ? `TEST FAILED (${bad} failures, ${warn} warnings)` : `TEST PASSED (${warn} warnings)`, vs.length, "windows,", periods.length, "periods");
})();
