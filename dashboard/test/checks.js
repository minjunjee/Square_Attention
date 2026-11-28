
// ===================== dashboard consistency checks (run by dashboard/test/run.js after the page script) =====================
(async () => { const fs = require("fs");
 D = JSON.parse(fs.readFileSync(process.env.DASH_STATUS || "dashboard/status.json", "utf8"));
 try { D.limits_md = fs.readFileSync(process.env.DASH_LIMITS || "notes/한계 현황.md", "utf8"); } catch (e) {}
 globalThis.figFor = window.figFor; globalThis.figCost = window.figCost;
 const unesc = s => String(s).replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, "&");
 const strip = h => unesc(String(h).replace(/<[^>]+>/g, " ")).replace(/\s+/g, " ").trim();
 const H = id => String(document.getElementById(id).innerHTML);
 let bad = 0, warn = 0; const fail = (...a) => { bad++; console.log("FAIL", ...a); }, note = (...a) => { warn++; console.log("WARN", ...a); }, doc = (...a) => console.log("DOC", ...a);
 const C = D.notes.filter(n => n.type === "candidate"), periods = [...new Set(C.map(n => n.version.split("_")[0]))].sort();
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
   if (c.live && !c.running) fail("STAGE a run is alive but the stage is", c.stage[0], n.version);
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
       if (c.hasData && !/data-(val|ref)="[^"]+"/.test(f)) fail("PERF shows no number for a candidate that has results", c.v);
       // main-screen table cells are short labels, not sentences
       for (const m of b.matchAll(/<td data-l="([^"]+)">([\s\S]*?)<\/td>/g)) { const t = strip(m[2]);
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
       if (!strip((hero.match(/<div class="who">([\s\S]*?)<\/div>/) || [])[1] || "").includes(c.main.k === "__all" ? short(c.n) : c.main.name)) fail("HERO name is not the candidate's row", p, cand); }
     const nDecT = +((hero.match(/data-dec="(\d+)"/) || [])[1]), nLiveT = +((hero.match(/data-run="(\d+)"/) || [])[1]);
     const nDecB = P.filter(c => ["끝남", "중간에 멈춤"].includes(chip(board[c.v]))).length, nLiveB = P.filter(c => chip(board[c.v]) === "실행 중").length;
     if (nDecT !== nDecB || nLiveT !== nLiveB) fail("HERO counts differ from the verdict table", p, nDecT, nDecB, nLiveT, nLiveB);
     { const liveC = P.filter(c => D.runs.some(r => r.tag === c.v && r.status === "running")).length, perfRun = P.filter(c => chip(perf[c.v]) === "실행 중").length;   // every panel shows exactly the candidates with a live process as running
       if (nLiveT !== liveC || nLiveB !== liveC || perfRun !== liveC) fail("RUNNING count differs from live processes", p, "| summary", nLiveT, "| table", nLiveB, "| metrics", perfRun, "| live", liveC); }
     const tm = heroT.match(/학습 실행 · [\d.]+ (\d+) \/ (\d+)개 끝남 · (\d+)개 학습 중/), liveRuns = D.runs.filter(r => r.status === "running" && r.kind !== "nb" && C.some(n => n.version === r.tag && n.version.startsWith(p + "_"))).length;
     if (!tm) fail("HERO training tile not found", p); else if (+tm[3] !== liveRuns) fail("HERO live trainings differ from the run records", p, tm[3], liveRuns);
     checkTxt(`summary card ${p}`, heroT); ["board", "perf", "limits", "ovp", "hr"].forEach(id => { if (genBad(H(id))) fail("TEXT undefined/NaN in", id, p); });
   } catch (e) { fail("RENDER ERROR overview", p, e.stack.split("\n").slice(0, 3).join(" | ")); } }
 OVP = null; TAB = "overview"; render();
 const hdr = strip(H("hr")), hm = hdr.match(/학습 중 모델 (\d+)개/), all = D.runs.filter(r => r.status === "running" && r.kind !== "nb").length;
 if (!hm || +hm[1] !== all) fail("HEADER model count", hm && hm[1], all);
 if (D.gpus_penguin && /(\d+) %/.test(D.gpus_penguin) && !/data-host="penguin">penguin \d+%/.test(H("hr"))) fail("HEADER penguin GPU use missing");
 { const pc = strip((H("hr").match(/<span class="pill[^"]*" data-host="penguin"[^>]*>([^<]*)<\/span>/) || [])[1] || ""); if (!/응답 없음/.test(pc) && !/\d+°C|온도 –/.test(pc)) fail("HEADER penguin chip without a temperature", "|", pc); }
 for (const m of H("hr").matchAll(/<span class="pill( warnp| errp)?" data-host="(\w+)"[^>]*>([^<]*)<\/span>/g)) { const cls = (m[1] || "").trim(), h = m[2], t = m[3], tc = (t.match(/(\d+)°C/) || [])[1];   // red = no answer, yellow = above 86°C, else plain
   const down = !!(D.hosts && D.hosts[h] && D.hosts[h].unreachable), want = down ? "errp" : tc && +tc > 86 ? "warnp" : "";
   if (cls !== want) fail("HEADER server chip colour", h, "|", t, "| class", cls || "none", "| expected", want || "none"); }
 { const vis = strip(H("hr").replace(/<span class="upd[^"]*"[^>]*>[\s\S]*?<\/span>/g, ""));   // the header stays one short line: at most about 60 characters besides the update time
   if (vis.length > 160) fail("HEADER too long", vis.length, "|", vis); if (/\d+\.\d+_[A-Z]|실행 중/.test(vis.replace(/^.*?모델 \d+개/, ""))) fail("HEADER shows notebook names or run states per server", "|", vis);
   if (/data-gpu="(0|4|5)"/.test(H("hr"))) fail("HEADER shows a GPU that is not ours (0, 4 or 5)"); }
 // ---- metrics panel: every number cell is the state's number (finished runs only), "–" only where the state has none
 for (const p of periods) { OVP = p; TAB = "overview"; render(); const perfH = H("perf");
   for (const [v, row] of Object.entries(rowsOf(perfH))) { const c = candState(C.find(n => n.version === v));
     for (const m of row.matchAll(/<td[^>]*data-col="(\w+)" data-val="([^"]*)"[^>]*>([\s\S]*?)<\/td>/g)) { const col = PERF_COLS.find(x => x.k === m[1]), want = perfCell(c, col);
       const exp = !col.cost && !col.whole && col.key(c) && c.main && c.main.nFin > 0 && c.main.vals[col.key(c)] ? c.main.vals[col.key(c)].m : col.cost && c.cost ? (c.cost.val != null ? c.cost.val : want && want.val) : col.whole && c.whole ? c.whole.lo : null;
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
 // ---- limit tiles: glanceable (no sentences, no explanations in parentheses, short); the sentences live in the detail view
 for (const m of H("limits").matchAll(/<div class="lim" data-v="lim(\d+)"><div class="k">([^<]*)<\/div>([\s\S]*?)<\/div><\/div>(?=<div class="lim"|$)/g)) { const t = strip(m[3]);
   if (t.length > 95) fail("TILE text too long", m[2], t.length, "|", t);   // numbers, tiny labels (with seed counts and the interim mark), the target with its source, and the bottom line
   if (/다\.|이다|한다/.test(t)) fail("TILE contains a sentence", m[2], "|", t);
   if (/\(/.test(t)) fail("TILE contains parentheses", m[2], "|", t);
   checkTxt(`tile ${m[2]}`, t); }
 // ---- a tile's comparison: both sides from the same metric and the same setting
 limItems().forEach((x, i) => { const c = limCalc(x); if (c && c.big && c.big.a && c.big.a.key && c.big.b && c.big.b.key && c.big.a.key !== c.big.b.key) fail("TILE compares different settings", x.name, c.big.a.key, c.big.b.key); });
 limItems().forEach(x => { const c = limCalc(x), bigs = c && c.big ? [c.big.a, c.big.b].filter(Boolean).map(b => b.v) : [x.num];   // a tile's big text is a number or "비교 대기", never a phrase
   bigs.forEach(v => { if (!/\d/.test(String(v)) && v !== "비교 대기") fail("TILE big text is a phrase without a number", x.name, "|", v); }); });
 // ---- a tile's number is its source candidate's own recorded number; its status is one of four words from one rule
 limItems().forEach(x => { const c = limCalc(x); if (!c) return;
   if (!["해결됨", "아직 부족함"].includes(c.st)) fail("TILE status word", x.name, c.st);
   if (c.big && c.big.b && /\d/.test(c.big.b.v) && !(c.prog > 0) && c.meets !== false) note("TILE bar empty although a number exists", x.name);
   const bn = c.big && (c.big.b && c.big.b.goal ? c.big.a : c.big.b);   // the measured number (the right-hand side may be the goal itself)
   const sn = c.src && D.notes.find(n => n.version === c.src); if (!sn || !bn || !/\d/.test(bn.v)) return; const s = candState(sn), have = new Set();
   { const cn = costNow(); if (cn && cn.src === c.src) have.add(`${cn.v.toFixed(2)}배`); }
   s.rows.forEach(r => Object.values(r.vals || {}).forEach(v => { if (v) { have.add(pct(v.m)); have.add(lmNum(v.m)); } }));
   if (s.cost) Object.values(s.cost.byR).forEach(v => have.add(`${v.toFixed(2)}배`)); ["1", "2", "3"].forEach(r => { const v = costAtR(sn, r); if (v != null) have.add(`${v.toFixed(2)}배`); });
   if (!have.has(bn.v)) fail("TILE number is not in its source candidate's record", x.name, bn.v, c.src);
   if (c.big.b.goal && c.big.b.v !== `${(String(x.metric).match(/^\w+(?:<=|>=)([\d.]+)/) || [])[1]}배`) fail("TILE goal is not the limit's target", x.name, c.big.b.v);
   if (!c.big.b.goal && s.decided && !placeholderTxt(sn.gain_s) && !String(sn.gain_s + " " + sn.headline).includes(bn.v.replace(/%$/, ""))) note("TILE number not in the source candidate's verdict text", x.name, bn.v, c.src); });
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
     const has = k === "cost" ? ["1", "2", "3"].some(r => costAtR(n, r) != null) || !!c.whole : k === "chain12" ? c.rows.some(r => r.nFin > 0 && r.vals.d12) : k === "synth58" ? c.kind === "synth" && c.rows.some(r => r.nFin > 0 && r.vals.a)
       : k === "vs" ? c.kind === "synth" && c.rows.some(r => /^(tied_noaux|ours)/.test(r.k) && r.nFin > 0) : k === "lm" ? c.kind === "lm" && c.rows.some(r => r.nFin > 0 && r.vals.ppl) : false;
     const verdictTxt = String((n.gain_s || "") + " " + (n.headline || "")), shown = (String(t).match(/\d+(?:\.\d+)?(?:%|배)?/g) || []).filter(s => /%|배/.test(s));
     if (t === "–" && has) fail("LIMIT row of a decided candidate shows – although its record has the number", x.name, n.version);
     if (/다\.?$/.test(String(t).trim())) fail("LIMIT row of a decided candidate is a sentence", x.name, n.version, "|", t);
     shown.forEach(s => { if (!nums.has(s) && !verdictTxt.includes(s.replace(/%$/, "")) && !verdictTxt.includes(s)) fail("LIMIT row number not in the candidate's record", x.name, n.version, s); }); }); });
 // ---- limit tiles' detail text: short number, plain sentences, computed from finished runs
 limItems().forEach((x, i) => { const c = limCalc(x); if (!c) return; checkTxt(`limit ${i + 1} number`, c.num); checkTxt(`limit ${i + 1} text`, c.goal);
   String(c.goal).split(/(?<=다\.|다\([^()]*\)\.)\s+/).forEach(s => checkSent(`limit ${i + 1}`, s)); });
 // ---- period tabs: the same chips as the state; a compact results figure on every card that has a result
 for (const p of periods) { try { TAB = "p" + p; render(); } catch (e) { fail("RENDER ERROR tab", p, e.stack.split("\n").slice(0, 3).join(" | ")); } }
 const cards = cardsOf(H("periodPanes"));
 for (const n of C) { const c = candState(n), h = cards[n.version]; if (!h) { fail("CARD missing", n.version); continue; }
   if (chip(h) !== c.stage[0]) fail("CARD stage differs", n.version, chip(h), c.stage[0]);
   if (genBad(h)) fail("CARD undefined/NaN", n.version);
   if (hasResult(c) && !/class="chart rfig"[\s\S]*?<svg/.test(h)) fail("CARD without a results figure", n.version); }
 if (/아이디어<\/span><span class="txt empty">결과가 나오면/.test(H("periodPanes"))) fail("CARD results placeholder on an idea line");
 // ---- detail windows of every candidate and every limit
 const vs = C.map(n => n.version).concat(limItems().map((_, i) => "lim" + i));
 for (const v of vs) { try { document.getElementById("mbody")._h = null; openModal(v); const h = String(document.getElementById("mbody")._h || "");
     if (genBad(h)) fail("WINDOW undefined/NaN", v);
     const n = C.find(x => x.version === v); if (!n) continue; const c = candState(n);
     if (chip(h.split('<div class="mt">')[0]) !== c.stage[0]) fail("WINDOW stage differs", v);
     if (hasResult(c) && !/class="chart rfig"[\s\S]*?<svg/.test(h)) fail("WINDOW without a results figure", v);
     if (c.decided && !/class="chart rfig"[\s\S]*?<svg/.test(h)) { if (periods.slice(-2).includes(v.split("_")[0])) fail("JUDGED candidate without a result figure in its window", v, c.verdict); else doc(rowsOfTag(v).some(r => r.status === "done") ? `${v}: 판정(${c.verdict})이 났는데 상세 창에 기록에서 그린 결과 그림이 없다.` : `${v}: 판정(${c.verdict})은 노트에만 있고 그림을 그릴 끝난 실행 기록이 없다.`); }
     { const ri = h.indexOf('<h4>결과</h4>'), fi = h.indexOf('class="chart rfig"', ri), mi = h.indexOf('<div class="md">', ri + 1);   // under 결과 the figure comes before the note's own text
       if (c.decided && ri >= 0 && fi > 0 && mi > 0 && mi < fi && !h.slice(ri, fi).includes("autores")) fail("RESULT text before the figure in the window", v); }
     for (const m of h.matchAll(/<div class="chart rfig"><h4>([^<]*)<\/h4>/g)) { const t = unesc(m[1]); if (!/ — .*\d/.test(t)) fail("FIGURE title does not give the answer in numbers", v, "|", t); checkTxt(`${v} figure title`, t); }
     if (c.liveTrain && !/class="chart lfig"/.test(h)) fail("WINDOW without a learning-curve or progress figure while training", v);
     for (const m of h.matchAll(/<div class="chart [rl]fig">[\s\S]*?<\/svg>/g)) for (const t of m[0].matchAll(/<text[^>]*>([^<]*)<\/text>/g)) checkTxt(`${v} figure label`, unesc(t[1]));
     if (n.diagram === false && !/구조 그림 없음/.test(h)) fail("WINDOW without diagram and without the notice", v);
     try { const body = fs.readFileSync(n.file, "utf8"), plain = t => String(t).replace(/\*\*|`|\$/g, "").replace(/\[\[|\]\]/g, "").trim(), wt = strip(h);   // every ### heading of the note is in the rendered window
       for (const m of body.matchAll(/^### (.+)$/gm)) { const hd = plain(m[1]); if (hd && !wt.includes(strip(mdInline(hd)))) fail("WINDOW drops a part of the note", v, "|", hd); } } catch (e) {}
     { const txt = String(h).replace(/<[^>]+>/g, " ");                     // rendered document: no raw markdown or markup left in the visible text
       for (const [re, what] of [[/\*\*/, "**"], [/\|\s*:?-{3,}/, "|---|"], [/!\[[^\]]*\]\(/, "![...]("], [/\$[^$\s]/, "$...$"], [/&lt;\/?[a-z]/i, "raw <tag>"], [/^#{1,4} |\n#{1,4} /, "# heading"]]) if (re.test(txt)) fail("WINDOW shows raw markup", v, what, "|", (txt.match(re) || [""])[0]); }
   } catch (e) { fail("MODAL ERROR", v, e.stack.split("\n").slice(0, 3).join(" | ")); } }
 // ---- runs: a run shown as running has a fresh log; a run counts once (no stale copy from another server); a paused launcher is never "측정 중"
 { const now = Date.now() / 1000;
   D.runs.filter(r => r.status === "running" && r.kind !== "nb" && typeof r.mtime === "number" && now - r.mtime > (r.total && r.step >= r.total ? 3600 : 1800) + 120).forEach(r => fail("RUN shown as running but its log has been quiet", r.tag, r.name, r.host, Math.round((now - r.mtime) / 60) + " min"));
   for (const n of C) { const c = candState(n), seeds = seedsPlanned(n);
     if (periods.slice(-2).includes(n.version.split("_")[0])) c.rows.forEach(r => { const m = (n.models || {})[r.k], p = (m && +m.seeds) || seeds; if (p > 0 && r.nAll > p) fail("ROW counts more runs than the note plans", n.version, r.k, r.nAll, ">", p); });
     const rs = rowsOfTag(n.version), names = rs.filter(r => r.kind !== "nb").map(r => `${r.group || ""}|${r.name}`); if (new Set(names).size !== names.length) fail("RUN counted twice", n.version);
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
   next = D2; await tick(); const hr2 = H("hr"), lim2 = H("limits");
   if (m && hr2 === hr1) fail("REFRESH: a changed GPU value did not re-render the header chip");
   if (m && !strip(hr2).includes(`${(+m[1] + 7) % 100}%`)) fail("REFRESH: the header does not show the new GPU value");
   if (hk && hk.length && lim2 === lim1) fail("REFRESH: changed records did not re-render the limit tiles");
   if (location.reloads) fail("REFRESH: the data refresh reloaded the page");
   const D3 = cp(D2); D3.page_stamp = String(D2.page_stamp || "x") + "-new"; next = D3; await tick(); await tick(); await tick();
   if (D2.page_stamp && location.reloads !== 1) fail("RELOAD: a new page stamp should reload the tab exactly once, it reloaded", location.reloads, "times");
   next = D0; D = D0; PAGE_V = null; location.reloads = 0; sessionStorage.clear(); render(); } catch (e) { fail("REFRESH check error", e.stack.split("\n").slice(0, 3).join(" | ")); }
 // ---- missing pieces in the notes (DOC lines; not page failures): the newest two periods
 const recent = periods.slice(-2);
 for (const n of C.filter(n => recent.includes(n.version.split("_")[0]))) { const c = candState(n);
   if (n.notebook && n.diagram === false) doc(`${n.version}: 노트북은 있는데 구조 그림 파일 dashboard/figs/${n.version}.svg가 없다.`);
   if (c.decided && placeholderTxt(String(n.result || "").replace(/^\s+/, ""))) doc(`${n.version}: 판정(${c.verdict})이 났는데 노트의 결과 칸이 아직 비어 있다.`); }
 // ---- cs103 GPUs: no UUID other than GPU 6, GPU 7 and the unexpired grants in gpu_grant.txt, neither in status.json nor on the page
 try { const ok = new Set((fs.readFileSync("scripts/cs103.sh", "utf8").match(/^GPU[67]=(GPU-[0-9a-f-]+)/gm) || []).map(l => l.split("=")[1]));
   (fs.existsSync("gpu_grant.txt") ? fs.readFileSync("gpu_grant.txt", "utf8").split("\n") : []).forEach(l => { const m = l.match(/^(GPU-[0-9a-f-]+)\s+(\d{4}-\d\d-\d\d \d\d:\d\d)/); if (m && Date.parse(m[2].replace(" ", "T") + ":00+09:00") > Date.now()) ok.add(m[1]); });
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
   const liveC = Pp.filter(c => D.runs.some(r => r.tag === c.v && r.status === "running")).length, run = +((hero.match(/data-run="(\d+)"/) || [])[1]);
   if (run !== liveC) fail("FIXTURE unreachable host: running count includes lost runs", run, liveC);
   const hm2 = strip(hr).match(/학습 중 모델 (\d+)개/); if (!hm2 || +hm2[1] !== D.runs.filter(r => r.status === "running" && r.kind !== "nb").length) fail("FIXTURE unreachable host: model count includes lost runs");
   D = D0; OVP = null; render();
 } catch (e) { fail("FIXTURE error", e.stack.split("\n").slice(0, 3).join(" | ")); }
 console.log(bad ? `TEST FAILED (${bad} failures, ${warn} warnings)` : `TEST PASSED (${warn} warnings)`, vs.length, "windows,", periods.length, "periods");
})();
