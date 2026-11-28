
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
 // ---- wording rules for every generated sentence: no internal codes, no slash-packed numbers, no shorthand defined elsewhere
 const BADTXT = [[/`/, "backtick"], [/\b[a-z][a-z0-9]*_[a-z0-9_]+\b/, "internal row code"], [/찾는 문제/, "shorthand '찾는 문제'"], [/\d+%\s*\/\s*\d+%/, "'A% / B%'"], [/\S+\s*\/\s*\S+\s*→\s*\S+\s*\/\s*\S+/, "arrow between slash pairs"], [/undefined|NaN/, "undefined/NaN"]];
 const checkTxt = (where, t) => { for (const [re, what] of BADTXT) if (re.test(String(t))) fail("TEXT", where, what, "|", String(t).slice(0, 160)); };
 const checkSent = (where, t) => { checkTxt(where, t); if (!/다\.$|다\([^()]*\)\.$/.test(String(t).trim())) fail("SENTENCE does not end in '다.'", where, "|", String(t).slice(-80)); };
 const hasResult = c => c.kind === "cost" ? !!(c.cost && (Object.keys(c.cost.byR).length || Object.keys(c.cost.series || {}).length)) : c.rows.some(r => r.nFin > 0 && c.bands.some(b => r.vals[b.key]) && (Object.keys(r.depth || {}).length || r.vals.ppl));
 for (const n of C) { const c = candState(n);
   [...c.brief, ...c.full, ...c.progSents].forEach((s, i) => checkSent(`${n.version} sentence ${i + 1}`, s));
   if (!c.decided && !c.hasData) checkSent(`${n.version} stage sentence`, c.sentence);
   checkTxt(`${n.version} kind`, c.kindLab); checkTxt(`${n.version} stage`, c.stage[0]); checkTxt(`${n.version} key number`, c.keyNum);
   c.rows.forEach(r => checkTxt(`${n.version} row name`, r.name));
   // a result is never computed from a row without finished runs
   if (c.hasData && c.kind !== "cost") [c.main, c.ref].forEach(r => { if (r && c.bands.some(b => r.vals[b.key]) && !(r.nFin > 0)) fail("RESULT from a row without finished runs", n.version, r.k); });
   c.rows.forEach(r => c.bands.forEach(b => { const v = r.vals[b.key]; if (v && v.s.length > r.nFin && r.k !== "__base") fail("RESULT has more values than finished runs", n.version, r.k, b.key); }));
   // the stage chip says "실행 중" only while a run is alive, or between two phases as the collector recorded it
   if (c.running && !c.live && !n.stage_between) fail("STAGE running without a live run", n.version);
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
       const pt = strip(f); if (/아직 결과 없음/.test(pt) && (c.hasData || c.decided)) fail("PERF says no result but there is one", c.v);
       if (c.hasData) { checkTxt(`${c.v} metrics panel`, pt); if (!pt.includes(c.metric)) fail("PERF text is not the state's sentence", c.v); }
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
     const nDecT = +((heroT.match(/판정이 끝난 후보는 (\d+)개/) || [])[1]), nLiveT = +((heroT.match(/실행 중인 후보는 (\d+)개/) || [])[1]);
     const nDecB = P.filter(c => ["끝남", "중간에 멈춤"].includes(chip(board[c.v]))).length, nLiveB = P.filter(c => chip(board[c.v]) === "실행 중").length;
     if (nDecT !== nDecB || nLiveT !== nLiveB) fail("HERO counts differ from the verdict table", p, nDecT, nDecB, nLiveT, nLiveB);
     const tm = heroT.match(/학습 실행 · [\d.]+ (\d+) \/ (\d+)개 끝남 · (\d+)개 학습 중/), liveRuns = D.runs.filter(r => r.status === "running" && r.kind !== "nb" && C.some(n => n.version === r.tag && n.version.startsWith(p + "_"))).length;
     if (!tm) fail("HERO training tile not found", p); else if (+tm[3] !== liveRuns) fail("HERO live trainings differ from the run records", p, tm[3], liveRuns);
     checkTxt(`summary card ${p}`, heroT); ["board", "perf", "limits", "ovp", "hr"].forEach(id => { if (/undefined|NaN/.test(strip(H(id)))) fail("TEXT undefined/NaN in", id, p); });
   } catch (e) { fail("RENDER ERROR overview", p, e.stack.split("\n").slice(0, 3).join(" | ")); } }
 OVP = null; TAB = "overview"; render();
 const hdr = strip(H("hr")), hm = hdr.match(/지금 학습 중인 모델 (\d+)개/), all = D.runs.filter(r => r.status === "running" && r.kind !== "nb").length;
 if (!hm || +hm[1] !== all) fail("HEADER model count", hm && hm[1], all);
 // ---- limit tiles: short number, plain sentences, computed from finished runs
 limItems().forEach((x, i) => { const c = limCalc(x); if (!c) return; checkTxt(`limit ${i + 1} number`, c.num); checkTxt(`limit ${i + 1} text`, c.goal);
   String(c.goal).split(/(?<=다\.|다\([^()]*\)\.)\s+/).forEach(s => checkSent(`limit ${i + 1}`, s)); });
 for (const m of H("limits").matchAll(/<div class="x">([^<]*)<\/div>/g)) checkTxt("limit tile candidates", unesc(m[1]));
 // ---- period tabs: the same chips as the state; a compact results figure on every card that has a result
 for (const p of periods) { try { TAB = "p" + p; render(); } catch (e) { fail("RENDER ERROR tab", p, e.stack.split("\n").slice(0, 3).join(" | ")); } }
 const cards = cardsOf(H("periodPanes"));
 for (const n of C) { const c = candState(n), h = cards[n.version]; if (!h) { fail("CARD missing", n.version); continue; }
   if (chip(h) !== c.stage[0]) fail("CARD stage differs", n.version, chip(h), c.stage[0]);
   if (/undefined|NaN/.test(h)) fail("CARD undefined/NaN", n.version);
   if (hasResult(c) && !/class="chart rfig"[\s\S]*?<svg/.test(h)) fail("CARD without a results figure", n.version); }
 if (/아이디어<\/span><span class="txt empty">결과가 나오면/.test(H("periodPanes"))) fail("CARD results placeholder on an idea line");
 // ---- detail windows of every candidate and every limit
 const vs = C.map(n => n.version).concat(limItems().map((_, i) => "lim" + i));
 for (const v of vs) { try { document.getElementById("mbody")._h = null; openModal(v); const h = String(document.getElementById("mbody")._h || "");
     if (/undefined|NaN/.test(h)) fail("WINDOW undefined/NaN", v);
     const n = C.find(x => x.version === v); if (!n) continue; const c = candState(n);
     if (chip(h.split('<div class="mt">')[0]) !== c.stage[0]) fail("WINDOW stage differs", v);
     if (hasResult(c) && !/class="chart rfig"[\s\S]*?<svg/.test(h)) fail("WINDOW without a results figure", v);
     if (c.liveTrain && !/class="chart lfig"/.test(h)) fail("WINDOW without a learning-curve or progress figure while training", v);
     for (const m of h.matchAll(/<div class="chart [rl]fig">[\s\S]*?<\/svg>/g)) for (const t of m[0].matchAll(/<text[^>]*>([^<]*)<\/text>/g)) checkTxt(`${v} figure label`, unesc(t[1]));
     if (n.diagram === false && !/구조 그림 없음/.test(h)) fail("WINDOW without diagram and without the notice", v);
   } catch (e) { fail("MODAL ERROR", v, e.stack.split("\n").slice(0, 3).join(" | ")); } }
 // ---- missing pieces in the notes (DOC lines; not page failures): the newest two periods
 const recent = periods.slice(-2);
 for (const n of C.filter(n => recent.includes(n.version.split("_")[0]))) { const c = candState(n);
   if ((c.done > 0 || c.decided) && n.diagram === false) doc(`${n.version}: 끝난 실행이나 판정이 있는데 구조 그림 파일 dashboard/figs/${n.version}.svg가 없다.`);
   if (c.decided && placeholderTxt(String(n.result || "").replace(/^\s+/, ""))) doc(`${n.version}: 판정(${c.verdict})이 났는데 노트의 결과 칸이 아직 비어 있다.`); }
 console.log(bad ? `TEST FAILED (${bad} failures, ${warn} warnings)` : `TEST PASSED (${warn} warnings)`, vs.length, "windows,", periods.length, "periods");
})();
