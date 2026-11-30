// Dashboard consistency test.
//   node dashboard/test/run.js [page.html] [status.json] [limits.md]
// Defaults: dashboard/index.html, dashboard/status.json, notes/한계 현황.md (paths relative to the repository root, the
// working directory). It takes the page's own script (the one <script> block before </body>), removes the two timer
// lines, runs it on a small DOM stub (stub.js) and then the checks (checks.js), which render every period's overview,
// every period tab and every detail window into strings and compare them with each candidate's state.
// Output: one line per problem, "FAIL ..." (the page disagrees with itself or breaks a wording rule), "WARN ..." and
// "DOC ..." (a note or a structure diagram is missing; not a page failure), and a last line "TEST PASSED" or "TEST FAILED".
// Nothing is written to disk.
const fs = require("fs"), path = require("path"), vm = require("vm");
const [page = "dashboard/index.html", status = "dashboard/status.json", limits = "notes/한계 현황.md"] = process.argv.slice(2);
const src = fs.readFileSync(page, "utf8"), m = src.match(/<script>\n([\s\S]*)<\/script>\s*<\/body>/);
if (!m) { console.log("FAIL the page's script block was not found"); console.log("TEST FAILED"); process.exit(0); }
let js = m[1];
for (const t of ["tick(); setInterval(tick, 15000);", "watchPage(); setInterval(watchPage, 5000);"]) {
  if (!js.includes(t)) { console.log(`FAIL the timer line "${t}" was not found`); console.log("TEST FAILED"); process.exit(0); }
  js = js.replace(t, "");
}
process.env.DASH_STATUS = status; process.env.DASH_LIMITS = limits; process.env.DASH_PAGE = page;
const code = fs.readFileSync(path.join(__dirname, "stub.js"), "utf8") + "\n" + js + "\n" + fs.readFileSync(path.join(__dirname, "checks.js"), "utf8");
global.require = require;                                  // the stub and the checks read files
try { vm.runInThisContext(code, { filename: "dashboard-test.js" }); }
catch (e) { console.log("FAIL the page script did not run:", String(e && e.stack || e).split("\n").slice(0, 3).join(" | ")); console.log("TEST FAILED"); }
