"""Build the React + TypeScript research terminal without Node.

The official TypeScript compiler (npm `typescript`) runs inside embedded V8 (the `mini-racer` Python package):
1. vendor packages are fetched from the npm registry once, their sha512 checked against the registry's integrity
   field and recorded in web/vendor.lock.json (later builds refuse a different tarball);
2. every web/src file is type-checked with `strict` against the real React type definitions;
3. each file is transpiled to CommonJS and a small loader bundles them into dist/js/app.js; React, ReactDOM and
   Plotly (the cartesian partial bundle) are loaded as their official UMD builds from dist/vendor/;
4. `--test` runs web/tests/*.test.ts in V8 against reference values computed in Python (parity of the engine port).

Output (web/dist, served as is or copied to the website's apps/market-regime-oracle/):
    index.html  terminal.css  js/app.js  vendor/*.js  data/*.json (copied from web/data)
The page contract is unchanged from the vanilla version: a <div id="mro-terminal" data-base="..."> plus
terminal.css and js/app.js; app.js loads the vendor scripts from data-base if the host page has not.

With Node installed the same sources type-check the conventional way: `cd web && npm install && npm run typecheck`.

    python scripts/build_web.py [--test] [--out web/dist] [--skip-typecheck]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
CACHE = WEB / ".vendor-cache"
LOCK = WEB / "vendor.lock.json"
VENDOR = {
    "typescript": "5.6.3",
    "react": "18.3.1",
    "react-dom": "18.3.1",
    "@types/react": "18.3.12",
    "@types/react-dom": "18.3.1",
    "@types/prop-types": "15.7.13",
    "csstype": "3.1.3",
    "plotly.js-cartesian-dist-min": "2.35.2",
}
UMD = {
    "react": "umd/react.production.min.js",
    "react-dom": "umd/react-dom.production.min.js",
    "plotly.js-cartesian-dist-min": "plotly-cartesian.min.js",
}


def fetch(name: str, version: str) -> Path:
    dest = CACHE / f"{name.replace('/', '__')}@{version}"
    if dest.exists():
        return dest
    lock = json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.exists() else {}
    meta = json.load(urllib.request.urlopen(f"https://registry.npmjs.org/{name.replace('/', '%2F')}/{version}", timeout=60))
    integrity = meta["dist"]["integrity"]
    key = f"{name}@{version}"
    if key in lock and lock[key] != integrity:
        raise SystemExit(f"integrity of {key} changed: lock {lock[key]} registry {integrity}")
    data = urllib.request.urlopen(meta["dist"]["tarball"], timeout=180).read()
    algo, b64 = integrity.split("-", 1)
    if algo != "sha512" or base64.b64encode(hashlib.sha512(data).digest()).decode() != b64:
        raise SystemExit(f"sha512 mismatch for {key}")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            rel = m.name.split("/", 1)[1] if "/" in m.name else m.name
            if ".." in rel or rel.startswith("/"):
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(tf.extractfile(m).read())
    lock[key] = integrity
    LOCK.write_text(json.dumps(dict(sorted(lock.items())), indent=1) + "\n", encoding="utf-8")
    return dest


def collect_sources(dirs) -> dict:
    out = {}
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.suffix in (".ts", ".tsx") and p.is_file():
                out["/" + p.relative_to(ROOT).as_posix()] = p.read_text(encoding="utf-8")
    return out


class TS:
    def __init__(self):
        from py_mini_racer import MiniRacer
        ts_dir = fetch("typescript", VENDOR["typescript"])
        self.ctx = MiniRacer()
        self.ctx.eval("var module = undefined, exports = undefined, require = undefined;")
        self.ctx.eval((ts_dir / "lib" / "typescript.js").read_text(encoding="utf-8"))
        self.ctx.eval("var __files = {};")
        self.lib_dir = ts_dir / "lib"

    def put(self, path: str, text: str):
        self.ctx.call("(function(k, v){ __files[k] = v; return 0; })", path, text)

    def typecheck(self, roots: list[str]) -> list[str]:
        for p in self.lib_dir.glob("lib.*.d.ts"):
            self.put("/lib/" + p.name, p.read_text(encoding="utf-8"))
        for name in ("@types/react", "@types/react-dom", "@types/prop-types", "csstype"):
            d = fetch(name, VENDOR[name])
            for f in d.rglob("*"):
                if f.suffix in (".ts",) or f.name == "package.json":
                    self.put(f"/node_modules/{name}/" + f.relative_to(d).as_posix(), f.read_text(encoding="utf-8"))
        js = r"""
(function(roots){
  var opts = {strict: true, noEmit: true, target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS,
              moduleResolution: ts.ModuleResolutionKind.Node10, jsx: ts.JsxEmit.React, esModuleInterop: true,
              skipLibCheck: true, types: [], noFallthroughCasesInSwitch: true, noImplicitReturns: true,
              lib: ['lib.es2020.d.ts', 'lib.dom.d.ts', 'lib.dom.iterable.d.ts']};
  function dirs(p) { var out = {}; var pre = p.replace(/\/?$/, '/'); for (var k in __files) { if (k.indexOf(pre) === 0) { var rest = k.slice(pre.length); var i = rest.indexOf('/'); if (i > 0) out[rest.slice(0, i)] = 1; } } return Object.keys(out); }
  var host = {
    getSourceFile: function(fn, lv){ var t = __files[fn]; return t === undefined ? undefined : ts.createSourceFile(fn, t, lv, true); },
    getDefaultLibFileName: function(){ return '/lib/lib.d.ts'; }, getDefaultLibLocation: function(){ return '/lib'; },
    writeFile: function(){}, getCurrentDirectory: function(){ return '/'; }, getDirectories: dirs,
    fileExists: function(fn){ return __files[fn] !== undefined; }, readFile: function(fn){ return __files[fn]; },
    directoryExists: function(d){ var pre = d.replace(/\/?$/, '/'); for (var k in __files) if (k.indexOf(pre) === 0) return true; return false; },
    realpath: function(p){ return p; }, getCanonicalFileName: function(f){ return f; },
    useCaseSensitiveFileNames: function(){ return true; }, getNewLine: function(){ return '\n'; }
  };
  var prog = ts.createProgram(roots, opts, host);
  var diags = ts.getPreEmitDiagnostics(prog);
  return JSON.stringify(diags.map(function(d){
    var where = '';
    if (d.file) { var lc = d.file.getLineAndCharacterOfPosition(d.start || 0); where = d.file.fileName + ':' + (lc.line + 1) + ':' + (lc.character + 1) + ' '; }
    return where + ts.flattenDiagnosticMessageText(d.messageText, '\n');
  }));
})
"""
        return json.loads(self.ctx.call(js, roots))

    def transpile(self, path: str, text: str) -> str:
        js = """(function(src, fn){ return ts.transpileModule(src, {fileName: fn, compilerOptions: {target: ts.ScriptTarget.ES2020,
                 module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.React, esModuleInterop: true}}).outputText; })"""
        return self.ctx.call(js, text, path)


LOADER = r"""(function(){
var M = %(modules)s;
var X = {"react": function(){ return window.React; }, "react-dom": function(){ return window.ReactDOM; },
         "react-dom/client": function(){ return window.ReactDOM; }};
var C = {};
function res(from, req) {
  if (X[req]) return req;
  var base = from.split('/'); base.pop();
  req.split('/').forEach(function(s){ if (s === '..') base.pop(); else if (s !== '.') base.push(s); });
  var id = base.join('/');
  if (M[id]) return id;
  if (M[id + '/index']) return id + '/index';
  throw new Error('module not found: ' + req + ' from ' + from);
}
function load(id) {
  if (X[id]) return X[id]();
  if (C[id]) return C[id].exports;
  var m = {exports: {}}; C[id] = m;
  M[id](function(r){ return load(res(id, r)); }, m, m.exports);
  return m.exports;
}
%(entry)s
})();
"""

# The page needs React, ReactDOM and Plotly as globals; load them from data-base/vendor/ unless the host already has
# them (works as a classic script and as <script type="module">, which the website's embed uses).
BOOT = r"""
var host = document.getElementById("mro-terminal");
var base = (host && host.getAttribute("data-base")) || "./";
function need(present, file) {
  if (present) return Promise.resolve();
  return new Promise(function(ok, fail) {
    var s = document.createElement("script");
    s.src = base + "vendor/" + file + "?v=__V__";
    s.onload = function(){ ok(); };
    s.onerror = function(){ fail(new Error("could not load " + file)); };
    document.head.appendChild(s);
  });
}
Promise.all([
  need(window.React, "react.production.min.js").then(function(){ return need(window.ReactDOM, "react-dom.production.min.js"); }),
  need(window.Plotly, "plotly-cartesian.min.js")
]).then(function(){ load("src/main"); }, function(e){
  if (host) { host.textContent = ""; var p = document.createElement("p"); p.className = "loading";
    p.textContent = "Could not load the terminal (" + e.message + ")."; host.appendChild(p); }
});
"""


def bundle(ts: TS, sources: dict, entry: str) -> str:
    mods = []
    for path, text in sources.items():
        if path.endswith(".d.ts"):
            continue
        mid = re.sub(r"\.(tsx?|ts)$", "", path.lstrip("/"))
        mid = mid[len("web/"):] if mid.startswith("web/") else mid
        code = ts.transpile(path, text)
        mods.append(f'{json.dumps(mid)}: function(require, module, exports){{\n{code}\n}}')
    return LOADER % {"modules": "{\n" + ",\n".join(mods) + "\n}", "entry": entry}


def run_tests(ts: TS, srcs: dict) -> None:
    from py_mini_racer import MiniRacer
    tests = collect_sources([WEB / "tests"])
    for k, v in tests.items():
        ts.put(k, v)
    diags = ts.typecheck([k for k in {**srcs, **tests} if k.endswith((".ts", ".tsx"))])
    if diags:
        print("\n".join(diags[:40]))
        raise SystemExit("test type check failed")
    golden = (WEB / "tests" / "golden.json").read_text(encoding="utf-8")
    ids = [re.sub(r"\.(tsx?)$", "", k.lstrip("/"))[len("web/"):] for k in tests if not k.endswith(".d.ts")]
    code = bundle(ts, {**srcs, **tests}, "\n".join(f"load({json.dumps(i)});" for i in ids))
    ctx = MiniRacer()
    ctx.eval("var window = {}; var __RESULTS = []; var __GOLDEN = " + golden + ";")
    ctx.eval(code)
    res = json.loads(ctx.eval("JSON.stringify(__RESULTS)"))
    bad = [r for r in res if not r["ok"]]
    for r in res:
        print(("PASS " if r["ok"] else "FAIL ") + r["name"] + ("" if r["ok"] else "  " + r.get("detail", "")))
    print(f"{len(res) - len(bad)}/{len(res)} parity checks passed")
    if bad or not res:
        raise SystemExit(1)


def build(out: Path, skip_typecheck: bool = False, test: bool = False) -> dict:
    t0 = time.time()
    ts = TS()
    srcs = collect_sources([WEB / "src"])
    for k, v in srcs.items():
        ts.put(k, v)
    if not skip_typecheck:
        roots = [k for k in srcs if k.endswith((".ts", ".tsx"))]
        diags = ts.typecheck(roots)
        if diags:
            print("\n".join(diags[:60]))
            raise SystemExit(f"type check failed: {len(diags)} problem(s)")
        print(f"type check passed ({len(roots)} files, {time.time() - t0:.1f}s)")
    if test:
        run_tests(ts, srcs)
    app = bundle(ts, srcs, BOOT)
    css = (WEB / "src" / "terminal.css").read_text(encoding="utf-8")
    stamp = hashlib.sha256((app + css).encode()).hexdigest()[:10]
    app = app.replace("__V__", stamp)
    if out.exists():
        shutil.rmtree(out)
    (out / "vendor").mkdir(parents=True)
    (out / "js").mkdir()
    for name, rel in UMD.items():
        shutil.copy2(fetch(name, VENDOR[name]) / rel, out / "vendor" / Path(rel).name)
    (out / "js" / "app.js").write_text(app, encoding="utf-8", newline="\n")
    (out / "terminal.css").write_text(css, encoding="utf-8", newline="\n")
    html = (WEB / "index.html").read_text(encoding="utf-8").replace("__V__", stamp)
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")
    data = WEB / "data"
    if data.exists():
        shutil.copytree(data, out / "data")
    print(f"built {out} in {time.time() - t0:.1f}s (app.js {len(app) / 1024:.0f} KB, stamp {stamp})")
    return {"out": str(out), "stamp": stamp, "app_bytes": len(app)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WEB / "dist"))
    ap.add_argument("--skip-typecheck", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args(argv)
    build(Path(a.out), a.skip_typecheck, a.test)


if __name__ == "__main__":
    main()
