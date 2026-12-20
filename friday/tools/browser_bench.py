"""Real browser benchmark. A fresh, temporary browser profile (no logins, no history) opens a local test website;
a local server records what Friday actually did, so results are checked server-side.
Optional --online adds a public-site task (Wikipedia) checked through the browser's debugging port.
Screenshots of display 1 go to Gemini while it runs; don't touch the mouse."""
import argparse, json, os, subprocess, sys, tempfile, threading, time, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from friday import config, winutil
winutil.set_dpi_aware()
from friday.agent import Agent
from friday.executor import Executor
from friday.inputs import InputDriver

LOG = []          # (method, path, query/form dict)

def page(title, body):
    return f"""<!doctype html><html><head><meta charset=utf-8><title>Friday Test - {title}</title>
<style>body{{font:20px Segoe UI,Arial;margin:0;color:#111}}nav{{background:#1d3557;padding:16px 40px}}nav a{{color:#fff;margin-right:28px;text-decoration:none;font-weight:600}}
main{{padding:30px 40px;max-width:900px}}input,select,textarea,button{{font:inherit;padding:8px 12px;margin:6px 0}}button{{background:#2563eb;color:#fff;border:0;border-radius:6px;cursor:pointer}}
.plan{{border:1px solid #bbb;border-radius:8px;padding:14px 20px;margin:12px 0}}label{{display:block;margin-top:12px}}</style></head><body>
<nav><a href="/">Home</a><a href="/pricing">Pricing</a><a href="/contact">Contact</a><a href="/long">Docs</a></nav><main>{body}</main></body></html>""".encode()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, b, code=200):
        self.send_response(code); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        if u.path == "/favicon.ico": return self._send(b"", 404)
        LOG.append(("GET", u.path, q))
        if u.path == "/": return self._send(page("Home", '<h1>Welcome to Shop Demo</h1><form action="/search"><input name="q" placeholder="Search products" size="30"> <button>Search</button></form><p>Browse our plans on the Pricing page.</p>'))
        if u.path == "/pricing": return self._send(page("Pricing", '<h1>Pricing</h1><div class="plan"><b>Basic</b> - $9 per month</div><div class="plan"><b>Pro</b> - $29 per month</div><div class="plan"><b>Team</b> - $79 per month</div>'))
        if u.path == "/search": return self._send(page("Results for " + q.get("q", ""), f"<h1>Results for {q.get('q','')}</h1><p>3 products found.</p>"))
        if u.path == "/contact": return self._send(page("Contact", '<h1>Contact us</h1><form method="post" action="/contact"><label>Name <input name="name"></label><label>Email <input name="email" type="email"></label><label>City <select name="city"><option value="">Choose a city</option><option>Mumbai</option><option>Chennai</option><option>Delhi</option></select></label><label><input type="checkbox" name="newsletter" value="yes"> Subscribe to newsletter</label><label>Message<br><textarea name="message" rows="4" cols="40"></textarea></label><button type="submit">Send message</button></form>'))
        if u.path == "/long": return self._send(page("Docs", "<h1>Documentation</h1>" + "".join(f"<p>Section {i}. Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor.</p>" for i in range(1, 36)) + '<p><a href="/more"><button>Load more</button></a></p>'))
        if u.path == "/more": return self._send(page("More", "<h1>More articles loaded</h1>"))
        self._send(page("Not found", "<h1>404</h1>"), 404)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); f = {k: v[0] for k, v in urllib.parse.parse_qs(self.rfile.read(n).decode()).items()}
        LOG.append(("POST", urllib.parse.urlparse(self.path).path, f)); self._send(page("Thanks", "<h1>Thanks, message received.</h1>"))

def find_browser():
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if os.path.exists(p): return p
    raise SystemExit("No Edge or Chrome found")

def kill_profile(prof):
    """Stop every browser process that uses OUR temporary profile (the launcher PID alone is not enough: Edge hands off
    to other processes). Matching on the profile folder means the user's own browser is never touched."""
    marker = os.path.basename(prof).replace("'", "")
    ps = ("for($i=0;$i -lt 4;$i++){Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'msedge|chrome' -and $_.CommandLine -like '*%s*' } "
          "| ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; Start-Sleep -Milliseconds 700}" % marker)
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True)

def cdp_tabs(port):
    try:
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2))
    except Exception:
        return []

def got(method, path, **conds):
    return any(m == method and p == path and all(f.get(k) == v if not callable(v) else v(f.get(k, "")) for k, v in conds.items()) for m, p, f in LOG)

def tasks(base, port):
    wiki = lambda: any("Alan_Turing" in t.get("url", "") for t in cdp_tabs(port) if t.get("type") == "page")
    return [
        ("open url + click link", f"Open {base}/ in the browser and click the Pricing link.", lambda ev: got("GET", "/pricing"), False),
        ("site search",           f"Go to {base}/ and search for 'laptop stand' using the search box.", lambda ev: got("GET", "/search", q="laptop stand"), False),
        ("form + submit",         f"Open {base}/contact, fill the name Asha, email asha@example.com and message 'Hello team', then send it.",
                                  lambda ev: got("POST", "/contact", name="Asha", email="asha@example.com", message=lambda m: "Hello team" in m), True),
        ("dropdown + checkbox",   f"On {base}/contact choose Chennai as the city, tick the newsletter checkbox and send the form.",
                                  lambda ev: got("POST", "/contact", city="Chennai", newsletter="yes"), True),
        ("scroll + button",       f"Open {base}/long, scroll to the bottom and click Load more.", lambda ev: got("GET", "/more"), False),
        ("read the page",         f"Open {base}/pricing and tell me the monthly price of the Pro plan.", lambda ev: "29" in ev.get("final_text", ""), False),
        ("public site (online)",  "Open wikipedia.org and search for Alan Turing.", lambda ev: wiki(), False),
    ]

def run_one(label, text, check, needs_approval, base, port, browser, allow_approvals, online_ok):
    LOG.clear()
    if cdp_tabs(port):
        raise SystemExit(f"Port {port} is still held by an old test browser; close it first.")
    prof = tempfile.mkdtemp(prefix="friday-browser-")
    proc = subprocess.Popen([browser, f"--user-data-dir={prof}", f"--remote-debugging-port={port}", "--remote-allow-origins=*", "--no-first-run",
                             "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--start-maximized", "--new-window", "about:blank"])
    ev = {"final_text": "", "phases": [], "approvals": []}
    a = None
    try:
        for _ in range(60):
            time.sleep(0.25)
            if any(t.get("type") == "page" for t in cdp_tabs(port)): break
        time.sleep(1.5)
        s = config.Settings.load(); s.log_level = "off"; s.persistent = False; s.max_steps = 16
        t0 = time.time()
        a = Agent(s, Executor(InputDriver()))
        a.on_phase = lambda k, t: (ev["phases"].append((round(time.time() - t0, 1), k, t[:90])), ev.update(final_text=t) if k in ("finished", "said") else None)
        a.on_caption = lambda t: ev.update(final_text=ev["final_text"] + t)
        def approve(text, ms):
            fg = winutil.foreground()
            ok = allow_approvals and fg is not None and ("Friday Test" in (fg.title or "") or "Wikipedia" in (fg.title or "")) and fg.exe in ("msedge", "chrome")
            ev["approvals"].append((text[:50], ok)); a.resolve_approval(ok)
        a.on_request_approval = approve
        a.start(text)
        end = time.time() + 90
        while time.time() < end and not any(p[1] in ("finished", "failed") for p in ev["phases"]): time.sleep(0.3)
        time.sleep(1.5)
        secs = round(time.time() - t0, 1)
        ok = bool(check(ev))
        ev["tabs"] = [(t.get("title", "")[:50], t.get("url", "")[:90]) for t in cdp_tabs(port) if t.get("type") == "page"]
        return ok, secs, ev
    finally:
        if a:
            try: a.stop()
            except Exception: pass
        kill_profile(prof)
        time.sleep(0.5)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tasks", nargs="*", type=int); ap.add_argument("--online", action="store_true")
    ap.add_argument("--approve-test-actions", action="store_true"); ap.add_argument("--output")
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"; port = 9333
    browser = find_browser()
    all_tasks = tasks(base, port)
    pick = args.tasks or [i + 1 for i, t in enumerate(all_tasks) if args.online or "(online)" not in t[0]]
    print("Browser:", os.path.basename(browser), "| fresh temporary profile | test site", base)
    print("Screenshots of display 1 are sent to Gemini; do not touch the mouse.")
    rows = []
    for n in pick:
        label, text, check, needs = all_tasks[n - 1]
        ok, secs, ev = run_one(label, text, check, needs, base, port, browser, args.approve_test_actions, args.online)
        rows.append({"label": label, "passed": ok, "seconds": secs, "approvals": ev["approvals"], "events": ev["phases"][-6:], "server_log": [list(x) for x in LOG][:12], "answer": ev["final_text"][-200:]})
        print(f"{'PASS' if ok else 'FAIL'} {label}: {secs}s approvals={len(ev['approvals'])}")
        if not ok: print("    events:", ev["phases"][-4:], "\n    server saw:", LOG[:6], "\n    tabs:", ev.get("tabs"), "\n    said:", ev["final_text"][-150:])
    print(f"\nVerified passes: {sum(r['passed'] for r in rows)}/{len(rows)}; mean time {sum(r['seconds'] for r in rows)/len(rows):.1f}s")
    if args.output: json.dump(rows, open(args.output, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
