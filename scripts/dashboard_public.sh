#!/bin/bash
# Public access to the dashboard through a Cloudflare Tunnel, behind one password.
# On this Mac http://localhost:8765 stays open without a password. From outside, the tunnel reaches a small
# password gate (127.0.0.1:8770) that forwards to the dashboard. Only a salted hash of the password is stored
# (dashboard/.auth, not in git).
#   scripts/dashboard_public.sh password     set or change the password (asks twice, shows nothing)
#   scripts/dashboard_public.sh setup        once: Cloudflare login (browser), create the tunnel, point the domain at it
#   scripts/dashboard_public.sh start        start the password gate and the tunnel in the background
#   scripts/dashboard_public.sh stop         stop both
#   scripts/dashboard_public.sh status
set -eu
cd "$(dirname "$0")/.."
DOMAIN=${DASH_DOMAIN:-dashboard-1.prefrontalpenguin.com}
TUNNEL=${DASH_TUNNEL:-sqattn-dashboard}
GATE_PORT=8770
AUTH=dashboard/.auth
PIDS=dashboard/.public_pids

case "${1:-status}" in
password)
  python3 - "$AUTH" <<'PY'
import getpass, hashlib, json, os, sys
a = getpass.getpass("새 비밀번호: ")
b = getpass.getpass("한 번 더: ")
if a != b or len(a) < 8:
    sys.exit("두 입력이 다르거나 8자보다 짧습니다. 다시 실행해 주세요.")
salt = os.urandom(16)
h = hashlib.pbkdf2_hmac("sha256", a.encode(), salt, 200_000)
with open(sys.argv[1], "w") as f:
    json.dump(dict(salt=salt.hex(), hash=h.hex(), iters=200_000), f)
os.chmod(sys.argv[1], 0o600)
print("비밀번호를 저장했습니다. (해시만 저장됩니다)")
PY
  ;;
setup)
  command -v cloudflared >/dev/null || { echo "cloudflared가 없습니다: brew install cloudflared"; exit 1; }
  [ -f "$HOME/.cloudflared/cert.pem" ] || cloudflared tunnel login          # opens the Cloudflare page in the browser
  cloudflared tunnel list 2>/dev/null | grep -q " $TUNNEL " || cloudflared tunnel create "$TUNNEL"
  cloudflared tunnel route dns "$TUNNEL" "$DOMAIN" || echo "(DNS 기록이 이미 있으면 그대로 둡니다)"
  echo "준비 끝: scripts/dashboard_public.sh start"
  ;;
start)
  [ -f "$AUTH" ] || { echo "먼저 비밀번호를 정해 주세요: scripts/dashboard_public.sh password"; exit 1; }
  "$0" stop >/dev/null 2>&1 || true
  nohup python3 - "$AUTH" "$GATE_PORT" > dashboard/public_gate.log 2>&1 <<'PY' &
import base64, hashlib, hmac, json, sys, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
AUTH = json.load(open(sys.argv[1])); PORT = int(sys.argv[2]); UP = "http://127.0.0.1:8765"
OK = set()                                                    # headers already checked (the page polls every few seconds)

def allowed(header):
    if not header or not header.startswith("Basic "):
        return False
    key = hashlib.sha256(header.encode()).hexdigest()
    if key in OK:
        return True
    try:
        pw = base64.b64decode(header[6:]).decode().split(":", 1)[1]
    except Exception:
        return False
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(AUTH["salt"]), AUTH["iters"]).hex()
    if hmac.compare_digest(h, AUTH["hash"]):
        OK.add(key)
        return True
    time.sleep(1.0)                                            # slow down guessing
    return False

class Gate(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_HEAD(self):
        self.do_GET()
    def do_GET(self):
        if not allowed(self.headers.get("Authorization")):
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Square Attention dashboard"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        try:
            req = urllib.request.Request(UP + self.path, method=self.command)
            with urllib.request.urlopen(req, timeout=30) as r:
                body = b"" if self.command == "HEAD" else r.read()
                self.send_response(r.status)
                for k in ("Content-Type", "Last-Modified", "ETag", "Cache-Control"):
                    if r.headers.get(k):
                        self.send_header(k, r.headers[k])
                self.send_header("Content-Length", r.headers.get("Content-Length") if self.command == "HEAD" else str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        except urllib.error.HTTPError as e:
            self.send_response(e.code); self.send_header("Content-Length", "0"); self.end_headers()
        except Exception:
            self.send_response(502); self.send_header("Content-Length", "0"); self.end_headers()

ThreadingHTTPServer(("127.0.0.1", PORT), Gate).serve_forever()
PY
  echo $! > "$PIDS"
  nohup cloudflared tunnel run --url "http://127.0.0.1:$GATE_PORT" "$TUNNEL" > dashboard/public_tunnel.log 2>&1 < /dev/null &
  echo $! >> "$PIDS"
  echo "https://$DOMAIN (비밀번호 필요) · 이 Mac에서는 http://localhost:8765 (비밀번호 없음)"
  ;;
stop)
  [ -f "$PIDS" ] && kill $(cat "$PIDS") 2>/dev/null || true
  rm -f "$PIDS"
  ;;
status)
  if [ -f "$PIDS" ] && kill -0 $(head -1 "$PIDS") 2>/dev/null; then echo "공개 중: https://$DOMAIN"; else echo "공개 안 함"; fi
  ;;
esac
