"""Local pair-labelling page for private bursts (photos never leave the laptop; served on 127.0.0.1 only).

    python scripts/label_pairs.py --bursts %USERPROFILE%/keepr_private/extracted_bursts.json \
        --out %USERPROFILE%/keepr_private/pair_labels.csv
    then open http://127.0.0.1:8765  — keys: A / left arrow = left better, L / right arrow = right better,
    T or space = tie (both fine), S = skip (not the same moment / can't tell), U = undo.

Pairs come from scripts/group_bursts.py-style grouping (JSON {"free": [[path, ...], ...]}). Every pair of
shots inside a burst is offered (bursts are small), in a fixed random order, sides randomised.
Labels append to the CSV, so you can stop and resume any time.
"""
import argparse, csv, io, json, random, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from PIL import Image, ImageOps

PAGE = """<!doctype html><meta charset=utf-8><title>Keepr pair labels</title>
<style>body{margin:0;background:#111;color:#ddd;font:15px system-ui}#top{padding:8px 14px}
#imgs{display:flex;gap:8px;height:calc(100vh - 80px);padding:0 8px}#imgs div{flex:1;display:flex;flex-direction:column;align-items:center}
img{max-width:100%;max-height:100%;object-fit:contain}b{color:#f90}</style>
<div id=top>Which shot would you keep? <b>A/&larr;</b> left &nbsp; <b>L/&rarr;</b> right &nbsp; <b>T/space</b> tie (both fine)
&nbsp; <b>S</b> skip &nbsp; <b>U</b> undo &nbsp;&nbsp; <span id=st></span></div>
<div id=imgs><div><img id=a></div><div><img id=b></div></div>
<script>
let cur=null;
async function next(){const r=await (await fetch('/next')).json();cur=r;
 if(r.done){document.getElementById('st').textContent='All done: '+r.n+' labelled. You can close this tab.';return}
 a.src='/img?p='+encodeURIComponent(r.left);b.src='/img?p='+encodeURIComponent(r.right);
 st.textContent=r.n+' labelled, '+r.left_todo+' to go';}
async function send(v){if(!cur||cur.done)return;await fetch('/label?id='+cur.id+'&v='+v);next();}
document.onkeydown=e=>{const k=e.key.toLowerCase();
 if(k=='a'||k=='arrowleft')send('L');else if(k=='l'||k=='arrowright')send('R');
 else if(k=='t'||k==' ')send('T');else if(k=='s')send('S');else if(k=='u')fetch('/undo').then(next);e.preventDefault&&k==' '&&e.preventDefault();};
next();
</script>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bursts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8765); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    bursts = json.load(open(a.bursts))["free"]
    rng = random.Random(a.seed)
    pairs = []
    for bi, g in enumerate(bursts):
        for x, y in combinations(g, 2):
            pairs.append((bi, *((x, y) if rng.random() < 0.5 else (y, x))))
    rng.shuffle(pairs)
    out = Path(a.out); lock = threading.Lock()
    done = {}
    if out.exists():
        for r in csv.DictReader(open(out, newline="")):
            done[(r["left"], r["right"])] = r["label"]
    allowed = {p for g in bursts for p in g}
    cache = {}

    def todo():
        return [i for i, (_, l, r) in enumerate(pairs) if (l, r) not in done]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, body, ctype):
            self.send_response(200); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                return self.send(PAGE.encode(), "text/html")
            if u.path == "/img":
                p = q.get("p")
                if p not in allowed:
                    self.send_response(404); self.end_headers(); return
                if p not in cache:
                    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); im.thumbnail((1600, 1600))
                    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90); cache[p] = buf.getvalue()
                    if len(cache) > 40:
                        cache.pop(next(iter(cache)))
                return self.send(cache[p], "image/jpeg")
            with lock:
                if u.path == "/label":
                    i = int(q["id"]); b, l, r = pairs[i]
                    new = not out.exists()
                    with open(out, "a", newline="") as f:
                        w = csv.writer(f)
                        if new:
                            w.writerow(["burst", "left", "right", "label"])
                        w.writerow([b, l, r, q["v"]])
                    done[(l, r)] = q["v"]
                elif u.path == "/undo" and done:
                    rows = list(csv.reader(open(out, newline="")))
                    if len(rows) > 1:
                        last = rows.pop(); done.pop((last[1], last[2]), None)
                        with open(out, "w", newline="") as f:
                            csv.writer(f).writerows(rows)
                t = todo()
                if u.path in ("/next", "/label", "/undo"):
                    if not t:
                        return self.send(json.dumps({"done": True, "n": len(done)}).encode(), "application/json")
                    i = t[0]; _, l, r = pairs[i]
                    return self.send(json.dumps({"id": i, "left": l, "right": r, "n": len(done),
                                                 "left_todo": len(t)}).encode(), "application/json")
            self.send(b"ok", "text/plain")

    print(f"{len(bursts)} bursts, {len(pairs)} pairs, {len(done)} already labelled -> http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
