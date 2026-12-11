import json
import re

from flask import Flask, jsonify, request

app = Flask(__name__)

# ---- Moore machine M = (Q, Sigma, Delta, delta, lambda, q0) -------------------------------
# index = state number -> (name, lambda(q) as Delta subset, JFLAP output string)
Q = [("Idle", [], "O"), ("Fill", ["inlet"], "I"), ("Wash", ["motor"], "M"),
     ("Wash-Drain", ["drain"], "D"), ("Rinse", ["inlet", "motor"], "I-M"),
     ("Rinse-Drain", ["drain"], "D"), ("Spin", ["drain", "motor"], "D-M"),
     ("Done", ["beep"], "B"), ("Paused", [], "F"), ("Wait-Fill", ["inlet", "alarm"], "I-A"),
     ("Wait-Rinse", ["inlet", "alarm"], "A-I-M-O"), ("Overtime-Fill", [], "O"),
     ("Overtime-Rinse", [], "O")]

# ===== Sigma: input alphabet =====
SIGMA = {"start": "s", "water_full": "w", "timer_done": "d", "drained": "g", "no_water": "n",
         "water_back": "f", "wait_timeout": "t", "lid_open": "o", "lid_close": "c", "stop": "x"}

# reverse lookup (JFLAP letter -> paper name)
J2P = {v: k for k, v in SIGMA.items()}

# ===== delta: transition function {(state, input): next state} =====
# A (state, input) pair that is NOT listed is an undefined transition (the empty cells of Table 4).
D = {(0, "start"): 1, (1, "water_full"): 2, (1, "no_water"): 9, (9, "water_back"): 1,
     (9, "wait_timeout"): 11, (11, "start"): 9, (2, "timer_done"): 3, (3, "drained"): 4,
     (4, "timer_done"): 5, (4, "no_water"): 10, (10, "water_back"): 4,
     (10, "wait_timeout"): 12, (12, "start"): 10, (5, "drained"): 6, (6, "timer_done"): 7,
     (6, "lid_open"): 8, (8, "lid_close"): 6}
for i in range(1, 13):          # universal stop: q1..q12 -> q0 (undefined in q0)
    D[(i, "stop")] = 0

# ===== data sent to the browser so it can draw the diagram (states, alphabet, edges) =====
SPEC = {"Q": [list(s) for s in Q], "S": SIGMA,
        "E": [[a, s, b] for (a, s), b in D.items() if s != "stop"]}


# ==========================================================
# parse(): turns the typed text into a clean list of input symbols
# accepts 'start', 's' or 'swd'; unknown words are tagged with '?'
# ==========================================================
def parse(text):
    """Accept paper names (start) and JFLAP letters (s), comma/space separated, or 'swd'."""
    out = []
    for t in re.split(r"[,\s]+", text.strip().lower()):
        if not t:
            continue
        if t in SIGMA:
            out.append(t)
        elif t in J2P:
            out.append(J2P[t])
        elif all(c in J2P for c in t):
            out += [J2P[c] for c in t]
        else:
            out.append("?" + t)
    return out


# ==========================================================
# run(): the Moore machine itself. Starts at q0, applies delta to each symbol,
# records a trace, then decides SUCCESS or FAIL (paper mode or JFLAP strict mode)
# ==========================================================
def run(seq, strict):
    def step(i, q, trace, bad, first):
        # Base case: reached the end of the input sequence
        if i > len(seq):
            return q, trace, bad, first

        a = seq[i - 1]
        sym = a.lstrip("?")

        # Explicit if-elif-else transition table (replaces D.get((q, a)))
        if q == 0 and a == "start":
            n = 1
        elif q == 1 and a == "water_full":
            n = 2
        elif q == 1 and a == "no_water":
            n = 9
        elif q == 2 and a == "timer_done":
            n = 3
        elif q == 3 and a == "drained":
            n = 4
        elif q == 4 and a == "timer_done":
            n = 5
        elif q == 4 and a == "no_water":
            n = 10
        elif q == 5 and a == "drained":
            n = 6
        elif q == 6 and a == "timer_done":
            n = 7
        elif q == 6 and a == "lid_open":
            n = 8
        elif q == 8 and a == "lid_close":
            n = 6
        elif q == 9 and a == "water_back":
            n = 1
        elif q == 9 and a == "wait_timeout":
            n = 11
        elif q == 10 and a == "water_back":
            n = 4
        elif q == 10 and a == "wait_timeout":
            n = 12
        elif q == 11 and a == "start":
            n = 9
        elif q == 12 and a == "start":
            n = 10
        elif (1 <= q <= 12) and a == "stop":  # Universal stop: q1..q12 -> q0
            n = 0
        else:
            n = None

        # Determine next state for trace
        if n is None:
            to_state = q
            is_ok = False
        else:
            to_state = n
            is_ok = True

        trace.append({
            "i": i,
            "sym": sym,
            "from": q,
            "to": to_state,
            "ok": is_ok
        })

        # Advance to next symbol or reject if strict
        if n is None:
            bad += 1
            if first is None:
                first = (i, sym, q)

            if strict:  # JFLAP: no transition -> string rejected
                return q, trace, bad, first
            else:
                return step(i + 1, q, trace, bad, first)
        else:
            return step(i + 1, n, trace, bad, first)

    # Start execution from symbol 1 at state q0
    q, trace, bad, first = step(1, 0, [], 0, None)

    name = f"q{q} {Q[q][0]}"
    good_end = q == 7 or (q == 0 and bool(seq) and seq[-1] == "stop")
    ok = bool(seq) and not bad and good_end
    if not seq:
        why = "No input. Type or add at least one signal."
    elif bad and strict:
        why = f"JFLAP rejects the string: no transition from q{first[2]} on '{first[1]}' (step {first[0]})."
    elif bad:
        why = (f"{bad} input(s) had no defined transition (first: '{first[1]}' in q{first[2]}, step {first[0]}). "
               "The machine ignored them and held its state, δ(q,a) = q, but the string is flagged invalid.")
    elif not good_end:
        why = f"All transitions were defined, but the run stopped in {name}, which is not a completion state (q7 Done, or q0 Idle after stop)."
    else:
        why = f"Every transition was defined and the run ended safely in {name}."
    return {"trace": trace, "final": q, "ok": ok, "why": why}




# ===========================================================================================================================================================================================









# ==========================================================
# index(): serves the web page (inserts the machine data into the HTML)
# ==========================================================
@app.route("/")
def index():
    return PAGE.replace("__SPEC__", json.dumps(SPEC))


# ==========================================================
# api_run(): the browser posts the input string here; we reply with the trace and verdict
# ==========================================================
@app.route("/api/run", methods=["POST"])
def api_run():
    d = request.get_json(force=True)
    return jsonify(run(parse(d.get("seq", "")), bool(d.get("strict"))))


# ==========================================================
# FRONT END: one page = HTML (structure) + CSS (styling) + JavaScript (behavior)
# comments inside it use <!-- --> for HTML, /* */ for CSS and // for JS
# ==========================================================
PAGE = r"""<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Moore Machine Washing Simulator</title>
<style>
/* ===== 1. GLOBAL: reset, color variables (light/dark themes), base elements ===== */
*{box-sizing:border-box}
:root{--bg:#f4f5fb;--pn:#fff;--tx:#1e1b4b;--mu:#64748b;--ac:#4f46e5;--ac2:#4338ca;--bd:#d8dbef;--ok:#16a34a;--no:#dc2626}
[data-theme=dark]{--bg:#0f172a;--pn:#1e293b;--tx:#f1f5f9;--mu:#94a3b8;--ac:#f97316;--ac2:#ea580c;--bd:#334155}
body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.5 system-ui,sans-serif;transition:background .3s}
[hidden]{display:none!important}
button,select,textarea{font:inherit;color:inherit}
button,select{cursor:pointer;border:1px solid var(--bd);background:var(--pn);padding:6px 12px;border-radius:8px}
button:hover{border-color:var(--ac)}button small{color:var(--mu)}
button.pr{background:var(--ac);border-color:var(--ac2);color:#fff;font-weight:600}
:focus-visible{outline:3px solid var(--ac);outline-offset:2px}

/* ===== 2. COVER PAGE: layout, logo/text, drum button, floating bubbles ===== */
#cover{position:fixed;inset:0;z-index:50;display:grid;align-content:center;grid-template-columns:1.1fr .9fr;align-items:center;gap:32px;padding:56px 6vw 40px;overflow-x:hidden;overflow-y:auto;background:radial-gradient(circle at 72% 50%,color-mix(in srgb,var(--ac) 26%,transparent),var(--bg) 62%),var(--bg)}
@media(max-width:900px){#cover{grid-template-columns:1fr;text-align:center;justify-items:center}#cover .cl{align-items:center}}
#cover .cl{display:flex;flex-direction:column;gap:8px;align-items:flex-start;max-width:640px;position:relative;z-index:1}
#cover .cr{display:flex;flex-direction:column;align-items:center;gap:14px;position:relative;z-index:1}
#cover .in{font:16px/1.55 Georgia,serif}#cover h1{font:700 clamp(1.5rem,3vw,2.4rem)/1.2 Georgia,serif;margin:14px 0}
#cover .pb{font:16px/1.7 Georgia,serif}#cover .pb b{display:block}
#cover img{object-fit:contain}
#th2{position:absolute;top:16px;right:16px;z-index:2}
#power{background:none;border:0;padding:0;border-radius:50%}
#drum{will-change:transform;width:min(400px,70vw);overflow:visible;filter:drop-shadow(0 24px 30px color-mix(in srgb,var(--ac) 40%,transparent))}

/* --- cover drum animations: spin, waves, bubbles, pulse ring --- */
.dm{transform-origin:120px 120px;animation:sp 8s linear infinite}#power:hover .dm{animation-duration:2s}
.wv{animation:wv 3s ease-in-out infinite alternate}
.bu{animation:bu 3s ease-in infinite}
.rg0{transform-origin:120px 120px;animation:pr 2.4s ease-out infinite}
.bb{position:absolute;bottom:-40px;border-radius:50%;border:2px solid color-mix(in srgb,var(--ac) 55%,transparent);background:color-mix(in srgb,var(--ac) 8%,transparent);animation:rise linear infinite;pointer-events:none}

/* --- launch transition: .go zooms into the glass, .out fades the cover away --- */
.go .tx,.go #th2{opacity:0;transition:opacity .5s}
.go #drum{animation:zm 1.5s cubic-bezier(.55,0,.8,.4) forwards;filter:none}.go .dm{animation:sp 1.2s linear infinite}.go .rg0,.go .bb{display:none}#cover.out{opacity:0;transition:opacity .5s ease;pointer-events:none}

/* --- cover keyframes --- */
@keyframes wv{from{transform:translateX(-40px)}to{transform:translateX(0)}}
@keyframes bu{0%{transform:translateY(0);opacity:0}20%{opacity:.9}100%{transform:translateY(-60px);opacity:0}}
@keyframes pr{from{transform:scale(1);opacity:.6}to{transform:scale(1.16);opacity:0}}
@keyframes rise{from{transform:translateY(0);opacity:.7}to{transform:translateY(-115vh);opacity:0}}
@keyframes zm{to{transform:scale(var(--zs,14))}}

/* ===== 3. SIMULATOR LAYOUT: header, 50/50 grid, panels ===== */
header{display:flex;gap:12px;align-items:center;justify-content:space-between;padding:10px 16px;background:var(--pn);border-bottom:2px solid var(--ac)}
main{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:16px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.pn{background:var(--pn);border:1px solid var(--bd);border-radius:14px;padding:12px}
#info{text-align:center;margin-top:6px}

/* ===== 4. STATE DIAGRAM (JFLAP-style SVG graph): edges, nodes, highlight ===== */
.gr{--hl:var(--ac);min-width:640px;width:100%;height:auto}
.ed{fill:none;stroke:var(--mu);stroke-width:1.6}
.lb{font-size:12.5px;text-anchor:middle;fill:var(--tx);paint-order:stroke;stroke:var(--pn);stroke-width:4px}
.nd rect{fill:var(--pn);stroke:var(--mu);stroke-width:1.6;transition:.3s}
.nd.act rect{stroke:var(--hl);stroke-width:4;filter:drop-shadow(0 0 8px var(--hl))}
.t1{font:700 12.5px system-ui;text-anchor:middle;fill:var(--tx)}.t2{font:11px system-ui;text-anchor:middle;fill:var(--mu)}
#hot{fill:none;stroke:var(--hl);stroke-width:4;stroke-dasharray:1000;animation:draw .7s forwards;marker-end:url(#ah)}
@keyframes draw{from{stroke-dashoffset:1000}to{stroke-dashoffset:0}}

/* ===== 5. CONTROLS: input box, button rows, result banner, trace log ===== */
textarea{width:100%;background:var(--bg);border:1px solid var(--bd);border-radius:8px;padding:8px;resize:vertical}
.row{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0;align-items:center}
#res{border-radius:10px;padding:10px 12px;border:1px solid var(--bd);color:var(--mu)}
#res.ok{color:var(--tx);border-color:var(--ok);background:color-mix(in srgb,var(--ok) 16%,transparent);animation:gl 1s 2}
#res.bad{color:var(--tx);border-color:var(--no);background:color-mix(in srgb,var(--no) 16%,transparent);animation:sh .5s,rg 1s 2}
#log{list-style:none;margin:8px 0 0;padding:0;max-height:200px;overflow:auto;font:13px/1.6 ui-monospace,monospace}
#log .bad{color:var(--no)}#log .ok{color:var(--tx)}

/* ===== 6. WASHING MACHINE ANIMATION (show() toggles these state classes from the output lambda(q)) ===== */
#mw{width:100%;max-width:520px;margin:auto;border-radius:18px}
#mw.ok{animation:gl 1s 2}#mw.bad{animation:sh .5s,rg 1s 2}
#mc{width:100%;height:auto;display:block}
#mc .stream,#mc .drip,#mc .dflow,#mc .vx,#mc .warn,#mc .bw,#mc .sl{opacity:0;transition:opacity .3s}
.i .stream,.dn .dflow{opacity:1!important;animation:fl .45s linear infinite}
.nw .drip{opacity:1!important}.nw .drip circle{animation:dp 1.1s linear infinite}
.wa .vx{opacity:1!important}.wa .vx ellipse{animation:vx 3s ease-in-out infinite alternate}
.sp .vx,.sp .sl{opacity:1!important}.sp .vx ellipse,.sp .sl{animation:vx .35s linear infinite}

/* --- output LEDs I M D A B, alarm bell, beep, lid --- */
.led{fill:#475569;transition:fill .3s}
.i .l-in,.nw .l-in{fill:#38bdf8}.wa .l-mo,.sp .l-mo{fill:#22c55e}.dn .l-dr{fill:#06b6d4}.al .l-al{fill:#ef4444}.be .l-be{fill:#facc15}
.al .bell{animation:bl .5s infinite}.al .bell *{fill:var(--no)}.al #disp{fill:#f87171}
.be .bw{opacity:1!important;animation:bl .6s infinite}
.lid{transform-origin:200px 146px;transition:transform .55s}.lo .lid{transform:scaleY(-.6)}.lo .warn{opacity:1!important}
.water{transform:translateY(calc((1 - var(--lv,0))*60px));transition:transform 2.4s ease}
.kn{transform-origin:92px 95px;transform:rotate(var(--kr,0deg));transition:transform .6s}

/* ===== 7. SHARED KEYFRAMES: spin, water flow, shake (red), glow (green) ===== */
@keyframes vx{to{stroke-dashoffset:-64}}
@keyframes sp{to{transform:rotate(360deg)}}@keyframes sw{from{transform:rotate(-35deg)}to{transform:rotate(35deg)}}
@keyframes fl{to{stroke-dashoffset:-36}}@keyframes bl{50%{opacity:.25}}
@keyframes dp{from{transform:translateY(0);opacity:1}to{transform:translateY(95px);opacity:0}}
@keyframes sh{20%,60%{transform:translateX(-7px)}40%,80%{transform:translateX(7px)}}
@keyframes gl{50%{box-shadow:0 0 24px var(--ok);filter:drop-shadow(0 0 16px var(--ok))}}
@keyframes rg{50%{box-shadow:0 0 24px var(--no);filter:drop-shadow(0 0 16px var(--no))}}

/* accessibility: tone animations down for users who ask for less motion */
@media(prefers-reduced-motion:reduce){*{animation-duration:.01s!important;transition-duration:.01s!important}}
</style></head><body>
<!-- ===== COVER PAGE: logo, title, members, clickable washing-machine drum ===== -->
<section id="cover"><button class="thb" id="th2">Dark mode</button>
<div class="cl tx"><img src="/static/pup-logo.png" alt="PUP seal" width="150" height="150" onerror="this.style.display='none'">
<div class="in">Republic of the Philippines<br><b>Polytechnic University of the Philippines</b><br>College of Computer and Information Sciences</div>
<h1>Automated Water-Supply and Safety Handling System for Washing Machines Using a Moore Machine</h1>
<div class="pb"><b>Presented by:</b>Cabutotan, Geneva Mae S.<br>Mirasol, Melbern M.<br>Navarro, Divino L.<br>Silva, Chelsey Claire V.</div></div>
<div class="cr"><button id="power" aria-label="Launch simulator"><svg id="drum" viewBox="0 0 240 240">
<defs><linearGradient id="dbd" x1="0" x2="1"><stop offset="0" stop-color="#f1f5f9"/><stop offset=".4" stop-color="#fff"/><stop offset="1" stop-color="#d3dae5"/></linearGradient>
<linearGradient id="dc" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff"/><stop offset=".45" stop-color="#b7c1cf"/><stop offset=".6" stop-color="#f1f5f9"/><stop offset="1" stop-color="#8b97a9"/></linearGradient>
<radialGradient id="dg" cx=".5" cy=".4" r=".7"><stop offset="0" stop-color="#334155"/><stop offset="1" stop-color="#020617"/></radialGradient>
<linearGradient id="dw" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7dd3fc"/><stop offset="1" stop-color="#0369a1"/></linearGradient>
<clipPath id="dcl"><circle cx="120" cy="120" r="80"/></clipPath></defs>
<circle class="rg0" cx="120" cy="120" r="112" fill="none" stroke="var(--ac)" stroke-width="3"/>
<rect x="6" y="6" width="228" height="228" rx="34" fill="url(#dbd)" stroke="#c0cad8" stroke-width="2"/>
<circle cx="206" cy="28" r="6" fill="var(--ac)" style="animation:bl 1.2s infinite"/>
<circle cx="120" cy="120" r="100" fill="url(#dc)" stroke="#9aa6b8" stroke-width="2"/><circle cx="120" cy="120" r="88" fill="#1e293b"/><circle cx="120" cy="120" r="80" fill="url(#dg)"/>
<g clip-path="url(#dcl)"><g class="dm"><rect x="112" y="40" width="16" height="36" rx="6" fill="#94a3b8"/><rect x="112" y="40" width="16" height="36" rx="6" fill="#94a3b8" transform="rotate(120 120 120)"/><rect x="112" y="40" width="16" height="36" rx="6" fill="#94a3b8" transform="rotate(240 120 120)"/>
<ellipse cx="86" cy="100" rx="22" ry="14" fill="var(--ac)" opacity=".9"/><ellipse cx="160" cy="132" rx="20" ry="13" fill="#f8fafc"/><ellipse cx="118" cy="162" rx="24" ry="12" fill="#fb7185"/></g>
<g class="wv"><path d="M20 128Q50 112 80 128T140 128T200 128T260 128V220H20Z" fill="url(#dw)" opacity=".78"/></g>
<g fill="#fff" opacity=".85"><circle class="bu" cx="96" cy="150" r="4"/><circle class="bu" cx="130" cy="160" r="3" style="animation-delay:.7s"/><circle class="bu" cx="152" cy="145" r="5" style="animation-delay:1.4s"/><circle class="bu" cx="110" cy="166" r="2.5" style="animation-delay:2s"/></g></g>
<path d="M52 92A74 74 0 0 1 112 46" fill="none" stroke="#fff" stroke-width="7" stroke-linecap="round" opacity=".55"/><ellipse cx="92" cy="76" rx="28" ry="12" fill="#fff" opacity=".12" transform="rotate(-35 92 76)"/>
</svg></button><div class="tx" style="color:var(--mu)">Click the drum to launch the simulator</div></div></section>
<!-- ===== SIMULATOR (hidden until the drum is clicked) ===== -->
<div id="app" hidden>
<!-- header: click the logo/title to return to the cover; button toggles the theme -->
<header><a id="home" href="#" title="Back to cover page" style="display:flex;align-items:center;gap:10px;color:inherit;text-decoration:none"><img src="/static/pup-logo.png" alt="" width="32" height="32" onerror="this.style.display='none'"><b>Washing machine Moore simulator</b></a><button class="thb" id="th">Dark mode</button></header>
<!-- two equal panels (50/50) -->
<main>
<!-- LEFT PANEL: animated washing machine drawn in SVG (state classes switch the animations) -->
<section class="pn"><div id="mw"><svg id="mc" viewBox="0 0 400 540">
<defs>
<linearGradient id="gb" x1="0" x2="1"><stop offset="0" stop-color="#eef2f7"/><stop offset=".35" stop-color="#fff"/><stop offset="1" stop-color="#d3dae5"/></linearGradient>
<linearGradient id="gc" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#dde4ee"/></linearGradient>
<radialGradient id="gt" cx=".5" cy=".3" r=".8"><stop offset="0" stop-color="#64748b"/><stop offset="1" stop-color="#1e293b"/></radialGradient>
<linearGradient id="gw" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7dd3fc"/><stop offset="1" stop-color="#0284c7"/></linearGradient>
<radialGradient id="gk" cx=".35" cy=".3"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#9aa6b8"/></radialGradient>
<clipPath id="cp"><ellipse cx="200" cy="176" rx="106" ry="27"/></clipPath>
<filter id="bl1"><feGaussianBlur stdDeviation="6"/></filter>
</defs>
<ellipse cx="200" cy="514" rx="165" ry="14" fill="#000" opacity=".25" filter="url(#bl1)"/>
<rect x="64" y="498" width="40" height="12" rx="3" fill="#64748b"/><rect x="296" y="498" width="40" height="12" rx="3" fill="#64748b"/>
<path d="M52 206H348Q362 206 362 222V486Q362 500 348 500H52Q38 500 38 486V222Q38 206 52 206Z" fill="url(#gb)" stroke="#c0cad8" stroke-width="2"/>
<rect x="72" y="240" width="256" height="200" rx="18" fill="none" stroke="#e2e8f0" stroke-width="4"/>
<rect x="49" y="216" width="12" height="270" rx="6" fill="#fff" opacity=".55"/>
<rect x="318" y="494" width="28" height="10" rx="3" fill="#94a3b8"/>
<line class="dflow" x1="332" y1="504" x2="332" y2="534" stroke="#38bdf8" stroke-width="6" stroke-dasharray="10 8"/>
<rect x="50" y="40" width="300" height="98" rx="18" fill="url(#gc)" stroke="#c0cad8" stroke-width="2"/>
<path d="M58 134H342L362 208H38Z" fill="url(#gc)" stroke="#c0cad8" stroke-width="2"/>
<rect x="140" y="58" width="120" height="44" rx="8" fill="#0b1220" stroke="#94a3b8" stroke-width="2"/>
<text id="disp" x="200" y="86" text-anchor="middle" font-size="13" font-weight="700" fill="#4ade80" font-family="ui-monospace,monospace">Idle</text>
<circle cx="92" cy="95" r="34" fill="none" stroke="#94a3b8" stroke-dasharray="2 6" stroke-width="3"/>
<g class="kn"><circle cx="92" cy="95" r="26" fill="url(#gk)" stroke="#94a3b8" stroke-width="2"/><line x1="92" y1="95" x2="92" y2="75" stroke="#334155" stroke-width="4" stroke-linecap="round"/></g>
<g font-size="9" font-weight="700" fill="#64748b" text-anchor="middle"><circle class="led l-in" cx="278" cy="70" r="5"/><circle class="led l-mo" cx="293" cy="70" r="5"/><circle class="led l-dr" cx="308" cy="70" r="5"/><circle class="led l-al" cx="323" cy="70" r="5"/><circle class="led l-be" cx="338" cy="70" r="5"/><text x="278" y="90">I</text><text x="293" y="90">M</text><text x="308" y="90">D</text><text x="323" y="90">A</text><text x="338" y="90">B</text></g>
<g class="bell" transform="translate(308 116) scale(1.2)"><path d="M-11,8Q-11,-10 0,-12Q11,-10 11,8Z" fill="#cbd5e1"/><circle cy="12" r="3.5" fill="#cbd5e1"/></g>
<ellipse cx="200" cy="176" rx="116" ry="32" fill="#cfd8e3" stroke="#aab4c3" stroke-width="3"/>
<ellipse cx="200" cy="176" rx="106" ry="27" fill="url(#gt)"/>
<g clip-path="url(#cp)"><ellipse class="water" cx="200" cy="176" rx="106" ry="27" fill="url(#gw)" stroke="#e0f2fe" stroke-width="2"/>
<g class="vx" fill="none" stroke="#fff" stroke-opacity=".8" stroke-width="3" stroke-dasharray="16 16"><ellipse cx="200" cy="176" rx="90" ry="22"/><ellipse cx="200" cy="176" rx="62" ry="15"/><ellipse cx="200" cy="176" rx="34" ry="8"/></g></g>
<ellipse class="sl" cx="200" cy="176" rx="100" ry="25" fill="none" stroke="#fff" stroke-width="3" stroke-dasharray="16 16"/>
<rect x="190" y="150" width="20" height="30" rx="9" fill="url(#gk)" stroke="#94a3b8"/>
<g class="lid"><ellipse cx="200" cy="176" rx="120" ry="34" fill="#e0f2fe" fill-opacity=".4" stroke="#fff" stroke-width="3"/><ellipse cx="200" cy="176" rx="120" ry="34" fill="none" stroke="#b6c2d1" stroke-width="2"/><path d="M118 172Q165 154 232 160" stroke="#fff" stroke-width="5" stroke-linecap="round" opacity=".75" fill="none"/><rect x="170" y="204" width="60" height="8" rx="4" fill="#94a3b8"/></g>
<rect x="188" y="124" width="24" height="14" rx="5" fill="#94a3b8"/>
<line class="stream" x1="200" y1="138" x2="200" y2="182" stroke="#38bdf8" stroke-width="6" stroke-linecap="round" stroke-dasharray="10 8"/>
<g class="drip" fill="#ef4444"><circle cx="200" cy="140" r="4"/><circle cx="200" cy="140" r="3" style="animation-delay:.55s"/></g>
<g class="bw" transform="translate(372 78)"><text x="2" y="-18" font-size="22" fill="#16a34a">♪</text><g fill="none" stroke="#16a34a" stroke-width="3" stroke-linecap="round"><path d="M0,-8Q8,0 0,8"/><path d="M8,-13Q22,0 8,13"/></g></g>
<g class="warn"><rect x="105" y="6" width="190" height="26" rx="13" fill="#f59e0b"/><text x="200" y="24" text-anchor="middle" font-size="13" font-weight="700" fill="#1f1300">Lid open: motor off</text></g>
</svg></div><div id="info"></div></section>
<!-- RIGHT PANEL: state diagram, input box, quick-add buttons, Step/Instant/Reset, presets, result, trace log -->
<section class="pn"><div style="overflow-x:auto"><svg id="gr" class="gr" viewBox="-30 0 1000 540"></svg></div>
<textarea id="in" rows="2" placeholder="start, water_full, timer_done  or  s, w, d  or  swd" aria-label="Input sequence"></textarea>
<div class="row" id="qa"></div>
<div class="row"><button class="pr" id="bs">Step</button><button class="pr" id="bi">Instant output</button><button id="br">Reset</button>
<select id="ps" aria-label="Preset test cases"></select>
<label><input type="checkbox" id="st"> JFLAP strict (reject at first undefined input)</label></div>
<div id="res"></div><ol id="log"></ol></section>
</main></div>
<!-- ===== JAVASCRIPT: all behavior ===== -->
<script>
// ===== A. SETUP: machine data from Python (SP), tiny selector helper $, run state S =====
const SP=__SPEC__,$=s=>document.querySelector(s),S={run:null,pos:0,done:0};
// node positions (x,y) of q0..q12 on the diagram; W,H = half width/height of a node box
const W=72,H=22,P=[[70,40],[360,40],[120,150],[360,150],[360,270],[120,270],[120,390],[120,490],[360,390],[625,40],[625,270],[890,40],[890,270]];
// nm(i): label like 'q3 Wash-Drain'; outs(o): prints lambda(q) like {inlet, motor}
const nm=i=>`q${i} ${SP.Q[i][0]}`,outs=o=>o.length?'{'+o.join(', ')+'}':'Ø';
// ===== B. GRAPH GEOMETRY ===== clip(): trims an arrow so it starts/ends on the node border
function clip(c,t){const dx=t[0]-c[0],dy=t[1]-c[1],k=Math.min(W/(Math.abs(dx)||1e-9),H/(Math.abs(dy)||1e-9));return[c[0]+dx*k,c[1]+dy*k]}
// path(): builds the curved SVG path + label position for one edge (off = bend for two-way pairs)
function path(a,b,off,bend){const A=P[a],B=P[b],dx=B[0]-A[0],dy=B[1]-A[1],L=Math.hypot(dx,dy),c=bend||[(A[0]+B[0])/2-dy/L*off,(A[1]+B[1])/2+dx/L*off],s=clip(A,c),e=clip(B,c);return{d:`M${s}Q${c} ${e}`,m:[(s[0]+2*c[0]+e[0])/4,(s[1]+2*c[1]+e[1])/4]}}
// ===== C. BUILD THE STATE DIAGRAM from the data =====
const ED={},pr=new Set(SP.E.map(e=>e[0]+'>'+e[2]));let eg='',lb='',nd='';
// edges: one arrow + label per transition (stop arrows are drawn only when taken)
SP.E.forEach(([a,s,b])=>{const r=path(a,b,pr.has(b+'>'+a)?26:0);ED[a+'>'+b]=r.d;eg+=`<path class="ed" d="${r.d}" marker-end="url(#am)"/>`;lb+=`<text class="lb" x="${r.m[0]}" y="${r.m[1]+4}">${s} (${SP.S[s]})</text>`});
// nodes: one rounded box per state showing q-number, name and its output
SP.Q.forEach(([n,o],i)=>{const[x,y]=P[i];nd+=`<g class="nd" id="n${i}"><rect x="${x-W}" y="${y-H}" width="${2*W}" height="${2*H}" rx="22"/><text class="t1" x="${x}" y="${y-2}">q${i} ${n}</text><text class="t2" x="${x}" y="${y+12}">${outs(o)}</text></g>`});
// mk(): arrowhead marker definitions, then everything is injected into the SVG
const mk=(id,c)=>`<marker id="${id}" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0L9,4.5L0,9z" style="fill:${c}"/></marker>`;
$('#gr').innerHTML=`<defs>${mk('am','var(--mu)')}${mk('ah','var(--hl)')}</defs>${eg}<path class="ed" d="M-24,40L8,40" marker-end="url(#am)"/><path id="hot" d=""/>${nd}${lb}<text class="lb" x="480" y="522">stop (x): every state q1–q12 → q0 (drawn when taken)</text>`;
// ===== D. SHOWING A STATE ===== LV = water level (0 to 1) per state
const LV={1:.85,2:.85,4:.85,9:.25,10:.35};
// --- show(q): updates machine classes, water level, knob, LCD, highlighted node and info line ---
function show(q){const[n,o,j]=SP.Q[q],c=[];
 if(o.includes('inlet'))c.push(q>8?'nw':'i');if(q==2||q==4)c.push('wa');if(q==6)c.push('sp');
 if(o.includes('drain'))c.push('dn');if(o.includes('alarm'))c.push('al');if(o.includes('beep'))c.push('be');if(q==8)c.push('lo');
 $('#mc').setAttribute('class',c.join(' '));$('#mc').style.setProperty('--lv',LV[q]||0);$('#mc').style.setProperty('--kr',(q*22-130)+'deg');$('#disp').textContent=n;
 document.querySelectorAll('.nd').forEach(e=>e.classList.remove('act'));$('#n'+q).classList.add('act');
 $('#info').innerHTML=`<b>${nm(q)}</b> &nbsp; λ(q) = ${outs(o)} &nbsp; JFLAP: <b>${j}</b>`}
// --- hot(): animates the edge just traversed (stop edges are curved back to q0) ---
function hot(a,b,sym){const h=$('#hot');h.setAttribute('d',sym=='stop'?path(a,0,0,[(P[a][0]+P[0][0])/2-60,(P[a][1]+P[0][1])/2+60]).d:ED[a+'>'+b]);h.style.animation='none';void h.getBoundingClientRect();h.style.animation=''}
// --- pulse(k): green ('ok') or red ('bad') glow/shake on the machine and diagram ---
function pulse(k){const m=$('#mw');m.classList.remove('ok','bad');void m.offsetWidth;m.classList.add(k);$('#gr').style.setProperty('--hl',k=='ok'?'var(--ok)':'var(--no)')}
// --- flash(): short red flash when an input has no defined transition (state is held) ---
function flash(){pulse('bad');setTimeout(()=>{if(!S.done)$('#gr').style.removeProperty('--hl')},900)}
// --- verdict(R): shows SUCCEEDED / FAILED banner with the explanation from Python ---
function verdict(R){const b=$('#res');b.className=R.ok?'ok':'bad';b.innerHTML=`<b>${R.ok?'SUCCEEDED':'FAILED'}</b>: ${R.why}`;pulse(R.ok?'ok':'bad')}
// --- addLog(t): appends one line to the step-by-step trace log ---
function addLog(t){const li=document.createElement('li');li.className=t.ok?'ok':'bad';
 li.textContent=`${t.i}. ${t.sym} (${SP.S[t.sym]||'?'}): `+(t.ok?`${nm(t.from)} → ${nm(t.to)}`:`${nm(t.from)}: no transition, `+($('#st').checked?'REJECTED (JFLAP)':'ignored, state held δ(q,a)=q'));
 $('#log').append(li);li.scrollIntoView({block:'nearest'})}
// --- reset(): back to q0 (Idle), clears log, banner and highlights ---
function reset(){S.run=null;S.pos=0;S.done=0;$('#log').innerHTML='';const r=$('#res');r.className='';r.textContent='Add signals, then step through or run the whole string.';
 $('#mw').classList.remove('ok','bad');$('#gr').style.removeProperty('--hl');$('#hot').setAttribute('d','');show(0)}
// ===== E. RUNNING A TEST ===== load(): sends the input to Flask (/api/run) and returns the trace
const load=async()=>(await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({seq:$('#in').value,strict:$('#st').checked})})).json();
// --- step(): Step button. Fetches the trace once, then plays one transition per click ---
async function step(){
 if(!S.run)S.run=await load();const R=S.run;
 if(!R.trace.length)return verdict(R);
 if(S.pos>=R.trace.length)return;
 const t=R.trace[S.pos++];addLog(t);
 if(t.ok){hot(t.from,t.to,t.sym);show(t.to)}else flash();
 if(S.pos==R.trace.length){S.done=1;setTimeout(()=>verdict(R),700)}}
// --- instant(): Instant output button. Plays the whole string at once, jumps to the final state ---
async function instant(){reset();const R=S.run=await load();R.trace.forEach(addLog);S.pos=R.trace.length;S.done=1;
 const l=[...R.trace].reverse().find(t=>t.ok);show(R.final);if(l)hot(l.from,l.to,l.sym);verdict(R)}
// ===== F. PRESETS, QUICK-ADD BUTTONS AND BUTTON WIRING =====
// preset test cases from the paper (label, input string)
const PR=[["Normal full cycle","start, water_full, timer_done, drained, timer_done, drained, timer_done"],
["Water loss & recovery in Fill","start, no_water, water_back, water_full, timer_done, drained, timer_done, drained, timer_done"],
["Water timeout & restart","start, no_water, wait_timeout, start, water_back, water_full, timer_done, drained, timer_done, drained, timer_done"],
["Lid open safety pause during Spin","start, water_full, timer_done, drained, timer_done, drained, lid_open, lid_close, timer_done"],
["Emergency stop","start, water_full, timer_done, stop"],
["Invalid transition test","lid_open, start, start, water_full"]];
// preset dropdown: choosing one fills the input box
$('#ps').innerHTML='<option value="">Preset test cases…</option>'+PR.map((p,i)=>`<option value="${i}">${p[0]}</option>`).join('');
$('#ps').onchange=e=>{if(e.target.value!==''){$('#in').value=PR[e.target.value][1];reset()}};
// quick-add buttons: clicking a symbol appends it to the input box
$('#qa').innerHTML=Object.entries(SP.S).map(([k,v])=>`<button data-k="${k}" title="${k}">${k} <small>${v}</small></button>`).join('');
$('#qa').onclick=e=>{const k=e.target.closest('button')?.dataset.k;if(k){const i=$('#in');i.value=(i.value.trim()?i.value.trim().replace(/,$/,'')+', ':'')+k;reset()}};
// connect inputs and buttons to their functions
$('#in').oninput=reset;$('#st').onchange=reset;$('#bs').onclick=step;$('#bi').onclick=instant;$('#br').onclick=()=>{$('#in').value='';$('#ps').value='';reset()};
// ===== G. NAVIGATION AND THEME =====
// header link: go back to the cover page
$('#home').onclick=e=>{e.preventDefault();$('#app').hidden=true;$('#cover').classList.remove('go','out');$('#cover').hidden=false};
// setTh(d): switches dark/light and updates both toggle buttons
const setTh=d=>{document.documentElement.dataset.theme=d?'dark':'light';document.querySelectorAll('.thb').forEach(b=>b.textContent=d?'Light mode':'Dark mode')};
document.querySelectorAll('.thb').forEach(b=>b.onclick=()=>setTh(document.documentElement.dataset.theme!='dark'));
// floating background bubbles on the cover (random size, position, speed)
for(let i=0;i<16;i++){const b=document.createElement('i'),z=8+Math.random()*26;b.className='bb';b.style.cssText=`left:${Math.random()*100}%;width:${z}px;height:${z}px;animation-duration:${9+Math.random()*10}s;animation-delay:${-Math.random()*14}s`;$('#cover').append(b)}
// --- drum click: computes the zoom size, plays the zoom, shows the app, fades the cover out ---
$('#power').onclick=()=>{const c=$('#cover'),d=$('#drum'),r=d.getBoundingClientRect(),x=r.left+r.width/2,y=r.top+r.height/2,f=Math.hypot(Math.max(x,innerWidth-x),Math.max(y,innerHeight-y));d.style.setProperty('--zs',(f/(r.width/3)*1.08).toFixed(1));c.classList.add('go');setTimeout(()=>{$('#app').hidden=false;window.scrollTo(0,0)},1300);setTimeout(()=>c.classList.add('out'),1450);setTimeout(()=>{c.hidden=true},2050)};
// start: dark theme by default, then show the machine in state q0 (Idle)
setTh(true);
reset();
</script></body></html>"""

# ===== start the server: python app.py -> http://127.0.0.1:5000 =====
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
