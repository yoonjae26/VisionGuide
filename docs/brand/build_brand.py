"""Generate VisionGuide brand assets and README figures (SVG)."""
import csv, json, os, sys

REPO = sys.argv[1]
BR = os.path.join(REPO, "docs", "brand")
FIG = os.path.join(REPO, "docs", "figures")
os.makedirs(BR, exist_ok=True); os.makedirs(FIG, exist_ok=True)

NAVY, NAVY_D, YEL, GREEN, RED = "#14365C", "#0D1B2A", "#FFC629", "#12A57A", "#D9534F"
INK, MUTED, RULE, BG2 = "#1E2733", "#5B6675", "#D5DCE4", "#F2F5F8"
V = {"v1": "#E07B39", "v2": "#3B7DD8", "v3": "#12A57A"}
FONT = "'Segoe UI','Inter','Helvetica Neue',Arial,sans-serif"


def w(path, s):
    open(path, "w", encoding="utf8").write(s)


def mark(x=0, y=0, s=1.0, bg=NAVY, fg="#FFFFFF"):
    """Logo mark: three steps, the top edge is the detected 'stair edge'
    (yellow line with two keypoints), and a guidance arc above it."""
    return f'''<g transform="translate({x},{y}) scale({s})">
  <rect width="120" height="120" rx="28" fill="{bg}"/>
  <path d="M18 100 H44 V76 H72 V52 H102" fill="none" stroke="{fg}" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>
  <line x1="44" y1="76" x2="72" y2="76" stroke="{YEL}" stroke-width="9" stroke-linecap="round"/>
  <circle cx="44" cy="76" r="8" fill="{YEL}" stroke="{bg}" stroke-width="3"/>
  <circle cx="72" cy="76" r="8" fill="{YEL}" stroke="{bg}" stroke-width="3"/>
  <path d="M16 46 Q34 24 52 46" fill="none" stroke="{YEL}" stroke-width="6" stroke-linecap="round"/>
  <path d="M26 48 Q34 39 42 48" fill="none" stroke="{fg}" stroke-width="5" stroke-linecap="round" opacity="0.75"/>
</g>'''


def svg(wd, ht, body, bg=None):
    r = f'<rect width="{wd}" height="{ht}" fill="{bg}"/>' if bg else ""
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{wd}" height="{ht}" viewBox="0 0 {wd} {ht}" font-family="{FONT}">{r}{body}</svg>\n'


# ---------- logo ----------
w(f"{BR}/logo-mark.svg", svg(120, 120, mark()))
for name, ink, sub in (("logo-light", NAVY, MUTED), ("logo-dark", "#FFFFFF", "#AAB6C5")):
    w(f"{BR}/{name}.svg", svg(520, 120, mark() + f'''
<text x="144" y="70" font-size="50" font-weight="700" fill="{ink}" letter-spacing="-1">Vision<tspan fill="{GREEN if name=='logo-light' else YEL}">Guide</tspan></text>
<text x="146" y="100" font-size="17" fill="{sub}" letter-spacing="2">SEE THE STEP AHEAD</text>'''))

# ---------- banner ----------
def banner(dark):
    bg = NAVY_D if dark else "#FFFFFF"
    ink = "#FFFFFF" if dark else NAVY
    sub = "#AAB6C5" if dark else MUTED
    chip_bg = "#1B2F47" if dark else BG2
    steps = "".join(
        f'<path d="M{880+i*0} {250-i*0} " />' for i in range(0))
    # decorative stairs on the right, edges highlighted like detections
    deco = []
    x0, y0 = 860, 268
    for i in range(6):
        x, y = x0 + i * 64, y0 - i * 38
        deco.append(f'<path d="M{x} {y} V{y-38} H{x+64}" fill="none" stroke="{sub}" stroke-width="3" opacity="0.35"/>')
        deco.append(f'<line x1="{x}" y1="{y-38}" x2="{x+64}" y2="{y-38}" stroke="{YEL}" stroke-width="4" opacity="{0.35+0.1*i:.2f}"/>')
        deco.append(f'<circle cx="{x}" cy="{y-38}" r="5" fill="{YEL}" opacity="{0.35+0.1*i:.2f}"/><circle cx="{x+64}" cy="{y-38}" r="5" fill="{YEL}" opacity="{0.35+0.1*i:.2f}"/>')
    chips = ""
    cx = 72
    for label, col in (("v1 · Stair-edge detector", YEL), ("v2 · iPhone app prototype", GREEN)):
        wd = 18 + len(label) * 9.6
        chips += f'<rect x="{cx}" y="236" width="{wd:.0f}" height="34" rx="17" fill="{chip_bg}"/><circle cx="{cx+18}" cy="253" r="5" fill="{col}"/><text x="{cx+30}" y="259" font-size="16" fill="{ink}">{label}</text>'
        cx += wd + 12
    body = "".join(deco) + mark(72, 46, 0.9) + f'''
<text x="196" y="102" font-size="56" font-weight="700" fill="{ink}" letter-spacing="-1">Vision<tspan fill="{YEL if dark else GREEN}">Guide</tspan></text>
<text x="198" y="140" font-size="21" fill="{sub}">Real-time walking guidance for people who are blind or have low vision</text>
<text x="74" y="200" font-size="17" fill="{sub}">시각장애인을 위한 실시간 보행 안내 · YOLO · LiDAR · 한국어 음성</text>''' + chips
    return svg(1280, 320, body, bg)

w(f"{BR}/banner-light.svg", banner(False))
w(f"{BR}/banner-dark.svg", banner(True))

# ---------- social preview (rendered to PNG later) ----------
w(f"{BR}/social-preview.svg", svg(1280, 640, mark(96, 120, 1.3) + f'''
<text x="290" y="200" font-size="84" font-weight="700" fill="#FFFFFF" letter-spacing="-2">Vision<tspan fill="{YEL}">Guide</tspan></text>
<text x="294" y="250" font-size="30" fill="#AAB6C5">See the step ahead.</text>
<g font-size="26" fill="#FFFFFF">
<rect x="96" y="380" width="340" height="150" rx="20" fill="#1B2F47"/><text x="124" y="450" font-size="54" font-weight="700" fill="{YEL}">0%</text><text x="124" y="495" fill="#AAB6C5">false alarms (was 24.7%)</text>
<rect x="470" y="380" width="340" height="150" rx="20" fill="#1B2F47"/><text x="498" y="450" font-size="54" font-weight="700" fill="{YEL}">0.68 ms</text><text x="498" y="495" fill="#AAB6C5">per frame, TensorRT</text>
<rect x="844" y="380" width="340" height="150" rx="20" fill="#1B2F47"/><text x="872" y="450" font-size="54" font-weight="700" fill="{YEL}">96.7%</text><text x="872" y="495" fill="#AAB6C5">stairs caught</text>
</g>''', NAVY_D))

# ---------- figures ----------
def card(wd, ht, title, subtitle, body):
    return svg(wd, ht, f'''<rect x="0.5" y="0.5" width="{wd-1}" height="{ht-1}" rx="14" fill="#FFFFFF" stroke="{RULE}"/>
<text x="28" y="42" font-size="20" font-weight="700" fill="{INK}">{title}</text>
<text x="28" y="66" font-size="14" fill="{MUTED}">{subtitle}</text>{body}''')

# E1: false alarms, grouped bars (two test sets), plus recall labels
e1 = json.load(open(f"{REPO}/experiments/results/E1_before_after.json", encoding="utf8"))
rows = [(k.split()[0], v) for k, v in e1.items()]
W, H = 880, 400
px, py, pw, ph = 90, 100, 740, 220
body = ""
for t in (0, 10, 20, 30):
    y = py + ph - t / 30 * ph
    body += f'<line x1="{px}" y1="{y:.1f}" x2="{px+pw}" y2="{y:.1f}" stroke="{RULE}" stroke-width="1"/><text x="{px-10}" y="{y+5:.1f}" font-size="13" fill="{MUTED}" text-anchor="end">{t}%</text>'
gw = pw / 3
for i, (m, v) in enumerate(rows):
    for j, (key, lab) in enumerate((("false_alarm_COCO-val@0.35", "COCO"), ("false_alarm_NYU indoor@0.35", "NYU indoor"))):
        val = v[key] * 100
        bw = 64
        x = px + i * gw + gw / 2 - bw - 4 + j * (bw + 8)
        h = max(val / 30 * ph, 3)
        y = py + ph - h
        op = "1" if j == 0 else "0.55"
        body += f'<path d="M{x:.1f} {py+ph} V{y+4:.1f} Q{x:.1f} {y:.1f} {x+4:.1f} {y:.1f} H{x+bw-4:.1f} Q{x+bw:.1f} {y:.1f} {x+bw:.1f} {y+4:.1f} V{py+ph}Z" fill="{V[m]}" fill-opacity="{op}"/>'
        body += f'<text x="{x+bw/2:.1f}" y="{y-8:.1f}" font-size="15" font-weight="700" fill="{INK}" text-anchor="middle">{val:.1f}%</text>'
        body += f'<text x="{x+bw/2:.1f}" y="{py+ph+20}" font-size="12" fill="{MUTED}" text-anchor="middle">{lab}</text>'
    neg = {"v1": "no negatives", "v2": "+355 negatives", "v3": "+3,000 negatives"}[m]
    body += f'<text x="{px+i*gw+gw/2:.1f}" y="{py+ph+46}" font-size="16" font-weight="700" fill="{INK}" text-anchor="middle">{m} · {neg}</text>'
    body += f'<text x="{px+i*gw+gw/2:.1f}" y="{py+ph+68}" font-size="13" fill="{MUTED}" text-anchor="middle">recall {v["stair_recall@0.35"]*100:.1f}% · mAP50 {v["pose_mAP50"]:.3f}</text>'
w(f"{FIG}/e1_false_alarms.svg", card(W, H, "False alarms on images with no stairs", "Share of non-stair images that trigger a warning (threshold 0.35). Lower is better.", body))

# E2: threshold sweep, recall and false alarm (COCO) for v1 and v3 as small multiples
data = {}
for ln in open(f"{REPO}/experiments/results/E2_threshold_sweep.csv", encoding="utf8").read().splitlines()[1:]:
    parts = ln.rsplit(",", 4)  # model name itself may contain a comma
    data.setdefault(parts[0].split()[0], []).append((float(parts[1]), float(parts[2]), float(parts[3])))
W, H = 880, 420
body = ""
for k, m in enumerate(("v1", "v3")):
    ox, oy, pw, ph = 70 + k * 420, 110, 340, 220
    body += f'<text x="{ox}" y="{oy-14}" font-size="16" font-weight="700" fill="{INK}">{m} · {"no negatives" if m=="v1" else "+3,000 negatives"}</text>'
    for t in (0, 50, 100):
        y = oy + ph - t / 100 * ph
        body += f'<line x1="{ox}" y1="{y}" x2="{ox+pw}" y2="{y}" stroke="{RULE}"/><text x="{ox-8}" y="{y+5}" font-size="12" fill="{MUTED}" text-anchor="end">{t}%</text>'
    for t in (0.0, 0.5, 1.0):
        x = ox + t * pw
        body += f'<text x="{x}" y="{oy+ph+20}" font-size="12" fill="{MUTED}" text-anchor="middle">{t:.1f}</text>'
    # 0.35 rule
    x35 = ox + 0.35 * pw
    body += f'<line x1="{x35}" y1="{oy}" x2="{x35}" y2="{oy+ph}" stroke="{MUTED}" stroke-dasharray="4 4"/><text x="{x35+5}" y="{oy+ph*0.6}" font-size="11" fill="{MUTED}">0.35 used</text>'
    pts = data[m]
    def line(idx):
        return " ".join(f"{ox+t*pw:.1f},{oy+ph-v*ph:.1f}" for t, *vals in [(p[0], p[1], p[2]) for p in pts] for v in [vals[idx]])
    body += f'<polyline points="{line(0)}" fill="none" stroke="{V[m]}" stroke-width="2.5"/>'
    body += f'<polyline points="{line(1)}" fill="none" stroke="{RED}" stroke-width="2.5" stroke-dasharray="6 4"/>'
    lt, lr, lf = pts[-1]
    body += f'<text x="{ox+pw-4}" y="{oy+ph-lr*ph-8:.1f}" font-size="12" fill="{INK}" text-anchor="end">recall</text>'
    ft = pts[1]
    body += f'<text x="{ox+ft[0]*pw+8:.1f}" y="{max(oy+ph-ft[2]*ph-6, oy+30):.1f}" font-size="12" fill="{INK}">false alarms</text>'
body += f'<text x="440" y="{110+220+44}" font-size="13" fill="{MUTED}" text-anchor="middle">confidence threshold →   solid: stair recall · dashed: false alarms on COCO images</text>'
w(f"{FIG}/e2_threshold.svg", card(W, H, "Threshold sweep", "v1 must give up recall to stop false alarms; v3 keeps 0% false alarms even at 0.2 (recall 98.6%).", body))

# E3: speed, horizontal bars against the 33 ms camera budget
e3 = json.load(open(f"{REPO}/experiments/results/E3_speed.json", encoding="utf8"))
W, H = 880, 330
px, pw = 220, 600
body = ""
scale = pw / 33.3
for i, k in enumerate(("PyTorch FP32", "PyTorch FP16", "TensorRT FP16")):
    y = 110 + i * 62
    e2e = e3[k]["end_to_end_ms"]; mod = e3[k]["model_ms"]
    col = GREEN if "TensorRT" in k else NAVY
    body += f'<text x="{px-14}" y="{y+22}" font-size="15" font-weight="700" fill="{INK}" text-anchor="end">{k}</text>'
    body += f'<rect x="{px}" y="{y}" width="{pw}" height="32" rx="4" fill="{BG2}"/>'
    body += f'<rect x="{px}" y="{y}" width="{e2e*scale:.1f}" height="32" rx="4" fill="{col}" fill-opacity="0.35"/>'
    body += f'<rect x="{px}" y="{y}" width="{max(mod*scale,4):.1f}" height="32" rx="4" fill="{col}"/>'
    body += f'<text x="{px+e2e*scale+10:.1f}" y="{y+22}" font-size="14" fill="{INK}"><tspan font-weight="700">{mod} ms</tspan> model · {e2e} ms end to end · {e3[k]["end_to_end_fps"]} FPS</text>'
body += f'<text x="{px+pw}" y="{110+3*62+12}" font-size="12" fill="{MUTED}" text-anchor="end">bar width = 33 ms, the time between frames of a 30 fps camera</text>'
w(f"{FIG}/e3_speed.svg", card(W, H, "Speed per frame (NVIDIA H200, 512×512)", "Dark bar: model only. Light bar: with pre- and post-processing.", body))

# pipeline: v1 solid, v2 dashed
def node(x, y, wd, t1, t2, col, dashed=False):
    d = ' stroke-dasharray="6 5"' if dashed else ""
    return f'<rect x="{x}" y="{y}" width="{wd}" height="76" rx="12" fill="#FFFFFF" stroke="{col}" stroke-width="2"{d}/><text x="{x+wd/2}" y="{y+33}" font-size="16" font-weight="700" fill="{INK}" text-anchor="middle">{t1}</text><text x="{x+wd/2}" y="{y+56}" font-size="13" fill="{MUTED}" text-anchor="middle">{t2}</text>'
def arrow(x1, x2, y, col=MUTED, dashed=False):
    d = ' stroke-dasharray="6 5"' if dashed else ""
    return f'<line x1="{x1}" y1="{y}" x2="{x2-8}" y2="{y}" stroke="{col}" stroke-width="2"{d}/><path d="M{x2-10} {y-6} L{x2} {y} L{x2-10} {y+6}Z" fill="{col}"/>'
W, H = 1000, 300
body = f'<text x="40" y="100" font-size="13" font-weight="700" fill="{NAVY}" letter-spacing="1.5">v1 · THIS RELEASE</text>'
xs = [(40, 170, "Camera", "30 fps video"), (250, 200, "YOLO11n-pose", "edge = 2 keypoints"), (490, 200, "Alarm rule", "≥ 2 edges, conf ≥ 0.35"), (730, 230, "Stair warning", "0.68 ms with TensorRT")]
for i, (x, wd, a, b) in enumerate(xs):
    body += node(x, 112, wd, a, b, YEL if i == 1 else NAVY)
    if i: body += arrow(xs[i-1][0] + xs[i-1][1], x, 150)
body += f'<text x="490" y="232" font-size="13" font-weight="700" fill="{GREEN}" letter-spacing="1.5">v2 · APP</text>'
body += f'<path d="M845 188 V264 H{490+200+8}" fill="none" stroke="{GREEN}" stroke-width="2" stroke-dasharray="6 5"/>'
body += f'<rect x="490" y="240" width="200" height="48" rx="12" fill="#FFFFFF" stroke="{GREEN}" stroke-width="2" stroke-dasharray="6 5"/><text x="590" y="270" font-size="15" font-weight="700" fill="{INK}" text-anchor="middle">Korean voice app</text>'
w(f"{FIG}/pipeline.svg", card(W, H + 10, "How it works", "v1 turns each camera frame into a stair warning; v2 builds the full app around it.", body))

# v2 architecture
W, H = 1000, 480
b = ""
def box(x, y, wd, ht, t1, t2, col, fill="#FFFFFF"):
    return f'<rect x="{x}" y="{y}" width="{wd}" height="{ht}" rx="12" fill="{fill}" stroke="{col}" stroke-width="2"/><text x="{x+wd/2}" y="{y+ht/2-4}" font-size="15" font-weight="700" fill="{INK}" text-anchor="middle">{t1}</text><text x="{x+wd/2}" y="{y+ht/2+16}" font-size="12" fill="{MUTED}" text-anchor="middle">{t2}</text>'
# phone column
b += f'<text x="40" y="104" font-size="13" font-weight="700" fill="{NAVY}" letter-spacing="1.5">IPHONE APP</text>'
b += box(40, 116, 200, 70, "Camera + LiDAR", "ARKit · depth · gravity", NAVY)
b += box(40, 380, 200, 80, "Speak · vibrate · show", "Korean TTS · haptics · caption", GREEN)
# server
b += f'<rect x="300" y="92" width="660" height="306" rx="16" fill="{BG2}"/>'
b += f'<text x="320" y="118" font-size="13" font-weight="700" fill="{NAVY}" letter-spacing="1.5">GPU SERVER · FastAPI WebSocket</text>'
mods = [("Stair edges", "YOLO11n-pose (v1)", YEL), ("Obstacles", "YOLO11n", NAVY), ("Walkable path", "SegFormer-B0", NAVY), ("Depth", "LiDAR or Depth Anything", NAVY)]
for i, (a, c, col) in enumerate(mods):
    b += box(320, 132 + i * 64, 200, 54, a, c, col)
b += box(570, 190, 170, 96, "Safety engine", "rules · temporal fusion", RED)
b += box(780, 190, 160, 96, "Guidance", "Korean sentence ≤ 60 chars", GREEN)
for i in range(4):
    y = 159 + i * 64
    b += f'<path d="M520 {y} C545 {y} 545 238 562 238" fill="none" stroke="{MUTED}" stroke-width="1.6"/>'
b += arrow(740, 780, 238)
b += f'<path d="M240 151 H300 V159 H312" fill="none" stroke="{NAVY}" stroke-width="2"/><path d="M310 153 L320 159 L310 165Z" fill="{NAVY}"/>'
b += f'<text x="246" y="143" font-size="11" fill="{MUTED}">WSS frames</text>'
b += f'<path d="M860 286 V420 H248" fill="none" stroke="{GREEN}" stroke-width="2"/><path d="M250 414 L240 420 L250 426Z" fill="{GREEN}"/>'
b += f'<text x="560" y="438" font-size="12" fill="{MUTED}" text-anchor="middle">guidance JSON · 68 ms round trip (p50, loopback)</text>'
w(f"{FIG}/architecture.svg", card(W, H, "VisionGuide v2 architecture", "The phone senses and speaks; the server sees and decides. Critical warnings never depend on the LLM.", b))
print("ok")
