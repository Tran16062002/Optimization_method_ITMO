"""Generic BPMN 2.0 XML generator with simple grid layout (lanes x columns).

spec = dict(
  pool="...", lanes=[(id, name, height)], colw=..., x0=...,
  E={id: (type, lane, col, dy, name)},  types: start, startMsg, end, task, service, manual, xor, xorm, or, orm
  F=[(src, tgt, name, route)],          routes: None, up, down, backtop, backbottom, vfirst, hfirst, leftdown, leftup
  ext=[(id, name, pos, col_from, col_to)], pos: top|bottom
  msg=[(src, tgt, name)],
  ds=[(id, name, lane, col, dy, [(task, 'in'|'out')])],
  notes=[(id, text, lane, col, dy, target_id, w)],
)
"""
from xml.sax.saxutils import escape

SIZE = {"plain": (124, 72), "task": (124, 72), "service": (124, 72), "manual": (124, 72), "xor": (50, 50), "xorm": (50, 50),
        "or": (50, 50), "orm": (50, 50), "start": (36, 36), "startMsg": (36, 36), "end": (36, 36)}
TAG = {"plain": "task", "task": "userTask", "service": "serviceTask", "manual": "manualTask", "xor": "exclusiveGateway",
       "xorm": "exclusiveGateway", "or": "inclusiveGateway", "orm": "inclusiveGateway",
       "start": "startEvent", "startMsg": "startEvent", "end": "endEvent"}


def nm(s):
    return escape(s.replace("\n", " ")) if s else ""


def bnd(x, y, w, h):
    return f'<dc:Bounds x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}"/>'


def build(spec):
    COLW, X0, PX = spec.get("colw", 150), spec.get("x0", 150), 40
    E, F = spec["E"], spec["F"]
    ncols = max(v[2] for v in E.values()) + 1
    extra_w = spec.get("extra_w", 120)
    PW = 30 + X0 + (ncols - 1) * COLW + extra_w - PX
    y = 30
    ext = {}
    tops = [e for e in spec.get("ext", []) if e[2] == "top"]
    bots = [e for e in spec.get("ext", []) if e[2] == "bottom"]
    def ext_x(cf, ct):
        if cf is None:
            return PX, PW
        return X0 + cf * COLW - COLW / 2, (ct - cf + 1) * COLW
    for e in tops:
        x, w = ext_x(e[3], e[4]); ext[e[0]] = (x, y, w, 64)
    if tops:
        y += 64 + 40
    pool_y = y
    lane_box = {}
    for lid, name, h in spec["lanes"]:
        lane_box[lid] = (PX + 30, y, PW - 30, h); y += h
    pool_h = y - pool_y
    y += 40
    for e in bots:
        x, w = ext_x(e[3], e[4]); ext[e[0]] = (x, y, w, 64)
    box = {}
    def place(lane, col, dy, w, h):
        lx, ly, lw, lh = lane_box[lane]
        cx, cy = X0 + col * COLW, ly + lh / 2 + dy
        return (cx - w / 2, cy - h / 2, w, h)
    for k, (t, lane, col, dy, _) in E.items():
        box[k] = place(lane, col, dy, *SIZE[t])
    for d in spec.get("ds", []):
        box[d[0]] = place(d[2], d[3], d[4], 50, 50)
    for n in spec.get("notes", []):
        box[n[0]] = place(n[2], n[3], n[4], n[6], 58)

    def c(k):
        x, y_, w, h = box[k]; return x + w / 2, y_ + h / 2

    def route(s, t, r):
        sx, sy, sw, sh = box[s]; tx, ty, tw, th = box[t]
        scx, scy = c(s); tcx, tcy = c(t)
        if r == "up":
            return [(scx, sy), (tcx, ty + th)] if abs(scx - tcx) < 1 else [(scx, sy), (scx, tcy), (tx + (tw if tcx < scx else 0), tcy)]
        if r == "down":
            return [(scx, sy + sh), (tcx, ty)] if abs(scx - tcx) < 1 else [(scx, sy + sh), (scx, tcy), (tx + (tw if tcx < scx else 0), tcy)]
        if r and r.startswith("backtop"):
            off = float(r.split(":")[1]) if ":" in r else 20
            top = min(sy, ty) - off
            return [(scx, sy), (scx, top), (tcx, top), (tcx, ty)]
        if r == "backbottom":
            bot = max(sy + sh, ty + th) + 20
            return [(scx, sy + sh), (scx, bot), (tcx, bot), (tcx, ty + th)]
        if r == "vfirst":
            return [(scx, sy if tcy < scy else sy + sh), (scx, tcy), (tx if tcx > scx else tx + tw, tcy)]
        if r == "hfirst":
            return [(sx + sw, scy), (tcx, scy), (tcx, ty if tcy > scy else ty + th)]
        if r == "leftdown":
            return [(sx, scy), (tcx, scy), (tcx, ty)]
        if r == "leftup":
            return [(sx, scy), (tcx, scy), (tcx, ty + th)]
        if abs(scy - tcy) < 1:
            return [(sx + sw, scy), (tx, tcy)] if tcx > scx else [(sx, scy), (tx + tw, tcy)]
        mx = (sx + sw + tx) / 2
        return [(sx + sw, scy), (mx, scy), (mx, tcy), (tx, tcy)]

    proc, di = [], []
    lane_refs = {lid: [] for lid, _, _ in spec["lanes"]}
    for k, (t, lane, *_r) in E.items():
        lane_refs[lane].append(k)
    inc = {k: [] for k in E}; out = {k: [] for k in E}
    for i, (s, t, n, r) in enumerate(F):
        out[s].append(f"F{i}"); inc[t].append(f"F{i}")
    proc.append('<bpmn:laneSet id="LS">')
    for lid, name, _ in spec["lanes"]:
        proc.append(f'<bpmn:lane id="{lid}" name="{escape(name)}">' +
                    "".join(f"<bpmn:flowNodeRef>{k}</bpmn:flowNodeRef>" for k in lane_refs[lid]) + "</bpmn:lane>")
    proc.append("</bpmn:laneSet>")
    assoc = {}
    for d in spec.get("ds", []):
        for task, direction in d[5]:
            assoc.setdefault(task, []).append((d[0], direction))
    for k, (t, lane, col, dy, name) in E.items():
        body = "".join(f"<bpmn:incoming>{f}</bpmn:incoming>" for f in inc[k]) + \
               "".join(f"<bpmn:outgoing>{f}</bpmn:outgoing>" for f in out[k])
        for i, (dsid, direction) in enumerate(assoc.get(k, [])):
            if direction == "out":
                body += f'<bpmn:dataOutputAssociation id="DA_{k}_{i}"><bpmn:targetRef>{dsid}</bpmn:targetRef></bpmn:dataOutputAssociation>'
            else:
                body += f'<bpmn:dataInputAssociation id="DA_{k}_{i}"><bpmn:sourceRef>{dsid}</bpmn:sourceRef></bpmn:dataInputAssociation>'
        if t == "startMsg":
            body += f'<bpmn:messageEventDefinition id="MED_{k}"/>'
        proc.append(f'<bpmn:{TAG[t]} id="{k}" name="{nm(name)}">{body}</bpmn:{TAG[t]}>')
    for i, (s, t, n, r) in enumerate(F):
        proc.append(f'<bpmn:sequenceFlow id="F{i}" name="{nm(n)}" sourceRef="{s}" targetRef="{t}"/>')
    for d in spec.get("ds", []):
        proc.append(f'<bpmn:dataStoreReference id="{d[0]}" name="{nm(d[1])}"/>')
    for n in spec.get("notes", []):
        proc.append(f'<bpmn:textAnnotation id="{n[0]}"><bpmn:text>{escape(n[1].replace(chr(10), " "))}</bpmn:text></bpmn:textAnnotation>')
        proc.append(f'<bpmn:association id="AS_{n[0]}" sourceRef="{n[0]}" targetRef="{n[5]}"/>')

    di.append(f'<bpmndi:BPMNShape id="P_R_di" bpmnElement="P_R" isHorizontal="true">{bnd(PX, pool_y, PW, pool_h)}</bpmndi:BPMNShape>')
    for lid, _, _ in spec["lanes"]:
        di.append(f'<bpmndi:BPMNShape id="{lid}_di" bpmnElement="{lid}" isHorizontal="true">{bnd(*lane_box[lid])}</bpmndi:BPMNShape>')
    for e in spec.get("ext", []):
        di.append(f'<bpmndi:BPMNShape id="{e[0]}_di" bpmnElement="{e[0]}" isHorizontal="true">{bnd(*ext[e[0]])}</bpmndi:BPMNShape>')
    for k, (t, *_r) in E.items():
        x, y_, w, h = box[k]
        lab = ""
        if E[k][4] and t in ("start", "startMsg", "end"):
            lab = f"<bpmndi:BPMNLabel>{bnd(x - 32, y_ + h + 4, w + 64, 28)}</bpmndi:BPMNLabel>"
        if E[k][4] and t in ("xor", "or"):
            lab = f"<bpmndi:BPMNLabel>{bnd(x - 74, y_ - 34, 96, 28)}</bpmndi:BPMNLabel>"
        mk = ' isMarkerVisible="true"' if t.startswith("xor") else ""
        di.append(f'<bpmndi:BPMNShape id="{k}_di" bpmnElement="{k}"{mk}>{bnd(x, y_, w, h)}{lab}</bpmndi:BPMNShape>')
    for d in spec.get("ds", []):
        x, y_, w, h = box[d[0]]
        di.append(f'<bpmndi:BPMNShape id="{d[0]}_di" bpmnElement="{d[0]}">{bnd(x, y_, w, h)}'
                  f'<bpmndi:BPMNLabel>{bnd(x - 40, y_ + h + 4, 130, 28)}</bpmndi:BPMNLabel></bpmndi:BPMNShape>')
        for task, direction in d[5]:
            i = [a[0] for a in assoc[task]].index(d[0])
            tx, ty, tw, th = box[task]
            tcx, tcy = c(task); dcx, dcy = c(d[0])
            p1 = (tcx, ty + th) if dcy > tcy else (tcx, ty)
            p2 = (dcx, y_) if dcy > tcy else (dcx, y_ + h)
            if abs(dcy - tcy) < 40:
                p1 = (tx + tw, tcy) if dcx > tcx else (tx, tcy)
                p2 = (x, dcy) if dcx > tcx else (x + w, dcy)
            a, b = (p1, p2) if direction == "out" else (p2, p1)
            di.append(f'<bpmndi:BPMNEdge id="DA_{task}_{i}_di" bpmnElement="DA_{task}_{i}">'
                      f'<di:waypoint x="{a[0]:.0f}" y="{a[1]:.0f}"/><di:waypoint x="{b[0]:.0f}" y="{b[1]:.0f}"/></bpmndi:BPMNEdge>')
    for n in spec.get("notes", []):
        x, y_, w, h = box[n[0]]
        di.append(f'<bpmndi:BPMNShape id="{n[0]}_di" bpmnElement="{n[0]}">{bnd(x, y_, w, h)}</bpmndi:BPMNShape>')
        tcx, tcy = c(n[5])
        tb = box[n[5]]
        if tb[1] > y_ + h:
            tcy = tb[1]
        elif tb[1] + tb[3] < y_:
            tcy = tb[1] + tb[3]
        ax = x if tcx < x else x + w
        di.append(f'<bpmndi:BPMNEdge id="AS_{n[0]}_di" bpmnElement="AS_{n[0]}"><di:waypoint x="{ax:.0f}" y="{y_ + h / 2:.0f}"/>'
                  f'<di:waypoint x="{tcx:.0f}" y="{tcy:.0f}"/></bpmndi:BPMNEdge>')
    for i, (s, t, n, r) in enumerate(F):
        pts = route(s, t, r)
        wp = "".join(f'<di:waypoint x="{px:.0f}" y="{py:.0f}"/>' for px, py in pts)
        lab = ""
        if n:
            (ax, ay), (bx, by) = (pts[1], pts[2]) if r == "vfirst" else (pts[0], pts[1])
            if r and r.startswith("backtop"):
                (ax, ay), (bx, by) = pts[1], pts[2]
            lx, ly = (min(ax, bx) + 8, ay - 18) if ay == by else (ax + 6, (ay + by) / 2 - 18)
            lab = f"<bpmndi:BPMNLabel>{bnd(lx, ly, 70, 14)}</bpmndi:BPMNLabel>"
        di.append(f'<bpmndi:BPMNEdge id="F{i}_di" bpmnElement="F{i}">{wp}{lab}</bpmndi:BPMNEdge>')

    collab = [f'<bpmn:participant id="P_R" name="{escape(spec["pool"])}" processRef="Proc"/>']
    for e in spec.get("ext", []):
        collab.append(f'<bpmn:participant id="{e[0]}" name="{escape(e[1])}"/>')
    for i, (s, t, n) in enumerate(spec.get("msg", [])):
        collab.append(f'<bpmn:messageFlow id="M{i}" name="{nm(n)}" sourceRef="{s}" targetRef="{t}"/>')
        if s in E:
            ex = c(s)[0]; px_, py_, pw_, ph_ = ext[t]
            y1 = box[s][1] + (box[s][3] if py_ > box[s][1] else 0); y2 = py_ if py_ > y1 else py_ + ph_
        else:
            ex = c(t)[0]; px_, py_, pw_, ph_ = ext[s]
            y2 = box[t][1] + (box[t][3] if py_ > box[t][1] else 0); y1 = py_ + ph_ if py_ < y2 else py_
        di.append(f'<bpmndi:BPMNEdge id="M{i}_di" bpmnElement="M{i}"><di:waypoint x="{ex:.0f}" y="{y1:.0f}"/>'
                  f'<di:waypoint x="{ex:.0f}" y="{y2:.0f}"/><bpmndi:BPMNLabel>{bnd(ex + 6, (y1 + y2) / 2 - 7, 140, 14)}'
                  f'</bpmndi:BPMNLabel></bpmndi:BPMNEdge>')
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL" xmlns:bpmndi="http://www.omg.org/spec/BPMN/20100524/DI" xmlns:dc="http://www.omg.org/spec/DD/20100524/DC" xmlns:di="http://www.omg.org/spec/DD/20100524/DI" id="Defs" targetNamespace="http://example.org/optilab">
<bpmn:collaboration id="Collab">{"".join(collab)}</bpmn:collaboration>
<bpmn:process id="Proc" isExecutable="false">{"".join(proc)}</bpmn:process>
<bpmndi:BPMNDiagram id="D"><bpmndi:BPMNPlane id="PL" bpmnElement="Collab">{"".join(di)}</bpmndi:BPMNPlane></bpmndi:BPMNDiagram>
</bpmn:definitions>'''
