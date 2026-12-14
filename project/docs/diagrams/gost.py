"""Генератор схем алгоритмов по ГОСТ 19.701-90 (ЕСПД).

Каждая схема описывается один раз (символы на сетке и линии потока) и сохраняется в
двух видах: исходник draw.io (.drawio — открывается и правится в draw.io / diagrams.net)
и изображение (.svg и .png).

Символы (ГОСТ 19.701-90, п. 3):
  term  — терминатор (начало, конец)         высота a/2, ширина b
  proc  — процесс                            a × b
  dec   — решение (ромб)                     a × b
  prep  — подготовка (заголовок цикла)        a × b, шестиугольник
  pred  — предопределённый процесс            a × b, прямоугольник с двойными боковыми линиями
  data  — данные (ввод-вывод)                 a × b, параллелограмм
  doc   — документ                           a × b
  conn  — соединитель                        окружность диаметром a/2
Размеры: b = 1,5a. Линии потока горизонтальные и вертикальные; стрелка ставится, если
линия идёт снизу вверх или справа налево (п. 4.2.3).

Запуск:  python docs/diagrams/gost.py   (из корня репозитория)
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["svg.hashsalt"] = "gost19701"   # одинаковые SVG при повторной генерации
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

A = 64            # размер a, px
B = int(1.5 * A)  # размер b = 1,5a
CW, RH = 190, 100  # шаг сетки, px
MARGIN = 60
FONT = 8.2
OUT = Path(__file__).resolve().parent


class Diagram:
    def __init__(self, name: str, title: str):
        self.name, self.title = name, title
        self.nodes: dict[str, dict] = {}
        self.edges: list[dict] = []
        self.notes: list[dict] = []

    # ------------------------------------------------------------ описание
    def n(self, nid, kind, text, col, row, width=1.0, height=1.0):
        self.nodes[nid] = {"kind": kind, "text": text, "col": col, "row": row, "wf": width, "hf": height}
        return self

    def e(self, a, b, sp="bottom", dp="top", label=None, vx=None, vy=None):
        self.edges.append({"a": a, "b": b, "sp": sp, "dp": dp, "label": label, "vx": vx, "vy": vy})
        return self

    def note(self, nid, text, side="right", dx=1.05):
        """Комментарий (ГОСТ п. 3.4.1): скобка с пунктирной линией к символу."""
        self.notes.append({"to": nid, "text": text, "side": side, "dx": dx})
        return self

    # ------------------------------------------------------------ геометрия
    def size(self, nid):
        k = self.nodes[nid]["kind"]
        w = B * self.nodes[nid]["wf"]
        if k == "term":
            return w, A / 2
        if k == "conn":
            return A / 2, A / 2
        return w, A * self.nodes[nid].get("hf", 1.0)

    def center(self, nid):
        nd = self.nodes[nid]
        return MARGIN + nd["col"] * CW, MARGIN + nd["row"] * RH

    def port(self, nid, side):
        x, y = self.center(nid)
        w, h = self.size(nid)
        return {"top": (x, y - h / 2), "bottom": (x, y + h / 2), "left": (x - w / 2, y),
                "right": (x + w / 2, y)}[side]

    def route(self, ed):
        p0 = self.port(ed["a"], ed["sp"])
        p1 = self.port(ed["b"], ed["dp"])
        stub = 18
        d = {"top": (0, -1), "bottom": (0, 1), "left": (-1, 0), "right": (1, 0)}
        s0 = (p0[0] + d[ed["sp"]][0] * stub, p0[1] + d[ed["sp"]][1] * stub)
        s1 = (p1[0] + d[ed["dp"]][0] * stub, p1[1] + d[ed["dp"]][1] * stub)
        pts = [p0, s0]
        if ed["vx"] is not None:
            vx = MARGIN + ed["vx"] * CW
            pts += [(vx, s0[1]), (vx, s1[1])]
        elif ed["vy"] is not None:
            vy = MARGIN + ed["vy"] * RH
            pts += [(s0[0], vy), (s1[0], vy)]
        elif ed["sp"] in ("bottom", "top"):
            if ed["dp"] in ("top", "bottom"):
                ym = (s0[1] + s1[1]) / 2 if abs(s0[0] - s1[0]) > 1 else s1[1]
                pts += [(s0[0], ym), (s1[0], ym)]
            else:
                pts += [(s0[0], s1[1])]
        else:
            if ed["dp"] in ("top", "bottom"):
                pts += [(s1[0], s0[1])]
            else:
                xm = (s0[0] + s1[0]) / 2
                pts += [(xm, s0[1]), (xm, s1[1])]
        pts += [s1, p1]
        out = [pts[0]]
        for p in pts[1:]:      # убрать повторы и точки на одной прямой
            if abs(p[0] - out[-1][0]) < 0.5 and abs(p[1] - out[-1][1]) < 0.5:
                continue
            if len(out) >= 2:
                a, b = out[-2], out[-1]
                if (abs(a[0] - b[0]) < 0.5 and abs(b[0] - p[0]) < 0.5) or (abs(a[1] - b[1]) < 0.5 and abs(b[1] - p[1]) < 0.5):
                    out[-1] = p
                    continue
            out.append(p)
        return out

    @staticmethod
    def needs_arrow(pts):
        for a, b in zip(pts, pts[1:]):
            if b[1] < a[1] - 0.5 or b[0] < a[0] - 0.5:   # вверх или справа налево
                return True
        return False

    def extent(self):
        xs, ys = [], []
        for nid in self.nodes:
            x, y = self.center(nid)
            w, h = self.size(nid)
            xs += [x - w / 2, x + w / 2]
            ys += [y - h / 2, y + h / 2]
        for ed in self.edges:
            for p in self.route(ed):
                xs.append(p[0])
                ys.append(p[1])
        for nt in self.notes:
            x, y = self.center(nt["to"])
            xs.append(x + (nt["dx"] * CW + 130 if nt["side"] == "right" else -nt["dx"] * CW - 130))
        for ed in self.edges:            # подписи линий
            if ed["label"]:
                p = self.route(ed)[0]
                xs.append(p[0] + 7 * len(ed["label"]))
        return min(xs) - 30, min(ys) - 50, max(xs) + 30, max(ys) + 30

    # ------------------------------------------------------------ текст
    @staticmethod
    def wrap(text, kind, wf=1.0):
        width = {"dec": 15, "term": 22, "conn": 3, "data": 17, "pred": 17, "prep": 17}.get(kind, 21)
        if kind == "doc":
            width = 19
        width = int(width * wf)
        lines = []
        for part in text.split("\n"):
            lines += textwrap.wrap(part, width) or [""]
        return lines

    # ------------------------------------------------------------ рисование
    def render(self):
        x0, y0, x1, y1 = self.extent()
        W, H = x1 - x0, y1 - y0
        fig = plt.figure(figsize=(W / 72, H / 72), dpi=72)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.axis("off")
        lw = 1.0
        kw = dict(fill=False, ec="black", lw=lw)
        for nid, nd in self.nodes.items():
            x, y = self.center(nid)
            w, h = self.size(nid)
            k = nd["kind"]
            if k == "proc":
                ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, **kw))
            elif k == "pred":
                ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, **kw))
                for dx in (0.1 * w, w - 0.1 * w):
                    ax.plot([x - w / 2 + dx] * 2, [y - h / 2, y + h / 2], color="black", lw=lw)
            elif k == "dec":
                ax.add_patch(Polygon([(x, y - h / 2), (x + w / 2, y), (x, y + h / 2), (x - w / 2, y)], **kw))
            elif k == "prep":
                c = 0.15 * w
                ax.add_patch(Polygon([(x - w / 2 + c, y - h / 2), (x + w / 2 - c, y - h / 2), (x + w / 2, y),
                                      (x + w / 2 - c, y + h / 2), (x - w / 2 + c, y + h / 2), (x - w / 2, y)], **kw))
            elif k == "data":
                c = 0.15 * w
                ax.add_patch(Polygon([(x - w / 2 + c, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2 - c, y + h / 2),
                                      (x - w / 2, y + h / 2)], **kw))
            elif k == "term":
                ax.add_patch(FancyBboxPatch((x - w / 2 + h / 2, y - h / 2), w - h, h,
                                            boxstyle=f"round,pad=0,rounding_size={h / 2}", **kw))
            elif k == "conn":
                ax.add_patch(Ellipse((x, y), w, h, **kw))
            elif k == "doc":
                import numpy as np
                t = np.linspace(0, 1, 40)
                bottom = [(x - w / 2 + w * s, y + h / 2 - 0.12 * h * np.sin(2 * np.pi * s)) for s in t]
                ax.add_patch(Polygon([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2)] + bottom[::-1], **kw))
            lines = self.wrap(nd["text"], k, nd["wf"])
            ax.text(x, y - (0.05 * h if k == "doc" else 0), "\n".join(lines), ha="center", va="center",
                    fontsize=FONT, linespacing=1.15)
        for ed in self.edges:
            pts = self.route(ed)
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color="black", lw=lw, solid_joinstyle="miter")
            if self.needs_arrow(pts):
                (ax_, ay_), (bx, by) = pts[-2], pts[-1]
                ax.annotate("", xy=(bx, by), xytext=(ax_, ay_),
                            arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.25", color="black", lw=lw,
                                            shrinkA=0, shrinkB=0))
            if ed["label"]:
                (px, py), (qx, qy) = pts[0], pts[1]
                if abs(px - qx) < 0.5:          # вниз/вверх
                    ax.text(px + 6, py + (10 if qy > py else -10), ed["label"], fontsize=FONT, ha="left", va="center")
                elif qx < px:                   # влево
                    ax.text(px - 6, py - 8, ed["label"], fontsize=FONT, ha="right", va="center")
                else:                           # вправо
                    ax.text(px + 6, py - 8, ed["label"], fontsize=FONT, ha="left", va="center")
        for nt in self.notes:
            x, y = self.center(nt["to"])
            w, h = self.size(nt["to"])
            sgn = 1 if nt["side"] == "right" else -1
            bx = x + sgn * (nt["dx"] * CW)
            lines = self.wrap(nt["text"], "note", 1.15)
            hh = 12 * len(lines) + 8
            ax.plot([x + sgn * w / 2, bx], [y, y], color="black", lw=lw, ls=(0, (4, 3)))
            ax.plot([bx + sgn * 8, bx, bx, bx + sgn * 8], [y - hh / 2, y - hh / 2, y + hh / 2, y + hh / 2],
                    color="black", lw=lw)
            ax.text(bx + sgn * 12, y, "\n".join(lines), fontsize=FONT - 0.5, ha="left" if sgn > 0 else "right",
                    va="center")
        ax.text((x0 + x1) / 2, y0 + 22, self.title, ha="center", va="center", fontsize=FONT + 2, fontweight="bold")
        for ext in ("svg", "png"):
            fig.savefig(OUT / f"{self.name}.{ext}", dpi=150 if ext == "png" else 72,
                        metadata={"Date": None} if ext == "svg" else None)
        plt.close(fig)

    # ------------------------------------------------------------ draw.io
    STYLE = {
        "proc": "rounded=0;whiteSpace=wrap;html=1;",
        "pred": "shape=process;size=0.1;whiteSpace=wrap;html=1;backgroundOutline=1;",
        "dec": "rhombus;whiteSpace=wrap;html=1;",
        "prep": "shape=hexagon;perimeter=hexagonPerimeter2;size=0.15;fixedSize=0;whiteSpace=wrap;html=1;",
        "data": "shape=parallelogram;perimeter=parallelogramPerimeter;size=0.15;fixedSize=0;whiteSpace=wrap;html=1;",
        "term": "rounded=1;arcSize=50;whiteSpace=wrap;html=1;",
        "conn": "ellipse;aspect=fixed;whiteSpace=wrap;html=1;",
        "doc": "shape=document;size=0.18;boundedLbl=1;whiteSpace=wrap;html=1;",
    }

    def drawio(self):
        base = "fillColor=#ffffff;strokeColor=#000000;fontColor=#000000;fontSize=10;fontFamily=Times New Roman;"
        cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
        x0, y0, x1, y1 = self.extent()
        cells.append(f'<mxCell id="title" value="{escape(self.title)}" style="text;html=1;align=center;'
                     f'fontStyle=1;fontSize=12;fontFamily=Times New Roman;" vertex="1" parent="1">'
                     f'<mxGeometry x="{x0:.0f}" y="{y0:.0f}" width="{x1 - x0:.0f}" height="30" as="geometry"/></mxCell>')
        for nid, nd in self.nodes.items():
            x, y = self.center(nid)
            w, h = self.size(nid)
            txt = escape("<br>".join(self.wrap(nd["text"], nd["kind"], nd["wf"])), {'"': "&quot;"})
            cells.append(f'<mxCell id="{nid}" value="{txt}" style="{self.STYLE[nd["kind"]]}{base}" vertex="1" '
                         f'parent="1"><mxGeometry x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" '
                         f'height="{h:.1f}" as="geometry"/></mxCell>')
        for i, ed in enumerate(self.edges):
            pts = self.route(ed)
            arrow = "block;endFill=1" if self.needs_arrow(pts) else "none"
            lab = escape(ed["label"] or "")
            way = "".join(f'<mxPoint x="{p[0]:.1f}" y="{p[1]:.1f}"/>' for p in pts[1:-1])
            cells.append(
                f'<mxCell id="e{i}" value="{lab}" style="edgeStyle=none;html=1;endArrow={arrow};strokeColor=#000000;'
                f'fontSize=10;fontFamily=Times New Roman;labelBackgroundColor=#ffffff;align=left;" edge="1" parent="1">'
                f'<mxGeometry relative="1" as="geometry"><mxPoint x="{pts[0][0]:.1f}" y="{pts[0][1]:.1f}" as="sourcePoint"/>'
                f'<mxPoint x="{pts[-1][0]:.1f}" y="{pts[-1][1]:.1f}" as="targetPoint"/><Array as="points">{way}</Array>'
                f'</mxGeometry></mxCell>')
        for i, nt in enumerate(self.notes):
            x, y = self.center(nt["to"])
            w, h = self.size(nt["to"])
            sgn = 1 if nt["side"] == "right" else -1
            bx = x + sgn * nt["dx"] * CW
            lines = self.wrap(nt["text"], "note", 1.15)
            hh = 12 * len(lines) + 8
            txt = escape("<br>".join(lines), {'"': "&quot;"})
            gx = bx if sgn > 0 else bx - 170
            side = "left=1;right=0;" if sgn > 0 else "left=0;right=1;"
            cells.append(f'<mxCell id="n{i}" value="{txt}" style="shape=partialRectangle;top=1;bottom=1;{side}'
                         f'fillColor=none;html=1;align={"left" if sgn > 0 else "right"};spacingLeft=6;{base}" vertex="1" parent="1">'
                         f'<mxGeometry x="{gx:.1f}" y="{y - hh / 2:.1f}" width="170" height="{hh:.1f}" as="geometry"/></mxCell>')
            cells.append(f'<mxCell id="nl{i}" style="endArrow=none;dashed=1;html=1;strokeColor=#000000;" edge="1" parent="1">'
                         f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x + sgn * w / 2:.1f}" y="{y:.1f}" as="sourcePoint"/>'
                         f'<mxPoint x="{bx:.1f}" y="{y:.1f}" as="targetPoint"/></mxGeometry></mxCell>')
        xml = ('<mxfile host="OptiLab gost.py"><diagram id="{0}" name="{1}"><mxGraphModel dx="800" dy="800" grid="0" '
               'gridSize="10" page="1" pageScale="1" pageWidth="827" pageHeight="1169"><root>{2}</root></mxGraphModel>'
               '</diagram></mxfile>').format(self.name, escape(self.title), "".join(cells))
        (OUT / f"{self.name}.drawio").write_text(xml, encoding="utf-8")

    def save(self):
        self.render()
        self.drawio()
        return self


# =================================================================== схемы

# Названия детальных схем. Предопределённый процесс на схеме верхнего уровня подписан
# ровно так же, как называется детальная схема (заголовок «Схема N. <название>»).
NAME = {
    1: "Этап 1. Размещение складов: дифференциальная эволюция",
    2: "Этап 2. Подвоз: двухфазный симплекс-метод",
    "2а": "Симплекс-итерации",
    3: "Этап 3. Партии пополнения: метод Лагранжа",
    4: "Этап 4. Рейсы с учётом случайного спроса",
    5: "Имитация отжига для рейсов",
    6: "Муравьиный алгоритм для рейсов",
    "6а": "Разбиение на рейсы (split)",
    7: "Этап 5. Время выезда: метод ломаных",
}


def title(k):
    return f"Схема {k}. {NAME[k]}"



def scheme0():
    d = Diagram("scheme0_overall", "Схема 0. Общая схема решения задачи доставки")
    d.n("s", "term", "Начало", 0, 0)
    d.n("in", "data", "Ввод: входной файл JSON", 0, 1)
    d.n("val", "proc", "Проверка входных данных (типы, диапазоны, совместность)", 0, 2)
    d.n("d1", "dec", "Есть ошибки?", 0, 3)
    d.n("err", "doc", "Сообщения об ошибках", 1.25, 3)
    d.n("e1", "term", "Конец", 1.25, 4)
    d.n("p1", "pred", NAME[1], 0, 4, 1.45)
    d.n("p2", "pred", NAME[2], 0, 5, 1.45)
    d.n("d2", "dec", "Решение ЛП найдено?", 0, 6)
    d.n("err2", "doc", "Задача несовместна", 1.25, 6)
    d.n("e2", "term", "Конец", 1.25, 7)
    d.n("p3", "pred", NAME[3], 0, 7, 1.45)
    d.n("p4", "pred", NAME[4], 0, 8, 1.45)
    d.n("p5", "pred", NAME[7], 0, 9, 1.45)
    d.n("chk", "proc", "Проверка всех ограничений, итог затрат", 0, 10)
    d.n("out", "doc", "result.json, log.txt, графики", 0, 11)
    d.n("e", "term", "Конец", 0, 12)
    for a, b in [("s", "in"), ("in", "val"), ("val", "d1"), ("p1", "p2"), ("p2", "d2"), ("p3", "p4"),
                 ("p4", "p5"), ("p5", "chk"), ("chk", "out"), ("out", "e"), ("err", "e1"), ("err2", "e2")]:
        d.e(a, b)
    d.e("d1", "err", "right", "left", "да")
    d.e("d1", "p1", label="нет")
    d.e("d2", "err2", "right", "left", "нет")
    d.e("d2", "p3", label="да")
    d.note("p1", "Метаэвристики (DE и др.): F1 негладкая, многоэкстремальная", "left", 0.95)
    d.note("p4", "Отжиг или муравьи; разбиение на рейсы — схема Беллмана", "left", 0.95)
    return d.save()


def scheme1():
    d = Diagram("scheme1_de", title(1))
    d.n("s", "term", "Начало", 0, 0)
    d.n("in", "data", "Ввод: F1, границы, NP, F, CR, бюджет, seed", 0, 1)
    d.n("init", "proc", "Случайная популяция x_1..x_NP, вычислить F1(x_i)", 0, 2)
    d.n("loop", "prep", "i = 1, NP", 0, 3)
    d.n("mut", "proc", "r1, r2, r3 ≠ i;\nv = x_r1 + F·(x_r2 − x_r3)", 0, 4)
    d.n("cx", "proc", "u_k = v_k с вероятностью CR, иначе x_ik; отражение от границ", 0, 5)
    d.n("ev", "proc", "Вычислить F1(u)", 0, 6)
    d.n("dec", "dec", "F1(u) ≤ F1(x_i)?", 0, 7)
    d.n("rep", "proc", "x_i := u", 1.15, 7)
    d.n("c", "conn", "1", 0, 8)
    d.n("bud", "dec", "Бюджет исчерпан?", 0, 9)
    d.n("out", "data", "Вывод: лучшая точка (склады), F1", 0, 10)
    d.n("e", "term", "Конец", 0, 11)
    for a, b in [("s", "in"), ("in", "init"), ("init", "loop"), ("loop", "mut"), ("mut", "cx"), ("cx", "ev"),
                 ("ev", "dec"), ("out", "e")]:
        d.e(a, b)
    d.e("dec", "rep", "right", "left", "да")
    d.e("dec", "c", label="нет")
    d.e("rep", "c", "bottom", "right")
    d.e("c", "loop", "left", "left", vx=-0.85)
    d.e("loop", "bud", "right", "top", vx=1.75)
    d.e("bud", "loop", "left", "left", "нет", vx=-1.15)
    d.e("bud", "out", label="да")
    d.note("in", "F1 — затраты сети (1) со штрафом за запретные зоны (4)", "right", 1.0)
    return d.save()


def scheme2():
    d = Diagram("scheme2_simplex", title(2))
    d.n("s", "term", "Начало", 0, 0)
    d.n("in", "data", "Ввод: c, A, b, знаки ограничений", 0, 1)
    d.n("can", "proc", "Сделать b ≥ 0; добавить балансовые переменные", 0, 2)
    d.n("d1", "dec", "Есть строки без базиса?", 0, 3)
    d.n("art", "proc", "Ввести искусственные переменные; цель: min их суммы", 1.2, 3)
    d.n("ph1", "pred", NAME["2а"], 1.2, 4, 1.3)
    d.n("d2", "dec", "Минимум суммы > 0?", 1.2, 5)
    d.n("inf", "doc", "Нет допустимых решений", 2.35, 5)
    d.n("e1", "term", "Конец", 2.35, 6)
    d.n("drop", "proc", "Вывести искусственные из базиса", 1.2, 6)
    d.n("c", "conn", "1", 0, 7)
    d.n("ph2", "pred", NAME["2а"], 0, 8, 1.3)
    d.n("d3", "dec", "Цель ограничена?", 0, 9)
    d.n("unb", "doc", "Цель не ограничена", 1.2, 9)
    d.n("e2", "term", "Конец", 1.2, 10)
    d.n("out", "doc", "x*, затраты, теневые цены", 0, 10)
    d.n("e", "term", "Конец", 0, 11)
    for a, b in [("s", "in"), ("in", "can"), ("can", "d1"), ("art", "ph1"), ("ph1", "d2"), ("inf", "e1"),
                 ("c", "ph2"), ("ph2", "d3"), ("unb", "e2"), ("out", "e")]:
        d.e(a, b)
    d.e("d1", "art", "right", "left", "да")
    d.e("d1", "c", label="нет")
    d.e("d2", "inf", "right", "left", "да")
    d.e("d2", "drop", label="нет")
    d.e("drop", "c", "bottom", "right")
    d.e("d3", "unb", "right", "left", "нет")
    d.e("d3", "out", label="да")
    d.note("ph1", "фаза 1: цель — сумма искусственных переменных", "left", 1.25)
    d.note("ph2", "фаза 2: исходная цель F2", "right", 1.05)
    return d.save()


def scheme2a():
    d = Diagram("scheme2a_simplex_iter", title("2а"))
    d.n("s", "term", "Вход", 0, 0)
    d.n("d1", "dec", "Все оценки Δ_j ≥ 0?", 0, 1)
    d.n("opt", "proc", "Признак: оптимум найден", 1.3, 1)
    d.n("e1", "term", "Выход", 1.3, 2)
    d.n("col", "proc", "Ведущий столбец: первый j с Δ_j < 0", 0, 2)
    d.n("d2", "dec", "Есть a_ij > 0 в столбце j?", 0, 3)
    d.n("unb", "proc", "Признак: цель не ограничена", 2.45, 3)
    d.n("e2", "term", "Выход", 2.45, 4)
    d.n("row", "proc", "Ведущая строка: min b_i / a_ij (при равенстве — меньший индекс базиса)", 0, 4)
    d.n("piv", "proc", "Жорданово исключение; обновить базис", 0, 5)
    for a, b in [("s", "d1"), ("col", "d2"), ("row", "piv"), ("opt", "e1"), ("unb", "e2")]:
        d.e(a, b)
    d.e("d1", "opt", "right", "left", "да")
    d.e("d1", "col", label="нет")
    d.e("d2", "unb", "right", "left", "нет")
    d.e("d2", "row", label="да")
    d.e("piv", "d1", "bottom", "top", vx=-0.75)
    return d.save()


def scheme3():
    d = Diagram("scheme3_lagrange", title(3))
    d.n("s", "term", "Начало", 0, 0)
    d.n("in", "data", "Ввод: D_j, K_j, h, p, B, ε", 0, 1)
    d.n("w", "proc", "Q_j⁰ = √(2K_jD_j / h) — партии Уилсона", 0, 2)
    d.n("d1", "dec", "p·ΣQ_j⁰/2 ≤ B?", 0, 3)
    d.n("in0", "proc", "λ = 0, Q_j = Q_j⁰: ограничение неактивно", -1.25, 4)
    d.n("br", "proc", "λ_hi := 2λ_hi, пока g(λ_hi) > 0; λ_lo := 0", 0, 4)
    d.n("mid", "proc", "λ := (λ_lo + λ_hi)/2", 0, 5)
    d.n("d2", "dec", "|g(λ)| ≤ ε·B?", 0, 6)
    d.n("upd", "proc", "Если g(λ) > 0, то λ_lo := λ, иначе λ_hi := λ", 1.25, 6)
    d.n("nw", "proc", "λ := λ − g(λ)/g′(λ); вне [λ_lo, λ_hi] — середина", 1.25, 7)
    d.n("q", "proc", "Q_j = √(2K_jD_j / (h + λp))", 0, 7)
    d.n("c", "conn", "1", 0, 8)
    d.n("out", "data", "Вывод: Q_j, λ, затраты", 0, 9)
    d.n("e", "term", "Конец", 0, 10)
    for a, b in [("s", "in"), ("in", "w"), ("w", "d1"), ("br", "mid"), ("mid", "d2"), ("upd", "nw"), ("q", "c"),
                 ("c", "out"), ("out", "e")]:
        d.e(a, b)
    d.e("d1", "in0", "left", "top", "да")
    d.e("d1", "br", label="нет")
    d.e("d2", "q", label="да")
    d.e("d2", "upd", "right", "left", "нет")
    d.e("nw", "d2", "right", "top", vx=2.05, vy=None)
    d.e("in0", "c", "bottom", "left")
    d.note("br", "g(λ) = p·ΣQ_j(λ)/2 − B убывает по λ", "right", 1.0)
    return d.save()


def scheme4():
    d = Diagram("scheme4_routes", title(4))
    d.n("s", "term", "Начало", 0, 0)
    d.n("in", "data", "Ввод: склады, ПВЗ, Q, спрос (min, μ, max), принцип, N_ξ, метод", 0, 1)
    d.n("gen", "proc", "Сгенерировать N_ξ сценариев спроса (seed)", 0, 2)
    d.n("lp", "prep", "Для каждого плана q ∈ {μ(1+α)} ∪ {q_max}", 0, 3)
    d.n("lw", "prep", "Для каждого склада j", 0, 4)
    d.n("dm", "dec", "Метод этапа 4 — отжиг?", 0, 5)
    d.n("sa", "pred", NAME[5], 0, 6, 1.25)
    d.n("aco", "pred", NAME[6], 1.3, 5, 1.25)
    d.n("c", "conn", "1", 0, 7)
    d.n("rec", "proc", "Затраты возвратов на склад по N_ξ сценариям (15)", 0, 8)
    d.n("agg", "proc", "E[затраты], худший сценарий, P(возврата) плана", 2.45, 4)
    d.n("sel", "proc", "Выбрать план по принципу: min E[F] / q_max / μ", 0, 9.3)
    d.n("chk", "proc", "Проверить: каждый ПВЗ один раз, загрузка ≤ Q", 0, 10.3)
    d.n("out", "data", "Вывод: рейсы, затраты, сравнение принципов", 0, 11.3)
    d.n("e", "term", "Конец", 0, 12.3)
    for a, b in [("s", "in"), ("in", "gen"), ("gen", "lp"), ("lp", "lw"), ("lw", "dm"), ("sa", "c"), ("c", "rec"),
                 ("sel", "chk"), ("chk", "out"), ("out", "e")]:
        d.e(a, b)
    d.e("dm", "sa", label="да")
    d.e("dm", "aco", "right", "left", "нет")
    d.e("aco", "c", "bottom", "right")
    d.e("rec", "lw", "bottom", "left", vx=-0.75)
    d.e("lw", "agg", "right", "left")
    d.e("agg", "lp", "top", "right")
    d.e("lp", "sel", "left", "left", vx=-1.15)
    return d.save()


def scheme5():
    d = Diagram("scheme5_sa", title(5))
    d.n("s", "term", "Начало", 0, 0)
    d.n("in", "data", "Ввод: ПВЗ, спрос q, Q, бюджет, p0, seed", 0, 1)
    d.n("x0", "proc", "x — случайная перестановка ПВЗ; c(x) = split(x)", 0, 2)
    d.n("t0", "proc", "T0 по пробным ходам: доля p0 ухудшений принимается", 0, 3)
    d.n("bud", "dec", "Бюджет исчерпан?", 0, 4)
    d.n("loop", "prep", "k = 1, m", 0, 5)
    d.n("mv", "proc", "y — случайный ход: разворот, обмен или вставка", 0, 6)
    d.n("sp", "pred", NAME["6а"], 0, 7, 1.25)
    d.n("acc", "dec", "Δ = c(y) − c(x) ≤ 0 или r < e^(−Δ/T)?", 0, 8, 1.25)
    d.n("set", "proc", "x := y; запомнить рекорд", 1.25, 8)
    d.n("c", "conn", "1", 0, 9)
    d.n("cool", "proc", "T := q·T", 1.6, 5)
    d.n("out", "data", "Вывод: лучшая перестановка, рейсы, затраты", -1.25, 5)
    d.n("e", "term", "Конец", -1.25, 6)
    for a, b in [("s", "in"), ("in", "x0"), ("x0", "t0"), ("t0", "bud"), ("loop", "mv"), ("mv", "sp"),
                 ("sp", "acc"), ("out", "e")]:
        d.e(a, b)
    d.e("bud", "loop", label="нет")
    d.e("bud", "out", "left", "top", "да")
    d.e("acc", "set", "right", "left", "да")
    d.e("acc", "c", label="нет")
    d.e("set", "c", "bottom", "right")
    d.e("c", "loop", "left", "left", vx=-0.62)
    d.e("loop", "cool", "right", "left")
    d.e("cool", "bud", "top", "right", vy=3.55)
    d.note("sp", "вычисляет стоимость c(y) перестановки y", "right", 1.05)
    return d.save()


def scheme6():
    d = Diagram("scheme6_aco", title(6))
    d.n("s", "term", "Начало", 0, 0)
    d.n("in", "data", "Ввод: ПВЗ, d_ij, q, Q, α, β, ρ, m, бюджет", 0, 1)
    d.n("tau", "proc", "τ_ij := τ0 на всех рёбрах", 0, 2)
    d.n("bud", "dec", "Бюджет исчерпан?", 0, 3)
    d.n("ant", "prep", "Муравей a = 1, m", 0, 4)
    d.n("build", "proc", "Из склада: следующий ПВЗ с вероятностью ~ τ^α·(1/d)^β", 0, 5)
    d.n("sp", "pred", NAME["6а"], 0, 6, 1.25)
    d.n("evap", "proc", "τ := (1 − ρ)τ; +1/c_a на рёбра муравьёв, +e/c* — лучшему", 1.35, 4)
    d.n("out", "data", "Вывод: лучшая перестановка, рейсы", -1.25, 4)
    d.n("e", "term", "Конец", -1.25, 5)
    for a, b in [("s", "in"), ("in", "tau"), ("tau", "bud"), ("ant", "build"), ("build", "sp"), ("out", "e")]:
        d.e(a, b)
    d.e("bud", "ant", label="нет")
    d.e("bud", "out", "left", "top", "да")
    d.e("sp", "ant", "bottom", "left", vx=-0.65)
    d.e("ant", "evap", "right", "left")
    d.e("evap", "bud", "top", "right", vy=2.55)
    d.note("sp", "вычисляет стоимость c_a перестановки муравья", "right", 1.0)
    return d.save()


def scheme6a():
    d = Diagram("scheme6a_split", title("6а"))
    d.n("s", "term", "Вход", 0, 0)
    d.n("i0", "proc", "V(0) = 0; V(k) = ∞, k = 1..n", 0, 1)
    d.n("li", "prep", "i = 0, n − 1", 0, 2)
    d.n("lk", "prep", "k = i + 1, n", 0, 3)
    d.n("ld", "dec", "q_(p_(i+1)) + … + q_(p_k) ≤ Q?", 0, 4, 1.2)
    d.n("rel", "proc", "V(k) := min(V(k), V(i) + c_fix + c_км·длина рейса p_(i+1)..p_k)", 0, 5, 1.25)
    d.n("c", "conn", "1", 0, 6)
    d.n("back", "proc", "Рейсы — по указателям от V(n) к V(0)", -1.35, 2)
    d.n("out", "data", "Вывод: V(n), рейсы", -1.35, 3)
    d.n("e", "term", "Выход", -1.35, 4)
    for a, b in [("s", "i0"), ("i0", "li"), ("li", "lk"), ("lk", "ld"), ("rel", "c"), ("back", "out"), ("out", "e")]:
        d.e(a, b)
    d.e("ld", "rel", label="да")
    d.e("ld", "li", "right", "right", "нет", vx=0.9)
    d.e("lk", "li", "right", "right", vx=0.9)
    d.e("c", "lk", "left", "left", vx=-0.62)
    d.e("li", "back", "left", "right")
    d.note("rel", "V(k) — минимальные затраты обслуживания первых k ПВЗ перестановки", "right", 1.1)
    return d.save()


def scheme7():
    d = Diagram("scheme7_piyavsky", title(7))
    d.n("s", "term", "Начало", 0, 0)
    d.n("in", "data", "Ввод: f(t), [a, b], ε, r", 0, 1)
    d.n("init", "proc", "Испытания в 5 точках отрезка, упорядочить по t", 0, 2)
    d.n("L", "proc", "L = r·max |f_(i+1) − f_i| / (t_(i+1) − t_i)", 0, 3)
    d.n("v", "proc", "Вершины ломаной: t*_i, p*_i = (f_i + f_(i+1))/2 − L(t_(i+1) − t_i)/2", 0, 4, 1.25)
    d.n("k", "proc", "k = argmin p*_i", 0, 5)
    d.n("dec", "dec", "f_best − p*_k ≤ ε?", 0, 6)
    d.n("new", "proc", "Испытание в t*_k = (t_k + t_(k+1))/2 + (f_k − f_(k+1))/(2L)", 1.3, 6, 1.25)
    d.n("out", "data", "Вывод: t*, f(t*), нижняя оценка, число итераций", 0, 7)
    d.n("e", "term", "Конец", 0, 8)
    for a, b in [("s", "in"), ("in", "init"), ("init", "L"), ("L", "v"), ("v", "k"), ("k", "dec"), ("out", "e")]:
        d.e(a, b)
    d.e("dec", "out", label="да")
    d.e("dec", "new", "right", "left", "нет")
    d.e("new", "L", "top", "right")
    d.note("dec", "гарантия точности ε при L не меньше константы Липшица", "left", 1.25)
    return d.save()


def scheme_decomposition():
    """Схема декомпозиции (этап в): не схема алгоритма, а схема подзадач, методов и данных."""
    d = Diagram("decomposition", "Схема декомпозиции: подзадачи, методы, входы и выходы")
    W, H = 2.25, 1.55
    d.n("in", "doc", "Входной файл delivery.json: ПВЗ и спрос, РЦ, тарифы, аренда, зоны, машины, расписание", 0, 0, W, 1.1)
    d.n("p1", "proc", "1. Размещение складов. Метод: дифференциальная эволюция. Вход: ПВЗ, μ, аренда, зоны, РЦ. "
                     "Выход: склады w_j, закрепление I_j, спрос складов b_j", 0, 1.45, W, H)
    d.n("p2", "proc", "2. Подвоз из РЦ. Метод: симплекс-метод. Вход: w_j, b_j, мощности a_s, тариф. "
                     "Выход: потоки x_sj, затраты F2, теневые цены", 0, 3.05, W, H)
    d.n("p3", "proc", "3. Партии пополнения. Метод: множители Лагранжа. Вход: D_j = N·b_j, K_j по x_sj, h, p, B. "
                     "Выход: партии Q_j, λ, затраты F3", 0, 4.65, W, H)
    d.n("p4", "proc", "4. Рейсы. Метод: отжиг (муравьи — сравнение) + split по Беллману. Вход: w_j, I_j, "
                     "спрос (min, μ, max), Q. Выход: рейсы, E[F4]", 1.55, 3.05, W, H)
    d.n("p5", "proc", "5. Время выезда. Метод: метод ломаных. Вход: длина ℓ_r и число ПВЗ n_r каждого рейса. "
                     "Выход: t_r, затраты F5", 1.55, 4.65, W, H)
    d.n("out", "doc", "Итог: F = аренда + F2 + F3/N + F4 + ΣF5, проверки ограничений → result.json, log.txt",
        0.78, 6.2, 2.6, 1.1)
    for a, b in [("in", "p1"), ("p1", "p2"), ("p2", "p3")]:
        d.e(a, b)
    d.e("p1", "p4", "right", "top")
    d.e("p4", "p5")
    d.e("p3", "out", "bottom", "top")
    d.e("p5", "out", "bottom", "top")
    return d.save()


if __name__ == "__main__":
    for f in (scheme0, scheme1, scheme2, scheme2a, scheme3, scheme4, scheme5, scheme6, scheme6a, scheme7,
              scheme_decomposition):
        print(f().name)
