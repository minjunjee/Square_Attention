"""Drawing kit for the 0.7 structure diagrams (dashboard/figs/0.7_*.svg).

Coordinates are in points with y pointing down, so a font size in pt and a box size share one unit.
Text is written as glyph paths (svg.fonttype = path): the SVG looks the same in every browser, with no font fallback.
`check()` measures every text with the real renderer and fails on overlaps, text outside the canvas, and
text that does not fit inside the box it was declared to sit in.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle

plt.rcParams.update({
    "font.family": "Pretendard", "font.size": 8.5, "mathtext.fontset": "stix",
    "svg.fonttype": "path", "svg.hashsalt": "sq07", "axes.unicode_minus": False,
})

INK, SUB, MUTE = "#1b1f24", "#555b66", "#868c96"
EDGE, FILL, ARW = "#a3a9b2", "#f1f2f4", "#6f7680"
OR, ORF = "#d9480f", "#fdede4"
BL, BLF = "#3b5bdb", "#e9eefd"
LW = 0.75


class Fig:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
        self.fig.patch.set_facecolor("white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.axis("off")
        self.texts, self.inside = [], []

    # ---- primitives
    def rect(self, x, y, w, h, fc="white", ec=EDGE, lw=LW, ls="-", z=1):
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, joinstyle="miter"))
        return (x, y, w, h)

    def text(self, x, y, s, size=8.5, c=INK, w="normal", ha="left", va="center", box=None, z=6, pad=2.0):
        t = self.ax.text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, zorder=z)
        self.texts.append(t)
        if box is not None:
            self.inside.append((t, box, pad))
        return t

    def line(self, pts, c=ARW, lw=LW, ls="-", z=3):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=c, lw=lw, ls=ls, solid_capstyle="butt", solid_joinstyle="miter", zorder=z)

    def arrow(self, pts, c=ARW, lw=LW, head=4.6, hw=1.9, z=3):
        """Polyline whose last segment ends in a filled triangular head touching the last point."""
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        L = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        bx, by = x1 - ux * head, y1 - uy * head
        self.line(list(pts[:-1]) + [(bx, by)], c=c, lw=lw, z=z)
        self.ax.add_patch(Polygon([(x1, y1), (bx - uy * hw, by + ux * hw), (bx + uy * hw, by - ux * hw)],
                                  closed=True, fc=c, ec="none", zorder=z))

    def dot(self, x, y, r, fc, ec="none", lw=LW, z=4):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))

    def bracket(self, x, y0, y1, tick=4.0, c=ARW, lw=LW, side="right"):
        """Vertical bracket at x from y0 to y1 whose ticks point back toward the content (left)."""
        d = -tick if side == "right" else tick
        self.line([(x + d, y0), (x, y0), (x, y1), (x + d, y1)], c=c, lw=lw)

    def hbracket(self, x0, x1, y, tick=3.5, c=ARW, lw=LW):
        """Horizontal bracket under content: ticks point up."""
        self.line([(x0, y - tick), (x0, y), (x1, y), (x1, y - tick)], c=c, lw=lw)

    # ---- checks
    def _bbox(self, t, r):
        bb = t.get_window_extent(renderer=r)
        inv = self.ax.transData.inverted()
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    def check(self, name):
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        bbs = [(t, self._bbox(t, r)) for t in self.texts if t.get_text().strip()]
        bad = []
        for t, (x0, y0, x1, y1) in bbs:
            if x0 < 1 or y0 < 1 or x1 > self.W - 1 or y1 > self.H - 1:
                bad.append(f"outside canvas: {t.get_text()!r} {x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}")
        for i in range(len(bbs)):
            for j in range(i + 1, len(bbs)):
                a, b = bbs[i][1], bbs[j][1]
                if a[0] < b[2] - 0.3 and b[0] < a[2] - 0.3 and a[1] < b[3] - 0.3 and b[1] < a[3] - 0.3:
                    bad.append(f"overlap: {bbs[i][0].get_text()!r} x {bbs[j][0].get_text()!r}")
        for t, (bx, by, bw, bh), pad in self.inside:
            x0, y0, x1, y1 = self._bbox(t, r)
            if x0 < bx + pad or x1 > bx + bw - pad or y0 < by + 0.8 or y1 > by + bh - 0.8:
                bad.append(f"not inside its box: {t.get_text()!r} text {x0:.1f}..{x1:.1f},{y0:.1f}..{y1:.1f} box {bx},{by},{bw},{bh}")
        print(f"{name}: {len(bbs)} texts, {'OK' if not bad else str(len(bad)) + ' problems'}")
        for b in bad:
            print("   ", b)
        return not bad

    def width(self, s, size=8.5, w="normal"):
        t = self.ax.text(0, 0, s, fontsize=size, fontweight=w)
        self.fig.canvas.draw()
        x0, _, x1, _ = self._bbox(t, self.fig.canvas.get_renderer())
        t.remove()
        return x1 - x0

    def save(self, path):
        self.fig.savefig(path, format="svg", facecolor="white", metadata={"Date": None})
        plt.close(self.fig)
