"""The printable mat: where every point, slot and marker is, and the A3 drawing as SVG and PDF.

Mat coordinates are millimetres with the origin at the arm's turning axis (the shoulder_pan axis, as the SDK's
SO-101 kinematics place it), x straight ahead from the arm and y to the arm's left, as the SDK's planner uses
them. The arm calibration (two corners, typed nudges) turns a mat point into a table point for the planner.

You sit across the board from the arm. Columns A to G run from your left to your right, rows 1 to 7 from your
side to the arm's side, and every printed word reads from your side.

The board's near edge is ``NEAR_EDGE_MM`` from the turning axis. The proposal for this app put it about
160 mm out; the SDK's planner refuses the far row there (the gripper can't point straight down that far
out), so it was moved in to 115 mm, the middle of the range where every motion passes, the calibration's
10 mm nudges at the corners included (110 to 120 mm, measured on 2026-12-14).

Run as a script, it checks every point and slot with the SDK's planner and writes the drawings only if all
pass: ``python modules/mat.py --out <folder>`` (from the app folder, with monorobot installed).
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

SIZE = 7                    # points per side
PITCH_MM = 25.0
NEAR_EDGE_MM = 115.0        # the board's row nearest the arm (row 7), from the turning axis
HALF_MM = PITCH_MM * (SIZE - 1) / 2.0
COLUMNS = "ABCDEFG"

PIECE_MM = (12.0, 30.0)     # a piece: about 12 mm across and 30 mm tall
RING_MM = 7.0               # the printed ring at each point and slot: a piece stands inside it
SLOT_RING_MM = 8.0

# The supply rack: 15 slots in two columns beside the board, picked in this order.
RACK_Y_MM = 110.0
RACK: tuple[tuple[float, float], ...] = (
    tuple((70.0 + PITCH_MM * k, RACK_Y_MM) for k in range(8))
    + tuple((70.0 + PITCH_MM * k, -RACK_Y_MM) for k in range(7))
)

# The four ArUco markers (4x4, ids 0 to 3), each MARKER_MM across including its black border. The camera finds
# them and maps the mat into the picture. Bits from row 0 (the side toward +y) down, 1 is white. The two on the
# arm's side sit 55 mm behind the board's last row, so pieces there (seen from your side) don't hide them.
MARKER_MM = 28.0
MARKERS: dict[int, tuple[float, float]] = {0: (60.0, 78.0), 1: (60.0, -78.0), 2: (312.0, 78.0), 3: (312.0, -78.0)}
MARKER_BITS: dict[int, tuple[str, ...]] = {
    0: ("1011", "0101", "0011", "0010"),
    1: ("0000", "1111", "1001", "1010"),
    2: ("0011", "0011", "0010", "1101"),
    3: ("1001", "1001", "0100", "0110"),
}

# The arm's base, from the SDK's SO-101 model (base_so101_v2.stl, measured 2026-12-14), around the turning axis.
BASE_MM = ((-61.2, -55.5), (25.8, 55.5))

# A3 landscape: 420 mm along x, 297 mm along y.
PAGE_MM = (420.0, 297.0)
PAGE_X0 = -75.0             # the mat's x at the page's edge on the arm's side
PAGE_Y0 = -148.5            # the mat's y at the page's edge on the arm's right

MAT_NAME = "gomoku-mat-A3"


# --------------------------------------------------------------------------- points


def point_name(row: int, col: int) -> str:
    """``(row, col)`` from 0 as the board's name: row 0 is row 1 (your side), col 0 is column A (your left)."""
    return f"{COLUMNS[col]}{row + 1}"


_POINT = re.compile(r"^([a-g])\s*([1-7])$", re.I)


def parse_point(text: str) -> tuple[int, int] | None:
    """``"d4"`` (any case, a space allowed) as ``(row, col)`` from 0; None for anything else."""
    m = _POINT.match(text.strip())
    if m is None:
        return None
    return int(m.group(2)) - 1, COLUMNS.index(m.group(1).upper())


def point_mm(row: int, col: int) -> tuple[float, float]:
    """A point's mat position: row 1 is the furthest from the arm."""
    return NEAR_EDGE_MM + PITCH_MM * (SIZE - 1 - row), -HALF_MM + PITCH_MM * col


def all_points() -> list[tuple[int, int]]:
    return [(r, c) for r in range(SIZE) for c in range(SIZE)]


CORNERS: tuple[tuple[int, int], tuple[int, int]] = ((0, 0), (SIZE - 1, SIZE - 1))   # A1 and G7, for the calibration


def marker_corners_mm(marker_id: int) -> list[tuple[float, float]]:
    """A marker's four corners in the order a detector gives them: its top left, top right, bottom right and
    bottom left, as printed (its top toward +y, its left toward the arm)."""
    x, y = MARKERS[marker_id]
    h = MARKER_MM / 2.0
    return [(x - h, y + h), (x + h, y + h), (x + h, y - h), (x - h, y - h)]


# --------------------------------------------------------------------------- the drawing


@dataclass(frozen=True)
class Line:
    a: tuple[float, float]
    b: tuple[float, float]
    width: float = 0.4
    gray: float = 0.55
    dash: bool = False


@dataclass(frozen=True)
class Rect:
    low: tuple[float, float]           # the corner with the smallest x and y
    size: tuple[float, float]
    fill: float | None = None          # a gray level, or None for an outline
    width: float = 0.4
    gray: float = 0.0
    dash: bool = False


@dataclass(frozen=True)
class Circle:
    centre: tuple[float, float]
    r: float
    fill: float | None = None
    width: float = 0.35
    gray: float = 0.45


@dataclass(frozen=True)
class Text:
    at: tuple[float, float]            # the middle of the line's baseline
    size: float
    words: str


TITLE = (
    "Gomoku Player mat: 7x7 points, 25 mm apart",
    "Print on A3 at 100% (actual size), not fit to page.",
    "Check it: the bar on the other side is 100 mm.",
    "Stand the arm's base on its outline. Keep the mat flat.",
    "Your pieces: about 12 mm across, 30 mm tall.",
    "The arm's pieces go in the numbered slots, 1 first.",
)


def drawing() -> list[Line | Rect | Circle | Text]:
    """Everything on the mat, in drawing order, in mat millimetres."""
    out: list[Line | Rect | Circle | Text] = []
    # the arm's base and its turning axis
    (x0, y0), (x1, y1) = BASE_MM
    out.append(Rect((x0, y0), (x1 - x0, y1 - y0), None, 0.5, 0.2, dash=True))
    out += [Line((-6.0, 0.0), (6.0, 0.0), 0.3, 0.2), Line((0.0, -6.0), (0.0, 6.0), 0.3, 0.2)]
    out.append(Text((-30.0, 0.0), 4.0, "The arm's base"))
    out.append(Text((-24.0, 0.0), 2.8, "(SO-101) stands here"))
    # the board: lines, then a white ring at each point over them
    far_x, near_x = point_mm(0, 0)[0], point_mm(SIZE - 1, 0)[0]
    for k in range(SIZE):
        y = -HALF_MM + PITCH_MM * k
        x = NEAR_EDGE_MM + PITCH_MM * k
        out.append(Line((near_x, y), (far_x, y)))
        out.append(Line((x, -HALF_MM), (x, HALF_MM)))
    for r, c in all_points():
        out.append(Circle(point_mm(r, c), RING_MM, fill=1.0))
    for c in range(SIZE):
        out.append(Text((far_x + 18.0, point_mm(0, c)[1]), 5.0, COLUMNS[c]))
    for r in range(SIZE):
        out.append(Text((point_mm(r, 0)[0] + 1.8, -HALF_MM - 15.0), 5.0, str(r + 1)))
    # the rack
    for n, (x, y) in enumerate(RACK, start=1):
        out.append(Circle((x, y), SLOT_RING_MM, fill=1.0, width=0.5, gray=0.2))
        out.append(Text((x + 1.5, y + (14.0 if y > 0 else -14.0)), 4.0, str(n)))
    out.append(Text((272.0, RACK_Y_MM), 3.0, "The arm's pieces"))
    out.append(Text((247.0, -RACK_Y_MM), 3.0, "The arm's pieces"))
    # the markers: a white margin, the black square, then the white bits
    for marker_id, (x, y) in MARKERS.items():
        h = MARKER_MM / 2.0
        cell = MARKER_MM / 6.0
        out.append(Rect((x - h - cell, y - h - cell), (MARKER_MM + 2 * cell, MARKER_MM + 2 * cell), 1.0, 0.0))
        out.append(Rect((x - h, y - h), (MARKER_MM, MARKER_MM), 0.0, 0.0))
        for i, row in enumerate(MARKER_BITS[marker_id]):
            for j, bit in enumerate(row):
                if bit == "1":
                    # row i runs down from the marker's top (+y), column j from its left (toward the arm, -x)
                    out.append(Rect((x - h + cell * (1 + j), y + h - cell * (2 + i)), (cell, cell), 1.0, 0.0))
    # the title and the 100 mm bar
    for i, words in enumerate(TITLE):
        out.append(Text((-58.0 + 5.5 * i, 102.0), 2.8 if i else 3.6, words))
    out.append(Line((-50.0, -128.0), (50.0, -128.0), 0.8, 0.0))
    out += [Line((v, -132.0), (v, -124.0), 0.5, 0.0) for v in (-50.0, 50.0)]
    out.append(Text((-30.0, -100.0), 4.0, "100 mm"))
    out.append(Text((-24.0, -100.0), 2.8, "(measure the bar)"))
    return out


def _page_xy(p: Sequence[float]) -> tuple[float, float]:
    """Mat millimetres as page millimetres from the page's bottom left (the PDF's way round)."""
    return float(p[0]) - PAGE_X0, float(p[1]) - PAGE_Y0


def _text_width(words: str, size: float) -> float:
    return 0.52 * size * len(words)       # Helvetica, roughly: only centres the words


def svg() -> str:
    """The mat as an SVG, 420 x 297 mm."""
    w, h = PAGE_MM

    def uv(p: Sequence[float]) -> tuple[float, float]:
        x, y = _page_xy(p)
        return round(x, 3), round(h - y, 3)

    def gray(g: float) -> str:
        v = round(255 * g)
        return f"rgb({v},{v},{v})"

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:g}mm" height="{h:g}mm" viewBox="0 0 {w:g} {h:g}">',
             f"<title>{TITLE[0]}</title>", f'<rect x="0" y="0" width="{w:g}" height="{h:g}" fill="white"/>']
    for item in drawing():
        if isinstance(item, Line):
            (ax, ay), (bx, by) = uv(item.a), uv(item.b)
            dash = ' stroke-dasharray="2 1.5"' if item.dash else ""
            parts.append(f'<line x1="{ax}" y1="{ay}" x2="{bx}" y2="{by}" stroke="{gray(item.gray)}" '
                         f'stroke-width="{item.width}"{dash}/>')
        elif isinstance(item, Rect):
            ux, vy = uv((item.low[0], item.low[1] + item.size[1]))
            fill = gray(item.fill) if item.fill is not None else "none"
            stroke = "none" if item.fill is not None else gray(item.gray)
            dash = ' stroke-dasharray="2 1.5"' if item.dash else ""
            parts.append(f'<rect x="{ux}" y="{vy}" width="{item.size[0]:g}" height="{item.size[1]:g}" fill="{fill}" '
                         f'stroke="{stroke}" stroke-width="{item.width}"{dash}/>')
        elif isinstance(item, Circle):
            cx, cy = uv(item.centre)
            fill = gray(item.fill) if item.fill is not None else "none"
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="{item.r:g}" fill="{fill}" stroke="{gray(item.gray)}" '
                         f'stroke-width="{item.width}"/>')
        else:
            x, y = uv(item.at)
            words = item.words.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            parts.append(f'<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" font-size="{item.size:g}" '
                         f'text-anchor="middle" transform="rotate(-90 {x} {y})">{words}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _pdf_text(words: str) -> str:
    return words.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def pdf() -> bytes:
    """The mat as a one-page PDF, A3 landscape, vector only, with the PDF's own Helvetica."""
    k = 72.0 / 25.4
    ops = [f"{k:.6f} 0 0 {k:.6f} 0 0 cm", "1 J 1 j"]
    bez = 0.5523

    def f(v: float) -> str:
        return f"{v:.3f}".rstrip("0").rstrip(".")

    for item in drawing():
        if isinstance(item, Line):
            (ax, ay), (bx, by) = _page_xy(item.a), _page_xy(item.b)
            ops.append(f"{f(item.gray)} G {f(item.width)} w {'[2 1.5] 0 d' if item.dash else '[] 0 d'} "
                       f"{f(ax)} {f(ay)} m {f(bx)} {f(by)} l S")
        elif isinstance(item, Rect):
            x, y = _page_xy(item.low)
            box = f"{f(x)} {f(y)} {f(item.size[0])} {f(item.size[1])} re"
            if item.fill is not None:
                ops.append(f"{f(item.fill)} g {box} f")
            else:
                ops.append(f"{f(item.gray)} G {f(item.width)} w {'[2 1.5] 0 d' if item.dash else '[] 0 d'} {box} S")
        elif isinstance(item, Circle):
            cx, cy = _page_xy(item.centre)
            r, c = item.r, item.r * bez
            path = (f"{f(cx + r)} {f(cy)} m "
                    f"{f(cx + r)} {f(cy + c)} {f(cx + c)} {f(cy + r)} {f(cx)} {f(cy + r)} c "
                    f"{f(cx - c)} {f(cy + r)} {f(cx - r)} {f(cy + c)} {f(cx - r)} {f(cy)} c "
                    f"{f(cx - r)} {f(cy - c)} {f(cx - c)} {f(cy - r)} {f(cx)} {f(cy - r)} c "
                    f"{f(cx + c)} {f(cy - r)} {f(cx + r)} {f(cy - c)} {f(cx + r)} {f(cy)} c")
            fill = f"{f(item.fill)} g " if item.fill is not None else ""
            ops.append(f"{fill}{f(item.gray)} G {f(item.width)} w [] 0 d {path} {'B' if fill else 'S'}")
        else:
            x, y = _page_xy(item.at)
            # reads from your side: the baseline runs along +y, the letters' tops toward the arm (-x)
            y -= _text_width(item.words, item.size) / 2.0
            ops.append(f"0 g BT /F1 {f(item.size)} Tf 0 1 -1 0 {f(x)} {f(y)} Tm ({_pdf_text(item.words)}) Tj ET")
    content = "\n".join(ops).encode("ascii")
    w, h = (v * k for v in PAGE_MM)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.2f} {h:.2f}] /Contents 4 0 R "
         f"/Resources << /Font << /F1 5 0 R >> >> >>").encode("ascii"),
        f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        f"<< /Title ({_pdf_text(TITLE[0])}) /Producer (Gomoku Player) >>".encode("ascii"),
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode("ascii")
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 6 0 R >>\nstartxref\n{xref}\n%%EOF\n"
            ).encode("ascii")
    return bytes(out)


# --------------------------------------------------------------------------- the planner check


def plans_for_every_point(arm: object, to_table: Callable[[Sequence[float]], tuple[float, float]],
                          *, every_carry: bool = False) -> Iterator[tuple[str, Callable[[], object]]]:
    """``(what, plan)`` for every motion the game can ask for on this mat, each planned from where the motion
    before it ends; ``plan()`` raises the arm's ``Refused`` when the planner refuses any part of it.

    Each slot: the pick from the park. Each point: the carry from one slot and the lowering, then the release
    up to the park, and the way back to the slot after a "no". With ``every_carry``, the carry from every slot
    to every point (735 of them). The two calibration corners: the pointer, a 10 mm nudge each way, the way up."""
    park = arm.park_deg                                     # type: ignore[attr-defined]
    picked: dict[int, tuple[float, ...]] = {}

    def pick(n: int) -> None:
        picked[n] = arm.plan_pick(to_table(RACK[n]), park)[-1].goal_deg     # type: ignore[attr-defined]

    def place(n: int, r: int, c: int, *, whole: bool) -> None:
        if n not in picked:
            pick(n)
        xy = to_table(point_mm(r, c))
        low = arm.plan_lower(xy, picked[n])[-1].goal_deg    # type: ignore[attr-defined]
        if whole:
            arm.plan_release(xy, low)                       # type: ignore[attr-defined]
            arm.plan_put_back(xy, to_table(RACK[n]), low)   # type: ignore[attr-defined]

    def corner(r: int, c: int) -> None:
        xy = to_table(point_mm(r, c))
        down = arm.plan_pointer(xy, park)[-1].goal_deg      # type: ignore[attr-defined]
        for dx, dy in ((10.0, 0.0), (-10.0, 0.0), (0.0, 10.0), (0.0, -10.0)):
            arm.plan_nudge((xy[0] + dx, xy[1] + dy), down)  # type: ignore[attr-defined]
        arm.plan_pointer_up(xy, down)                       # type: ignore[attr-defined]

    for n in range(len(RACK)):
        yield f"pick from slot {n + 1}", lambda n=n: pick(n)
    for r, c in all_points():
        n = (r * SIZE + c) % len(RACK)
        yield (f"carry from slot {n + 1} to {point_name(r, c)}, release and put back",
               lambda n=n, r=r, c=c: place(n, r, c, whole=True))
        if every_carry:
            for m in range(len(RACK)):
                if m != n:
                    yield f"carry from slot {m + 1} to {point_name(r, c)}", lambda m=m, r=r, c=c: place(m, r, c,
                                                                                                         whole=False)
    for r, c in CORNERS:
        yield f"calibration pointer at {point_name(r, c)}", lambda r=r, c=c: corner(r, c)


def check_every_point(arm: object, to_table: Callable[[Sequence[float]], tuple[float, float]], *,
                      every_carry: bool = False) -> list[str]:
    """Every refusal, as ``"what: why"``; empty when the planner passes every motion on the mat."""
    refused = []
    for what, plan in plans_for_every_point(arm, to_table, every_carry=every_carry):
        try:
            plan()
        except ValueError as exc:                           # the arm's Refused
            refused.append(f"{what}: {exc}")
    return refused


def nominal_to_table(arm: object) -> Callable[[Sequence[float]], tuple[float, float]]:
    ax, ay = arm.pan_axis_mm                                # type: ignore[attr-defined]
    return lambda p: (ax + float(p[0]), ay + float(p[1]))


PIECE_NAME = "gomoku-piece"


def piece_stl(sides: int = 48) -> str:
    """One piece to 3D print, as an ASCII STL: a cylinder ``PIECE_MM`` (12 mm across, 30 mm tall), standing on
    its base at the origin. Print 15 for the arm and about 15 for you, in two colours that stand out from white
    paper and from each other (not white, not pale)."""
    r, h = PIECE_MM[0] / 2.0, PIECE_MM[1]
    ring = [(r * math.cos(2 * math.pi * k / sides), r * math.sin(2 * math.pi * k / sides)) for k in range(sides)]
    facets: list[tuple[tuple[float, float, float], list[tuple[float, float, float]]]] = []
    for k in range(sides):
        (x0, y0), (x1, y1) = ring[k], ring[(k + 1) % sides]
        mid = (2 * math.pi * (k + 0.5)) / sides
        n = (math.cos(mid), math.sin(mid), 0.0)
        facets.append((n, [(x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, h)]))
        facets.append((n, [(x0, y0, 0.0), (x1, y1, h), (x0, y0, h)]))
        facets.append(((0.0, 0.0, 1.0), [(0.0, 0.0, h), (x0, y0, h), (x1, y1, h)]))
        facets.append(((0.0, 0.0, -1.0), [(0.0, 0.0, 0.0), (x1, y1, 0.0), (x0, y0, 0.0)]))
    lines = [f"solid {PIECE_NAME}"]
    for n, tri in facets:
        lines.append(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        lines.append("    outer loop")
        lines += [f"      vertex {x:.4f} {y:.4f} {z:.4f}" for x, y, z in tri]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {PIECE_NAME}")
    return "\n".join(lines) + "\n"


def write(folder: Path) -> list[Path]:
    """The mat (SVG and PDF) and the piece (STL) into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    svg_path, pdf_path = folder / f"{MAT_NAME}.svg", folder / f"{MAT_NAME}.pdf"
    stl_path = folder / f"{PIECE_NAME}.stl"
    svg_path.write_text(svg(), encoding="utf-8")
    pdf_path.write_bytes(pdf())
    stl_path.write_text(piece_stl(), encoding="utf-8")
    return [svg_path, pdf_path, stl_path]


def main(argv: Sequence[str]) -> int:
    """``--out <folder>``: check every motion on the mat with the planner (every carry), then write the drawings.
    ``--check``: only the check."""
    import argparse

    parser = argparse.ArgumentParser(description="Check the Gomoku Player mat with the SDK's planner and draw it.")
    parser.add_argument("--out", type=Path, help="write gomoku-mat-A3.svg, .pdf and gomoku-piece.stl here")
    parser.add_argument("--check", action="store_true", help="only check every motion with the planner")
    args = parser.parse_args(argv)
    if args.out is None and not args.check:
        parser.error("give --out <folder> or --check")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from monorobot.sdk.kinematics.so101 import SO101Planner

    from modules.arms import PieceArm

    arm = PieceArm(SO101Planner(), 30.0)
    refused = check_every_point(arm, nominal_to_table(arm), every_carry=True)
    for line in refused:
        print(f"refused: {line}")
    if refused:
        print(f"{len(refused)} motions refused; the mat was not written.")
        return 1
    print(f"Every motion on the mat passes the planner ({len(all_points())} points, {len(RACK)} slots).")
    if args.out is not None:
        for path in write(args.out):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
