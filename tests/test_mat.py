"""The printable mat: its geometry, the SVG and PDF it draws (and the copies shipped in modules/print), the markers
a detector finds where the app expects them, and the planner check of every motion on the mat."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from conftest import APP_DIR, Camera, Table, mat_raster, pan_axis_mm, shared_arm

from modules import mat


def test_the_board_is_7x7_at_25mm_with_its_near_edge_115mm_out() -> None:
    points = [mat.point_mm(*p) for p in mat.all_points()]
    assert len(points) == 49
    xs, ys = sorted({x for x, _ in points}), sorted({y for _, y in points})
    assert xs == [115.0 + 25.0 * k for k in range(7)] and ys == [-75.0 + 25.0 * k for k in range(7)]
    assert mat.point_mm(0, 0) == (265.0, -75.0)              # A1: your side, your left (the arm's right)
    assert mat.point_mm(6, 6) == (115.0, 75.0)               # G7: the arm's side, its left
    assert mat.point_name(0, 0) == "A1" and mat.point_name(6, 6) == "G7" and mat.point_name(3, 3) == "D4"


def test_points_parse_both_ways() -> None:
    for p in mat.all_points():
        assert mat.parse_point(mat.point_name(*p)) == p
        assert mat.parse_point(mat.point_name(*p).lower()) == p
    assert mat.parse_point("d 4") == (3, 3)
    for bad in ("h1", "a8", "a0", "d44", "dd4", "", "4d", "d-4"):
        assert mat.parse_point(bad) is None, bad


def test_rack_markers_and_board_keep_apart_and_on_the_page() -> None:
    assert len(mat.RACK) == 15
    things = [(xy, mat.SLOT_RING_MM) for xy in mat.RACK] + [(mat.point_mm(*p), mat.RING_MM) for p in mat.all_points()]
    for i, (a, ra) in enumerate(things):
        for b, rb in things[i + 1:]:
            assert math.dist(a, b) >= ra + rb + 5.0, (a, b)
    half = mat.MARKER_MM / 2.0 + mat.MARKER_MM / 6.0        # with its white margin
    for marker in mat.MARKERS.values():
        for xy, r in things:
            assert max(abs(xy[0] - marker[0]), abs(xy[1] - marker[1])) >= half + r, (marker, xy)
    (x0, y0), (x1, y1) = mat.BASE_MM
    for xy, r in things + [(m, half) for m in mat.MARKERS.values()]:      # a marker as its square's half side
        assert not (x0 - r < xy[0] < x1 + r and y0 - r < xy[1] < y1 + r), xy       # nothing on the arm's base
        assert mat.PAGE_X0 + 8 <= xy[0] - r and xy[0] + r <= mat.PAGE_X0 + mat.PAGE_MM[0] - 8, xy
        assert mat.PAGE_Y0 + 5 <= xy[1] - r and xy[1] + r <= mat.PAGE_Y0 + mat.PAGE_MM[1] - 5, xy


def test_the_svg_is_a3_and_draws_every_point_slot_and_marker() -> None:
    text = mat.svg()
    root = ET.fromstring(text)
    assert root.get("width") == "420mm" and root.get("height") == "297mm"
    ns = "{http://www.w3.org/2000/svg}"
    circles = root.findall(f"{ns}circle")
    assert len(circles) == 49 + 15
    words = [t.text for t in root.findall(f"{ns}text")]
    for letter in "ABCDEFG":
        assert letter in words
    assert all(str(n) in words for n in range(1, 16))
    assert "Print on A3 at 100% (actual size), not fit to page." in words
    for name in ("RUA", "Hebbian", "Unitree", "RobotSkills"):
        assert name not in text


def test_the_pdf_is_one_a3_page_with_a_good_cross_reference_table() -> None:
    data = mat.pdf()
    assert data.startswith(b"%PDF-1.4\n") and data.rstrip().endswith(b"%%EOF")
    assert b"/MediaBox [0 0 1190.55 841.89]" in data                  # 420 x 297 mm in points
    start = int(re.search(rb"startxref\n(\d+)\n", data).group(1))
    assert data[start:start + 4] == b"xref"
    offsets = [int(m) for m in re.findall(rb"(\d{10}) 00000 n ", data[start:])]
    assert len(offsets) == 6
    for n, off in enumerate(offsets, start=1):
        assert data[off:].startswith(f"{n} 0 obj".encode()), n
    length = int(re.search(rb"/Length (\d+) >>\nstream\n", data).group(1))
    body = data.split(b"stream\n", 1)[1]
    assert body[length:].startswith(b"\nendstream")
    assert data.count(b" re f") > 4 * 6                               # the markers' black squares and white bits


def test_the_shipped_drawings_are_what_the_script_writes(tmp_path: Path) -> None:
    written = mat.write(tmp_path)
    assert [p.name for p in written] == ["gomoku-mat-A3.svg", "gomoku-mat-A3.pdf", "gomoku-piece.stl"]
    for path in written:
        assert (APP_DIR / "modules" / "print" / path.name).read_bytes() == path.read_bytes(), path.name


def test_the_marker_bits_are_the_4x4_aruco_ids_0_to_3() -> None:
    cv2 = pytest.importorskip("cv2")
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for marker_id, rows in mat.MARKER_BITS.items():
        img = cv2.aruco.generateImageMarker(d, marker_id, 6)
        assert ["".join("1" if v > 127 else "0" for v in row[1:5]) for row in img[1:5]] == list(rows)


def test_a_detector_finds_the_printed_markers_with_their_corners_where_the_app_expects() -> None:
    pytest.importorskip("cv2")
    from modules import reader

    raster = mat_raster()
    found = reader.find_markers(raster)
    assert sorted(found) == [0, 1, 2, 3]
    from conftest import PX_PER_MM

    for marker_id, quad in found.items():
        expected = [((x - mat.PAGE_X0) * PX_PER_MM, (mat.PAGE_MM[1] - (y - mat.PAGE_Y0)) * PX_PER_MM)
                    for x, y in mat.marker_corners_mm(marker_id)]
        assert np.max(np.abs(quad - np.asarray(expected))) < 3.0, marker_id
    # and seen by the camera across the board
    frame = Table(Camera()).render()
    assert sorted(reader.find_markers(frame)) == [0, 1, 2, 3]


def test_every_motion_on_the_mat_passes_the_planner() -> None:
    arm = shared_arm()
    assert mat.check_every_point(arm, mat.nominal_to_table(arm)) == []


def test_the_proposals_160mm_near_edge_is_refused_by_the_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Why the board moved in: with the near edge 160 mm out, the far row is out of the arm's straight-down reach."""
    monkeypatch.setattr(mat, "NEAR_EDGE_MM", 160.0)
    arm = shared_arm()
    refused = mat.check_every_point(arm, mat.nominal_to_table(arm))
    assert refused and any(" A1" in line or "to A1" in line for line in refused)


@pytest.mark.parametrize("near", [110.0, 120.0])
def test_the_near_edge_has_room_both_ways(near: float, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mat, "NEAR_EDGE_MM", near)
    arm = shared_arm()
    assert mat.check_every_point(arm, mat.nominal_to_table(arm)) == []


@pytest.mark.slow
def test_every_carry_from_every_slot_to_every_point_passes_the_planner() -> None:
    arm = shared_arm()
    assert mat.check_every_point(arm, mat.nominal_to_table(arm), every_carry=True) == []


def test_the_script_checks_then_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    calls = []

    def fake_check(arm, to_table, *, every_carry=False):  # the slow part is tested above
        calls.append(every_carry)
        assert to_table((0.0, 0.0)) == pytest.approx(pan_axis_mm())
        return []

    monkeypatch.setattr(mat, "check_every_point", fake_check)
    assert mat.main(["--out", str(tmp_path)]) == 0
    assert calls == [True]
    assert (tmp_path / "gomoku-mat-A3.svg").exists() and (tmp_path / "gomoku-mat-A3.pdf").exists()
    monkeypatch.setattr(mat, "check_every_point", lambda *a, **k: ["pick from slot 3: too far"])
    other = tmp_path / "refused"
    assert mat.main(["--out", str(other)]) == 1
    assert not other.exists()
    assert "the mat was not written" in capsys.readouterr().out


def test_the_piece_stl_is_a_closed_12_by_30_mm_cylinder() -> None:
    text = mat.piece_stl()
    assert text.startswith("solid gomoku-piece\n") and text.rstrip().endswith("endsolid gomoku-piece")
    vertices = np.array([[float(v) for v in line.split()[1:]] for line in text.splitlines()
                         if line.strip().startswith("vertex")])
    assert len(vertices) == 48 * 4 * 3
    assert vertices[:, 2].min() == 0.0 and vertices[:, 2].max() == 30.0
    assert np.hypot(vertices[:, 0], vertices[:, 1]).max() == pytest.approx(6.0, abs=1e-3)
    edges: dict[tuple[tuple[float, ...], tuple[float, ...]], int] = {}
    for tri in vertices.reshape(-1, 3, 3):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((tuple(np.round(tri[a], 4)), tuple(np.round(tri[b], 4)))))
            edges[key] = edges.get(key, 0) + 1
    assert set(edges.values()) == {2}                              # every edge shared by two facets: watertight
