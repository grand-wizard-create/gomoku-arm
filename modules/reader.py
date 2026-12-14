"""Reading the board from one front-camera picture: marker homography, then a colour sample at every point.

1. Find the mat's four ArUco markers (OpenCV's detector, the 4x4 set, ids 0 to 3). At least three must be
   seen; their corners give the homography from the mat (mm) into the picture, fitted here with numpy. A fit
   whose corners land more than ``MAX_FIT_PX`` off is refused (a bent or moved mat, a wrong marker).
2. At every point, the mean colour of a small disc (``SAMPLE_MM``) of the mat around the point, mapped into the
   picture. A piece standing on the point covers it, seen from any camera above the board.
3. Each point's colour against its own colour when the board was empty (read at the start of the game), after
   evening out the light with the points still empty: ``empty``, ``piece``, or ``unsure`` in between. A model is
   only asked about the unsure ones (a tiebreak); the colours decide everything else.

Each picture is read alone, so a camera that was nudged between turns still reads, as long as the markers show.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from modules import mat

MIN_MARKERS = 3
MAX_FIT_PX = 4.0                # the markers' corners, mapped back, at most this far (mean) from where they were seen
SAMPLE_MM = 3.0                 # the disc sampled at each point
EMPTY_BELOW = 0.10              # a colour this close to the point's empty colour (0 to 1.7) is empty
PIECE_ABOVE = 0.22              # and this far or more is a piece; between the two, unsure
MIN_SIDE_PX = 6.0               # a point's disc must be at least this many pixels across to be read

EMPTY, PIECE, UNSURE = "empty", "piece", "unsure"


class ReadError(RuntimeError):
    """The picture can't be read; one line a person can read."""


@dataclass
class Reading:
    """One picture read: the homography, each point's colour and distance from its empty colour, and its class."""

    homography: np.ndarray
    colours: dict[tuple[int, int], np.ndarray]
    distance: dict[tuple[int, int], float] = field(default_factory=dict)
    kind: dict[tuple[int, int], str] = field(default_factory=dict)
    markers: tuple[int, ...] = ()

    def pixel(self, point: tuple[int, int]) -> tuple[float, float]:
        u, v = project(self.homography, [mat.point_mm(*point)])[0]
        return float(u), float(v)


# --------------------------------------------------------------------------- geometry


def fit_homography(src: Sequence[Sequence[float]], dst: Sequence[Sequence[float]]) -> np.ndarray:
    """The 3x3 homography taking ``src`` points to ``dst`` points (at least 4), by normalised DLT."""
    a_, b_ = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    if len(a_) < 4 or a_.shape != b_.shape:
        raise ReadError("too few marker corners to place the mat")

    def norm(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = p.mean(axis=0)
        s = np.sqrt(2.0) / max(float(np.mean(np.linalg.norm(p - c, axis=1))), 1e-9)
        t = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
        return (np.c_[p, np.ones(len(p))] @ t.T), t

    pa, ta = norm(a_)
    pb, tb = norm(b_)
    rows = []
    for (x, y, _), (u, v, _) in zip(pa, pb, strict=True):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    h = np.linalg.inv(tb) @ h @ ta
    if abs(h[2, 2]) < 1e-12:
        raise ReadError("the markers don't place the mat")
    return h / h[2, 2]


def project(h: np.ndarray, points: Sequence[Sequence[float]]) -> np.ndarray:
    p = np.c_[np.asarray(points, dtype=float), np.ones(len(points))] @ h.T
    return p[:, :2] / p[:, 2:3]


def find_markers(frame: np.ndarray) -> dict[int, np.ndarray]:
    """``{marker id: its 4 corners in pixels}`` for the mat's markers seen in an RGB picture (OpenCV's ArUco)."""
    try:
        import cv2
    except ImportError:
        raise ReadError("OpenCV is missing, so the mat's markers can't be found") from None
    gray = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                       cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    out: dict[int, np.ndarray] = {}
    for quad, marker_id in zip(corners or (), [] if ids is None else ids.flatten(), strict=False):
        if int(marker_id) in mat.MARKERS:
            out[int(marker_id)] = np.asarray(quad, dtype=float).reshape(4, 2)
    return out


def mat_homography(found: Mapping[int, np.ndarray]) -> np.ndarray:
    """The mat-to-picture homography from the markers' corners; refuses too few markers or a poor fit."""
    if len(found) < MIN_MARKERS:
        seen = len(found)
        raise ReadError(f"I can see {seen} of the mat's 4 corner markers (I need {MIN_MARKERS}); clear them and "
                        "check the camera sees the whole mat")
    src = [c for i in sorted(found) for c in mat.marker_corners_mm(i)]
    dst = [c for i in sorted(found) for c in found[i]]
    h = fit_homography(src, dst)
    error = float(np.mean(np.linalg.norm(project(h, src) - np.asarray(dst), axis=1)))
    if error > MAX_FIT_PX:
        raise ReadError(f"the markers don't fit a flat mat (off by {error:.1f} px); flatten the mat and check the "
                        "camera")
    return h


# --------------------------------------------------------------------------- colours


def _disc_offsets(radius: float) -> np.ndarray:
    steps = np.linspace(-radius, radius, 7)
    return np.array([(x, y) for x in steps for y in steps if x * x + y * y <= radius * radius + 1e-9])


DISC = _disc_offsets(SAMPLE_MM)


def sample(frame: np.ndarray, h: np.ndarray, centre_mm: Sequence[float]) -> np.ndarray:
    """The mean RGB colour of the mat's disc around ``centre_mm``; refuses a disc off the picture or too small."""
    pts = project(h, DISC + np.asarray(centre_mm, dtype=float))
    height, width = frame.shape[:2]
    if pts.min() < 0 or pts[:, 0].max() > width - 1 or pts[:, 1].max() > height - 1:
        raise ReadError("a point of the board is outside the picture; check the camera sees the whole board")
    if float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1])) < MIN_SIDE_PX:
        raise ReadError("the board is too small in the picture; move the camera closer or use a higher resolution")
    u = np.clip(np.round(pts[:, 0]).astype(int), 0, width - 1)
    v = np.clip(np.round(pts[:, 1]).astype(int), 0, height - 1)
    return frame[v, u, :3].astype(float).mean(axis=0)


def read_colours(frame: np.ndarray) -> Reading:
    """Finds the markers and samples every point."""
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ReadError("the camera's picture is not in colour")
    found = find_markers(frame)
    h = mat_homography(found)
    colours = {p: sample(frame, h, mat.point_mm(*p)) for p in mat.all_points()}
    return Reading(h, colours, markers=tuple(sorted(found)))


def classify(reading: Reading, empty: Mapping[tuple[int, int], np.ndarray],
             known_empty: Sequence[tuple[int, int]]) -> Reading:
    """Each point's distance from its empty colour (0 to about 1.7, after evening out the light) and its kind.

    The light is evened out by the median brightness ratio, now against the empty board, of ``known_empty``:
    the points that were empty before this turn (most still are)."""
    ratios = [float(np.sum(reading.colours[p])) / max(float(np.sum(empty[p])), 1.0) for p in known_empty]
    gain = float(np.median(ratios)) if ratios else 1.0
    gain = min(max(gain, 0.5), 2.0)
    for p in mat.all_points():
        d = float(np.linalg.norm(reading.colours[p] / gain - empty[p])) / 255.0
        reading.distance[p] = d
        reading.kind[p] = EMPTY if d < EMPTY_BELOW else PIECE if d >= PIECE_ABOVE else UNSURE
    return reading


def empty_board(reading: Reading) -> tuple[dict[tuple[int, int], np.ndarray], list[tuple[int, int]]]:
    """At the start of a game: the empty colour of every point, and the points that don't look like the paper
    (a piece left on the board, say): those far from the median colour of all 49."""
    colours = reading.colours
    median = np.median(np.array([colours[p] for p in mat.all_points()]), axis=0)
    odd = [p for p in mat.all_points() if float(np.linalg.norm(colours[p] - median)) / 255.0 >= PIECE_ABOVE]
    return {p: colours[p].copy() for p in mat.all_points()}, odd


# --------------------------------------------------------------------------- what changed


@dataclass
class Change:
    """One read against the board as known: the new pieces, the known pieces not seen, and the unsure points."""

    new: list[tuple[int, int]]
    missing: list[tuple[int, int]]
    unsure_new: list[tuple[int, int]]       # empty before, unsure now
    unsure_known: list[tuple[int, int]]     # a piece before, unsure now

    def problem(self, expected_new: int) -> str | None:
        """None when this is the one change expected (``expected_new`` new pieces, nothing missing, nothing
        unsure), else why not, in words."""
        from modules.mat import point_name

        names = lambda ps: ", ".join(point_name(*p) for p in ps)   # noqa: E731
        if self.missing:
            return f"I can't see the piece{'s' if len(self.missing) > 1 else ''} at {names(self.missing)}"
        if self.unsure_new or self.unsure_known:
            return f"I'm not sure about {names(self.unsure_new + self.unsure_known)}"
        if len(self.new) != expected_new:
            if not self.new:
                return "I see no new piece"
            return f"I see {len(self.new)} new pieces ({names(self.new)}), not {expected_new}"
        return None


def compare(reading: Reading, board: Mapping[tuple[int, int], str]) -> Change:
    new, missing, unsure_new, unsure_known = [], [], [], []
    for p in mat.all_points():
        kind = reading.kind[p]
        if p in board:
            if kind == EMPTY:
                missing.append(p)
            elif kind == UNSURE:
                unsure_known.append(p)
        elif kind == PIECE:
            new.append(p)
        elif kind == UNSURE:
            unsure_new.append(p)
    return Change(new, missing, unsure_new, unsure_known)


def crop_around(frame: np.ndarray, reading: Reading, point: tuple[int, int], *, pitches: float = 1.6) -> np.ndarray:
    """The picture cut around a point, ``pitches`` board spacings across, for the tiebreak question."""
    u, v = reading.pixel(point)
    x, y = mat.point_mm(*point)
    side = project(reading.homography, [(x - mat.PITCH_MM, y), (x + mat.PITCH_MM, y),
                                        (x, y - mat.PITCH_MM), (x, y + mat.PITCH_MM)])
    half = max(16.0, float(np.max(np.abs(side - [u, v]))) * pitches / 2.0)
    h, w = frame.shape[:2]
    x0, x1 = max(0, int(u - half)), min(w, int(np.ceil(u + half)))
    y0, y1 = max(0, int(v - half)), min(h, int(np.ceil(v + half)))
    return np.ascontiguousarray(frame[y0:y1, x0:x1])
