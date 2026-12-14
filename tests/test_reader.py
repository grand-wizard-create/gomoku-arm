"""Reading the board from a drawn picture: the homography from the markers lands every point where the camera
puts it, pieces read as pieces and empty points as empty (also in dimmer light, and with one marker hidden), a
pale piece reads as unsure (the only case a model is asked about), and the change against the known board."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import Camera, Table

pytest.importorskip("cv2")

from modules import mat, reader  # noqa: E402


def empty_refs(table: Table) -> dict[tuple[int, int], np.ndarray]:
    saved = dict(table.board)
    table.board.clear()
    refs, odd = reader.empty_board(reader.read_colours(table.render()))
    assert odd == []
    table.board.update(saved)
    return refs


@pytest.mark.parametrize("camera", [Camera(), Camera(position=(420.0, 60.0, 700.0), target=(185.0, 10.0, 0.0)),
                                    Camera(position=(380.0, -40.0, 620.0), width=1920, height=1080, f=1500.0)])
def test_the_homography_puts_every_point_where_the_camera_sees_it(camera: Camera) -> None:
    table = Table(camera)
    reading = reader.read_colours(table.render())
    assert reading.markers == (0, 1, 2, 3)
    for p in mat.all_points():
        truth = camera.project(np.array([[*mat.point_mm(*p), 0.0]]))[0]
        assert np.linalg.norm(np.asarray(reading.pixel(p)) - truth) < 1.5, mat.point_name(*p)


def test_pieces_and_empty_points() -> None:
    table = Table()
    refs = empty_refs(table)
    table.board.update({(3, 3): "you", (0, 0): "arm", (6, 6): "you", (0, 6): "arm", (5, 1): "you"})
    reading = reader.classify(reader.read_colours(table.render()), refs, mat.all_points())
    for p in mat.all_points():
        assert reading.kind[p] == (reader.PIECE if p in table.board else reader.EMPTY), mat.point_name(*p)


def test_every_point_can_hold_a_piece_with_its_neighbours_all_full() -> None:
    """A full board: no piece hides the point behind it from the camera, and every point reads as a piece."""
    table = Table()
    refs = empty_refs(table)
    table.board.update({p: ("you" if (p[0] + p[1]) % 2 else "arm") for p in mat.all_points()})
    reading = reader.classify(reader.read_colours(table.render()), refs, [])
    assert all(k == reader.PIECE for k in reading.kind.values())


def test_with_every_neighbour_full_an_empty_point_still_reads_empty() -> None:
    table = Table()
    refs = empty_refs(table)
    for centre in ((3, 3), (0, 0), (6, 3), (3, 6)):
        table.board = {p: "you" for p in mat.all_points() if p != centre}
        reading = reader.classify(reader.read_colours(table.render()), refs, [centre])
        assert reading.kind[centre] == reader.EMPTY, mat.point_name(*centre)


def test_dimmer_light_is_evened_out() -> None:
    table = Table()
    refs = empty_refs(table)
    table.board.update({(2, 2): "you", (4, 4): "arm"})
    table.light = 0.75
    reading = reader.classify(reader.read_colours(table.render()), refs, [p for p in mat.all_points()
                                                                          if p != (2, 2)])
    assert {p for p, k in reading.kind.items() if k != reader.EMPTY} == {(2, 2), (4, 4)}


def test_a_pale_piece_is_unsure() -> None:
    table = Table()
    refs = empty_refs(table)
    table.board[(2, 3)] = "pale"
    reading = reader.classify(reader.read_colours(table.render()), refs, mat.all_points())
    assert reading.kind[(2, 3)] == reader.UNSURE
    assert reader.EMPTY_BELOW <= reading.distance[(2, 3)] < reader.PIECE_ABOVE


def test_one_hidden_marker_still_reads_and_two_do_not() -> None:
    table = Table(covered={2})
    reading = reader.read_colours(table.render())
    assert reading.markers == (0, 1, 3)
    table.covered = {2, 3}
    with pytest.raises(reader.ReadError, match="I can see 2 of the mat's 4 corner markers"):
        reader.read_colours(table.render())


def test_a_camera_that_does_not_see_the_board() -> None:
    with pytest.raises(reader.ReadError, match="corner markers"):
        reader.read_colours(Table(Camera(target=(900.0, 400.0, 0.0))).render())
    with pytest.raises(reader.ReadError, match="not in colour"):
        reader.read_colours(np.zeros((10, 10), dtype=np.uint8))


def test_a_poor_fit_is_refused() -> None:
    found = {i: np.asarray(mat.marker_corners_mm(i)) * 3.0 for i in mat.MARKERS}
    found[3] = found[3] + 40.0                                      # one marker that isn't where the mat says
    with pytest.raises(reader.ReadError, match="don't fit a flat mat"):
        reader.mat_homography(found)


def test_the_change_against_the_known_board() -> None:
    table = Table()
    refs = empty_refs(table)
    known = {(3, 3): "you", (2, 3): "arm"}
    table.board.update(known)
    table.board[(4, 4)] = "you"
    reading = reader.classify(reader.read_colours(table.render()), refs,
                              [p for p in mat.all_points() if p not in known])
    change = reader.compare(reading, known)
    assert change.new == [(4, 4)] and change.problem(1) is None
    assert change.problem(0) == "I see 1 new pieces (E5), not 0"
    table.board.pop((2, 3))                                         # the arm's piece fell over and rolled away
    table.board[(1, 1)] = "you"
    reading = reader.classify(reader.read_colours(table.render()), refs,
                              [p for p in mat.all_points() if p not in known])
    change = reader.compare(reading, known)
    assert change.problem(1) == "I can't see the piece at D3"
    assert reader.Change([], [], [], []).problem(1) == "I see no new piece"
    assert reader.Change([], [], [(0, 0)], [(3, 3)]).problem(1) == "I'm not sure about A1, D4"


def test_an_empty_board_with_something_on_it() -> None:
    table = Table(board={(1, 5): "arm"})
    _refs, odd = reader.empty_board(reader.read_colours(table.render()))
    assert odd == [(1, 5)]


def test_the_crop_for_a_tiebreak_is_centred_on_the_point() -> None:
    table = Table(board={(2, 3): "pale"})
    frame = table.render()
    reading = reader.read_colours(frame)
    crop = reader.crop_around(frame, reading, (2, 3))
    assert 40 <= crop.shape[0] <= 200 and 40 <= crop.shape[1] <= 200
    middle = crop[crop.shape[0] // 2 - 2:crop.shape[0] // 2 + 3, crop.shape[1] // 2 - 2:crop.shape[1] // 2 + 3]
    assert np.abs(middle.reshape(-1, 3).mean(axis=0) - (214, 214, 226)).max() < 25     # the pale piece
