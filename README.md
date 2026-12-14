# Gomoku Player

Play five in a row against your SO-101 on a printed board. You put your piece on a point and type
`your turn`; a camera reads the board, the app picks the arm's move, and the arm takes a piece from its rack,
holds it over the point and lets go when you type `ok`.

**Preview.** The tests on 2026-12-14 used a stand-in model server, a drawn board seen by a simulated camera, a
recording stand-in arm and the simulated SO-101 only. This app has not yet run on a real robot, a real camera,
a printed mat or real pieces, and no game has been recorded. See "What was tested".

## What it does, honestly

1. **The kit.** A mat you print on A3 (the app makes it): a 7x7 board with points 25 mm apart, the outline of
   the arm's base, four corner markers for the camera, and a rack of 15 numbered slots for the arm's pieces.
   Pieces are about 12 mm across and 30 mm tall, in two colours (wooden dowels, or the STL the app makes).
2. **Your move.** You put a piece on a point and type `your turn`. The arm is parked, out of the camera's
   view. The app takes one picture with the front camera at least a second after you typed, finds the four
   markers, maps the board into the picture and compares the colour at every point with that point's colour
   on the empty board (read when the game started). It expects exactly one new piece and every piece it knows
   about still there. If that doesn't add up it reads once more from a new picture, then asks you to type
   the point you played (such as `d4`). You can always type your point instead of `your turn`.
3. **The tiebreak.** Only when a point's colour is neither clearly empty nor clearly a piece (a pale piece,
   say) does it ask a vision model (Claude Haiku via OpenRouter, Claude Sonnet if Haiku fails) one question
   about a small picture of that point: is a piece standing there? Yes, no or unsure. That is the only thing
   a model is ever asked. Without an OpenRouter key it asks you instead.
4. **The arm's move.** Our own small engine picks it: a move that makes five; else one that blocks your five;
   else one that leaves it two ways to make five; else one that takes your point for that; else the best
   score for its lines and for blocking yours, nearest the centre. It is a quick rule, not a search, and not
   strong.
5. **Placing.** The arm picks a piece from the next slot of the rack, carries it over the point and lowers it
   until it nearly touches the mat. It waits for you to type `ok` (`no` puts the piece back in its slot), then
   lets go, rises and parks. After a closed grasp that holds nothing it tries the next slot once.
6. **The end.** It announces five in a row (yours or its own) and a full board (a draw). Each game is saved
   in the app's data folder under `games/<date-time>/`: `game.json` and the pictures it read.

All motion is computed by the app and checked by the SDK's SO-101 planner before anything moves. At start,
the pick from every slot, a carry, the lowering, release and put-back at every point, and the calibration
corners are checked; every other motion is checked by the planner just before it runs. A new calibration is
saved only once every motion on the mat passes (all 735 slot-to-point carries). The script
`modules/mat.py --check` checks all 735 carries on the mat as printed.

## What it runs on

- **The SO-101 follower arm with a camera on a stand across the board from it.** To play, the app needs the
  front camera and the printed mat; an OpenRouter key is optional (tiebreaks only). Not yet run on a real arm.
- **The simulated SO-101 follower: motion only.** The simulated arm has no camera, so the app rehearses: you
  type your moves as points (`d4`), and the arm plays its moves with the same motion, with no picture and no
  model call. Nothing is read from a board. The `rehearse` setting does the same on the real arm (no camera
  or key needed), which is a good first run with an empty rack.

## What was tested

All on a Mac, on 2026-12-14, with no camera, no microphone, no real robot and no real model. The tests ran in
a separate Python environment with the engine and OpenCV 4.13 (headless) added, not in the engine's own
locked environment, which has no OpenCV:

- The planner check of every motion on the mat: the pick from each of the 15 slots, the carry from every slot
  to every one of the 49 points (735 carries), the lowering, the release and the way back to the slot at
  every point, letting go after an empty grasp, the park, and the calibration pointer at both corners with a
  10 mm nudge each way. Also the app's own check that every carry keeps the gripper's tip at least 65 mm above
  the mat, with the motion one small step a tick at 30 Hz.
- The board read on a picture drawn from the app's own mat through a simulated camera (64 cm above the table,
  25 cm beyond the board's middle on your side, 1280 x 720), with pieces drawn as 12 x 30 mm cylinders: every
  point lands within 1.5 px of where the camera puts it, pieces and empty points read right (a full board, an
  empty point with every neighbour full, dimmer light, one marker hidden), and a pale piece reads as unsure.
- Whole turns and games on a recording stand-in arm that moves pieces the way a gripper would, with the drawn
  board and the SDK's stand-in OpenRouter server: your move read from the picture, the arm placing its piece
  after `ok` and putting it back after `no`, a typed move, a game the arm wins, your win, the tiebreak, no key
  (you are asked), the budget refusing a tiebreak before it is sent, the run budget (also when the game's
  budget is bigger), Stop during a tiebreak, a
  typed `stop` during a tiebreak, while carrying a piece and while it waits over its point, two new pieces at
  once, a piece of the arm's that went missing, hidden markers, a camera that stops, a board not empty at the
  start, an empty grasp, an empty rack and a refused key.
- The arm calibration by typed nudges, on a mat lying 4 mm off and turned 1 degree: the arm then placed its
  piece on the right point; also cancel, a nudge too far, a turned mat, a saved calibration the planner
  refuses, the limits (5 mm toward or away, 15 mm sideways, 4 degrees), a refusal anywhere in the every-carry
  check after the nudges, a first start that waits for `calibrate` (and refuses `new game` until then), and
  `calibrate` during a game with a piece on A1 (refused until you clear the board and type it again).
- After a stop low over the rack, the jaws stay open on the way up and close only on the way to the park.
- The engine: five in every direction, a full board, wins before blocks, blocks, forks, the same move for the
  same board, and 40 whole games against random moves.
- Reading the messages, the nudges, the settings and the tiebreak's answer; the SVG, the PDF and the STL.
- Every target the app sends stays inside the arm's limits and the SDK's own safety check.
- A rehearsed turn on the SDK's simulated SO-101 follower, under the SDK's own `run()`.
- `monorobot build` packages it.

The board and piece sizes above are the ones designed for and drawn in the tests. No real piece, print or
camera has been tried yet.

## What you need

- An SO-101 follower arm, clamped so its base stands on the base outline printed on the mat.
- The mat, printed on A3 at 100% (actual size, not "fit to page"): `gomoku-mat-A3.pdf` (or `.svg`) in the
  app's data folder (also in `modules/print/` of the app). Check its 100 mm bar with a ruler. Keep it flat
  (tape its corners).
- About 30 pieces, 12 mm across and 30 mm tall: 15 for the arm and 15 for you, in two colours that stand out
  from white paper and from each other (dark blue and red, say; not white, cream or pale grey). Wooden dowels
  12 mm thick cut to 30 mm and painted, or `gomoku-piece.stl` from the data folder, 3D printed. Solid, flat
  ends, so they stand.
- A camera on a stand on your side of the board, high and looking down at the whole mat: about 60 to 70 cm
  above the table, a little beyond the board's middle, so it looks down steeply (about 65 to 70 degrees). A
  low camera lets a piece hide the point behind it. All four corner markers must be in view.
- Optional: an OpenRouter key with a credit limit, for tiebreaks.

## Set it up

1. Install Gomoku Player in Robot App Store (add your OpenRouter key in Settings, API keys, if you want
   tiebreaks).
2. Start it once with `rehearse` on (see Settings): it writes the mat and the piece into its data folder, and
   the arm only goes up to its park pose. (Or write them from a terminal: `python modules/mat.py --out
   <folder>`; it checks every motion on the mat first.) Without `rehearse` and with no calibration, the arm
   also only parks: nothing goes down until you type `calibrate`. Print the mat, tape it flat, and stand the
   arm's base on its outline.
3. For a first run, turn on `rehearse` (see Settings), leave the rack empty, type `new game`, then a point
   such as `d4`: the arm shows its pick, carry and placing with nothing in its gripper. Watch that it clears
   everything on the table.
4. Turn `rehearse` off. Put the camera across the board from the arm and pick it as the arm's front camera in
   My robots.
5. With the mat in place and the board empty, type `calibrate` (a game can't start before that): the arm
   points down at A1 (your side, your left), then G7, with the gripper's tip 20 mm above the mat. Each time,
   type nudges until the gripper's tip is right over the middle of the ring, then `ok`. Directions are as you
   see them sitting across the board from the arm: `left 2`, `right 1`, `closer 3` (toward you), `away 2`, in
   mm, at most 10 per nudge. Then every motion on the mat is checked (a few seconds) before it is saved. Type
   `calibrate` to do it again (after moving the mat).
6. Put the arm's 15 pieces in the rack's slots, clear the board, and type `new game`.

From a terminal:

```
monorobot pull grand-wizard-create/gomoku-arm
monorobot robot bind hf_so101_follower --kwarg port=<port>
monorobot start gomoku-arm
```

Replace `<port>` with your arm's USB port. For tiebreaks, `export OPENROUTER_API_KEY=<your key>` first.
robot.yaml opens the default camera as the front camera; to use another, pick it in My robots, or give its
number in a run settings file (`devices: front: kwargs: {device_index: 1}`) with
`monorobot start gomoku-arm --binding <file>`.

## Tell it things

Type in the box in Robot App Store's Run view and press Enter. From a terminal, save your message in
`request.txt` in the app's data folder (`data/` beside the app when you run it from its folder).

- `new game`: start a game (clear the board and fill the rack first). You go first unless `arm_first` is on.
- `your turn`: you have put your piece down; the arm reads the board and plays.
- `d4` (any point, columns A to G from your left, rows 1 to 7 from your side): your move, typed instead of
  read. In the rehearsal this is how you play.
- `ok` / `no`: while the arm holds its piece over its point, let it go, or put it back in its slot.
- `left 2`, `right 1`, `closer 3`, `away 2`, `ok`, `cancel`: during the calibration.
- `refilled`: you put the arm's pieces back in its rack; it starts again from slot 1.
- `board`: show the board as the app knows it.
- `calibrate`: calibrate the arm (again). With pieces on the board it first asks you to clear the board, and
  goes ahead when you type `calibrate` again (that ends the game): the pointer goes lower than a piece is
  tall.
- `stop`, `wait` or `halt`: stop what it is doing now. A tiebreak in flight is dropped. A piece in the
  gripper is let go where the arm is (take it off the board and put it back in the slot the log names), the
  arm rises straight up if it is low, and parks. The game goes on: type `your turn` for the arm's move.

## Settings

`settings.json` in the app's data folder; every key is optional, and a wrong value keeps its default (the
run log says so).

| Setting | Default | What it does |
|---|---|---|
| `rehearse` | `false` | On the real arm, play with typed moves only: no camera, no model call |
| `arm_first` | `false` | The arm makes the first move (on a 7x7 board the first player has a big edge) |
| `confirm_release` | `true` | The arm waits for your `ok` before it lets each piece go |
| `game_budget_usd` | `0.05` | The most one game may spend on tiebreaks, $0.01 to $0.50 |
| `run_budget_usd` | `0.50` | The most one run may spend on tiebreaks, $0.05 to $5 |
| `save_pictures` | `true` | Save the pictures it reads with each game |

## What it costs

Most turns cost nothing: the colours decide. A tiebreak is one call with one small picture. Our estimate
from OpenRouter's list prices, not measured: under $0.001 with Claude Haiku, up to about $0.005 if it falls
back to Claude Sonnet. A read asks about at most 3 points. Each game stops tiebreaks at $0.05 and each run
at $0.50: a call whose worst cost (the SDK's estimate before sending) could pass either is not sent, and you
are asked instead. The key's own credit limit caps everything across runs. Without a key it costs nothing and never calls a model.

## Safety

- Every pick, carry and placing is planned from fixed heights and checked by the SDK's SO-101 planner before
  anything moves: four points of the arm (the elbow, the wrist, the base of the gripper and its tip) stay at
  least 15 mm above the table, every joint stays inside its limits, and the paths between poses are checked
  every degree. The app also checks that every carry keeps the gripper's tip at least 65 mm above the mat,
  so a carried piece passes over standing ones. At start, the pick from every slot and one carry, lowering,
  release and put-back at every point are checked; a new calibration is saved only once all 735 carries pass.
- These checks don't see the pieces, the camera stand, your hands or anything else on the table. Keep your
  hands off the board and the rack while the arm moves; put your piece down only when the arm is parked.
- The gripper has no force control: it closes fully on each piece, and its servo keeps pushing on the piece
  while it holds it. Light, solid pieces only.
- The arm lets go of a piece only after you type `ok` (unless you turn `confirm_release` off), and holds it
  over the point at most 1 minute; with no answer it puts it back.
- The calibration pointer goes down to 20 mm over A1 and G7, lower than a piece is tall: `calibrate` asks you
  to clear the board first if the game has pieces on it, and a first start never calibrates by itself.
- Moves run at the SDK's named speeds (45 degrees a second in the air at most, 30 carrying, 15 near the
  mat), one small step a tick.
- Stop in Robot App Store holds the arm where it is at the next tick, even during a tiebreak (the call is
  dropped). If the arm holds a piece then, it keeps holding it. In a terminal, the first Ctrl+C ends the app
  and the arm folds back to rest by its own driver's path; a second Ctrl+C stops it where it is.
- A tiebreak sends a small picture of one point of the board to OpenRouter and the model's provider.

## Limits

- On a 7x7 board the first player has a big edge. The engine is a quick rule, one move deep: it is not
  strong, and a careful player beats it.
- Light pieces can tip over or land off their point: the gripper's force is ignored, and the piece drops
  from about 2 mm. The app finds out only at your next `your turn`, when it can't see its piece where it put
  it, and asks you to fix the board.
- The read knows where pieces are, not whose: a piece is yours if it is new on your turn. Pieces in colours
  close to white paper, glare, strong shadows and big changes in the light make points unsure.
- A low camera lets a piece hide the point behind it, and the read then sees two new pieces. Put the camera
  high (see "What you need").
- The calibration only corrects where the mat lies: by about 5 mm toward or away from the arm, 15 mm
  sideways and 4 degrees, and some mixes inside that are still refused by the planner (then move the mat
  closer to its outline). It assumes the arm's own joint calibration is right.
- The rack holds 15 pieces; in a long game the app asks you to refill it.
- 7x7 only. The board moved in from the 160 mm first planned: the planner refuses a straight-down reach that
  far out, so the board's nearest row is 115 mm from the arm's turning axis.
- The grasp height (20 mm) and the gripper's opening around a piece are not measured on a real gripper.

## Not measured yet

- Whether the arm picks and places real pieces, and how often a piece lands upright on its point.
- How often a real camera reads the board right, in real light.
- The calibration's error on a real arm.
- How warm the gripper servo gets holding a piece over its point for up to a minute, over a long game.
- Whether the jaws opening to let go (pieces stand 13 mm apart) knock a neighbouring piece.
- How long a turn takes (the planned motion of one move is about 17 seconds, plus the `ok`).
- The cost of a game.

## Stop it

In Robot App Store, press Space or Esc. In a terminal, press Ctrl+C: the arm folds back to rest. Press
Ctrl+C a second time to stop the arm where it is. Type `stop` to stop the current move and keep the app
running.

## Credits

`modules/effects.py` and `modules/frames.py` are copied from Tell It (our own app, Apache-2.0), with their
headers. The layout of `modules/arms.py` follows Tell It's.

Inspired by the g1d-gomoku skill in Unitree RobotSkills (github.com/unitreerobotics/unitree_robotskills, Apache-2.0, commit 8385ad7), where a Unitree G1-D plays 19x19 gomoku with four cameras and a human release confirmation. This app is an independent, simplified adaptation for small desktop arms on a 7x7 board; it is not made, tested or endorsed by Unitree. Move rule after skills/g1d-gomoku/src/gomoku_engine.py.

No code was copied: the engine, the board reader, the mat and the motion are our own.

Not affiliated with or endorsed by Unitree.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
