# Marathon Finish Line Counter

Race finish analytics from one fixed camera: runners tracked across
a finish-line zone, finishers counted per direction, finish rate per
minute, and FINISH SURGE / LINE BLOCKED flags. This counts visible
finishers in one camera view — it is **not** official timing, chip
results, or a placing system, and it does not read bib numbers.
Built by Abdul Hanan.

## What it does

- **Detection:** YOLOv8n via OpenCV DNN (`yolov8n.onnx` shipped in
  this package, no torch/ultralytics at run time), every 3rd frame,
  COCO person class, confidence threshold `--conf` (default 0.25).
  Detection runs whole-frame plus tiled 2×2 (four overlapping
  768×432 tiles upscaled to 1280×720): the whole frame sees a close
  runner's feet, which every tile clips, and the tiles find runners
  still far down the road early. Tile-clipped partial boxes never
  win de-duplication over a whole box.
- **Finish line:** a horizontal line across the road in the
  1280×720 working frame (default y = 520, x from 380 to 1280,
  fitted to the demo footage; redraw `LINE_Y` / `LINE_X` for your
  own camera). The crossing point is the runner's feet
  (bottom-centre of the box). Feet crossing top-to-bottom (running
  towards and past the camera) count as a **FINISHER**;
  bottom-to-top counts as **REVERSE**. A hysteresis band plus a
  2-round confirmation stop a runner standing on the line — or a
  one-round partial box as they pass the camera — being counted
  repeatedly or in the wrong direction.
- **Finish rate:** finishers in the trailing 60 s window, shown as
  finishers per minute (in the first minute the window is still
  filling, so it understates the true pace).
- **FINISH SURGE** when ≥ `--surge-count` (default 6) finishers
  cross inside `--surge-window` seconds (default 15 s), sustained
  for `--flag-seconds` (default 3 s). **LINE BLOCKED** when one
  runner dwells inside the finish-line zone (line ± `--line-band`
  px, default 45) for ≥ `--blocked-seconds` (default 6 s) —
  someone stopped on the line.
- Live board, timestamped event log, end-of-run summary.

## Honest limits

- **Visible finishers in one view only.** Runners hidden behind
  others, outside the line segment, or missed by the detector are
  not counted; a packed finish merges into fewer boxes and
  under-counts. Counts are track segments, not distinct people
  (82 track segments in the 30 s demo) — a track that fragments in
  the crowd and re-forms across the line can double-count one
  runner, and a runner first seen already on the line is not
  counted at all (the first runner in the demo clip is missed this
  way, once per loop).
- **Direction is image direction:** FINISHER means feet crossed the
  line towards/past the camera. Place the camera so the race runs
  towards it, or flip the meaning for your setup.
- Small extra boxes still appear occasionally (e.g. a legs-only box
  on a runner passing very close to the camera); the crossing
  confirmation keeps them from inventing finishers, but the
  runners-now count can include them.
- If the camera moves, the fixed line no longer sits on the road
  where you drew it.

## Demo (real footage, honest note)

Real-mode run on fresh free-licence Pexels footage (Zurich marathon
runners approaching and passing a fixed camera, video 11769129,
https://www.pexels.com/video/11769129/ — 8.8 s clip looped to
30 s, tracks reset at each wrap, finisher totals kept, so the same
runners are counted again each loop): 900 frames, 300 detection
rounds, 1,906 person detections, 82 track segments, peak 10
runners in view, **28 finishers** (8 per full loop), **0 reverse
crossings**, peak 3 in the finish zone, longest line dwell 0.9 s,
finish rate 28/min trailing-60 s at the end (56.2/min overall —
inflated by the looping, stated plainly). **FINISH SURGE fired
once** (7.5 s) on the real footage. **LINE BLOCKED did not fire**
— nobody stops on the line in this clip. Plainly: there is no
finish arch, tape, or painted finish line in this footage — the
line is virtual, drawn across the road, and this is a mid-race
street section, not an actual finish straight.

Simulation (`--simulate`, rendered finish straight with the same
line, same pipeline, judged from rendered pixels only — internal
logic check, never the demo): 930 frames, 310 rounds, 20 finishers,
2 reverse crossings, longest line dwell 27.9 s, **both flags fired
once each** — so LINE BLOCKED and the reverse direction are
verified in simulation only.

## Run it (Windows CMD)

```
pip install -r requirements.txt
python marathon_finish_line_counter.py --source pick
python marathon_finish_line_counter.py
python marathon_finish_line_counter.py --source 0
python marathon_finish_line_counter.py --source race.mp4 --loop --out demo.mp4
python marathon_finish_line_counter.py --simulate --duration 31 --out sim.mp4
```

No arguments (or `--source pick`) opens a file picker. Press Q to quit.
Outputs: the video plus `<name>_events.log` and `<name>_summary.txt`.
