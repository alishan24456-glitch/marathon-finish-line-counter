#!/usr/bin/env python3
"""
Marathon Finish Line Counter -- race finish analytics

Runner tracking across a finish-line zone from one fixed
camera: finishers counted per direction, finish rate per
minute, FINISH SURGE and LINE BLOCKED flags, a live board
and a timestamped event log. This is visible-finishers
analytics from one camera view -- it is NOT official
timing, chip results, or a race placing system.

What it does:
    * Detection -- YOLOv8n via OpenCV DNN (yolov8n.onnx
      shipped in this package, no torch/ultralytics at
      run time), every 3rd frame, COCO person class,
      confidence threshold --conf (default 0.18).
      Detection runs whole-frame plus tiled 2x2 (four
      overlapping 768x432 tiles upscaled to 1280x720):
      the whole frame sees a close runner's feet, which
      every tile clips, and the tiles find runners still
      far down the road early. Tile-clipped partial
      boxes never win de-duplication over a whole box.
    * Finish line -- a horizontal line across the road
      in the 1280x720 working frame (default y = 520,
      x from 380 to 1280, fitted to the demo footage;
      redraw LINE_Y / LINE_X for your own camera). The
      crossing point is the runner's feet (bottom-centre
      of the box), the ground-plane point. A tracked
      runner whose feet cross the line top-to-bottom
      (running towards and past the camera) counts as a
      FINISHER; bottom-to-top counts as REVERSE (wrong
      way / going back). A hysteresis band either side
      of the line stops a runner standing on the line
      being counted repeatedly.
    * Re-identification -- each runner gets an appearance
      signature (HSV colour histogram of torso/legs:
      shirt and shorts colours). A track that fragments
      in the crowd and re-forms is matched back to the
      counted identity by appearance, so the SAME runner
      is never counted twice: Person 1 stays Person 1
      even if detection drops and re-acquires them. A
      large runner first detected already past the line
      (feet clipped by the frame edge while crossing)
      and moving down-frame also counts once.
    * Finish rate -- finishers in the trailing 60 s
      window, shown as finishers per minute (in the
      first minute of a run the window is still filling,
      so the rate understates the true pace).
    * FINISH SURGE flag when >= --surge-count (default
      6) finishers cross inside --surge-window seconds
      (default 15 s), sustained for --flag-seconds
      (default 3 s). LINE BLOCKED when one runner dwells
      inside the finish-line zone (line +/- --line-band
      px, default 45) for >= --blocked-seconds
      (default 6 s) -- someone stopped on the line.
    * Live board in the bottom strip, a timestamped
      event log and an end-of-run summary next to the
      output video.

Honest limits -- read before trusting a number:
    * Visible finishers in one view only. Runners hidden
      behind others, outside the line segment, or missed
      by the detector are not counted; a packed finish
      merges into fewer boxes and under-counts. Re-ID
      by clothing colour stops a fragmented track
      double-counting one runner, but two runners in
      near-identical kit crossing together can still be
      merged into one identity.
    * Direction is image direction: FINISHER means feet
      crossed the line towards/past the camera. Place
      the camera so the race runs towards it, or flip
      the meaning for your setup. It does not read bib
      numbers and knows nothing about who anyone is.
    * If the camera moves, the fixed line no longer sits
      on the road where you drew it.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered finish straight with
                the same line, fed through the SAME
                tracking / crossing logic via a colour-blob
                detection source on the rendered pixels;
                it never reads ground truth. Internal
                logic check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python marathon_finish_line_counter.py --source pick
    python marathon_finish_line_counter.py
    python marathon_finish_line_counter.py --source 0
    python marathon_finish_line_counter.py --source race.mp4 --loop --out demo.mp4
    python marathon_finish_line_counter.py --simulate --duration 31 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_W, CANVAS_H = VIDEO_W, VIDEO_H + STRIP_H
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "yolov8n.onnx")
PERSON = 0
# Finish line fitted to the demo footage: a horizontal
# line across the road, runners approaching the camera.
# The segment starts at x=380 so the pavement on the
# left (spectators) is outside the counted line.
LINE_Y = 520
LINE_X = (380, 1280)
HYST = 18          # hysteresis half-band for side flips
TRACK_COLOURS = [(255, 0, 255), (0, 255, 255), (0, 255, 0),
                 (255, 128, 0), (128, 0, 255), (0, 128, 255),
                 (255, 255, 0), (255, 0, 128)]


def feet_of(box):
    x, y, w, h = box
    return (x + w / 2, y + h)


def side_of(feet):
    """-1 above the line (still racing), +1 below it
    (finished / past the camera), 0 inside hysteresis
    or outside the counted segment."""
    if not (LINE_X[0] <= feet[0] <= LINE_X[1]):
        return 0
    if feet[1] < LINE_Y - HYST:
        return -1
    if feet[1] > LINE_Y + HYST:
        return 1
    return 0


class YoloPeople:
    """YOLOv8n person detection through OpenCV DNN,
    tiled 2x2 so runners far down the road are found."""

    def __init__(self, model=MODEL, conf=0.25):
        self.net = cv2.dnn.readNetFromONNX(model)
        self.conf = conf

    def _detect_frame(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     (0, 0, 0), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]
        scores = out[4 + PERSON]
        idx = np.where(scores > self.conf)[0]
        boxes, confs = [], []
        for j in idx:
            cx = out[0, j] / 640 * WORK_W
            cy = out[1, j] / 640 * WORK_H
            w = out[2, j] / 640 * WORK_W
            h = out[3, j] / 640 * WORK_H
            boxes.append([cx - w / 2, cy - h / 2, w, h])
            confs.append(float(scores[j]))
        dets = []
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, confs,
                                    self.conf, 0.45)
            for k in np.array(keep).flatten():
                dets.append((tuple(boxes[k]), confs[k],
                             "person"))
        return dets

    def detect(self, frame):
        # Overlapping 768x432 tiles (not exact halves, so
        # a runner crossing a tile boundary is still
        # whole in at least one tile and partial boxes
        # de-duplicate against the full box by IoU).
        dets = []
        # Whole-frame pass first: a runner close to the
        # camera is clipped by every tile, and only the
        # whole frame sees their feet. Tiles then add
        # the smaller, farther runners.
        for box, conf, label in self._detect_frame(frame):
            dets.append((box, conf, label, False))
        tw, th = 768, 432
        scale = tw / WORK_W
        for ty in (0, WORK_H - th):
            for tx in (0, WORK_W - tw):
                tile = cv2.resize(
                    frame[ty:ty + th, tx:tx + tw],
                    (WORK_W, WORK_H))
                for (x, y, w, h), conf, label in \
                        self._detect_frame(tile):
                    box = (tx + x * scale, ty + y * scale,
                           w * scale, h * scale)
                    # A box clipped by a tile edge (feet
                    # cut off at the tile boundary) must
                    # never win de-duplication over the
                    # whole runner seen in another tile:
                    # its feet point is wrong, and feet
                    # decide the finish crossing.
                    clipped = (
                        (ty + th < WORK_H
                         and box[1] + box[3] >= ty + th - 6)
                        or (ty > 0 and box[1] <= ty + 6)
                        or (tx + tw < WORK_W
                            and box[0] + box[2] >= tx + tw - 6)
                        or (tx > 0 and box[0] <= tx + 6))
                    dets.append((box, conf, label, clipped))
        # De-duplicate tile overlaps, whole boxes first,
        # then by confidence.
        dets.sort(key=lambda d: (d[3], -d[1]))
        uniq = []
        for det in dets:
            x, y, w, h = det[0]
            cx, cy = x + w / 2, y + h / 2
            dup = False
            for u in uniq:
                ux, uy, uw, uh = u[0]
                ix = max(0.0, min(x + w, ux + uw) -
                         max(x, ux))
                iy = max(0.0, min(y + h, uy + uh) -
                         max(y, uy))
                inter = ix * iy
                union = w * h + uw * uh - inter
                ucx, ucy = ux + uw / 2, uy + uh / 2
                # Containment: a legs-only partial box
                # inside a full runner box (common when a
                # runner is close to the camera) is the
                # same person, not a second runner.
                smaller = min(w * h, uw * uh)
                contained = smaller > 0 and \
                    inter / smaller > 0.70
                if contained or \
                        (union > 0 and inter / union > 0.30) or \
                        (cx - ucx) ** 2 + (cy - ucy) ** 2 <= 625:
                    dup = True
                    break
            if not dup:
                uniq.append(det)
        return [(box, conf, label)
                for box, conf, label, _c in uniq]


def blob_detections(frame):
    """Simulation colour-blob source: magenta figures,
    judged from rendered pixels only."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (140, 120, 80), (160, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    for c in cnts:
        if cv2.contourArea(c) > 500:
            x, y, w, h = cv2.boundingRect(c)
            dets.append(((float(x), float(y), float(w),
                          float(h)), 1.0, "person"))
    return dets


def appearance_hist(frame, box):
    """HSV colour histogram of the runner's torso and
    legs (shirt/shorts colours) -- the re-ID signature.
    Centre crop avoids background and other runners."""
    x, y, w, h = [int(v) for v in box]
    x1 = max(0, x + int(w * 0.25)); x2 = min(
        frame.shape[1], x + int(w * 0.75))
    y1 = max(0, y + int(h * 0.15)); y2 = min(
        frame.shape[0], y + int(h * 0.85))
    if x2 - x1 < 6 or y2 - y1 < 12:
        return None
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8],
                        [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def hist_similarity(a, b):
    if a is None or b is None:
        return 0.0
    return float(cv2.compareHist(a, b,
                                 cv2.HISTCMP_CORREL))


class Track:
    _next = 1

    def __init__(self, box, t, hist=None):
        self.id = Track._next
        Track._next += 1
        self.box = box
        self.centre = self._centre(box)
        self.vel = (0.0, 0.0)
        self.first = self.last = t
        self.missed = 0
        self.side = side_of(feet_of(box))
        self.prev_feet_y = feet_of(box)[1]
        self.pending_side = 0
        self.pending_count = 0
        self.zone_since = None
        self.hist = hist
        self.counted = False
        self.finisher_no = None
        self.born_side = self.side
        self.born_t = t

    @staticmethod
    def _centre(box):
        x, y, w, h = box
        return (x + w / 2, y + h / 2)

    def update(self, box, t, dt):
        c = self._centre(box)
        if dt > 0:
            vx = (c[0] - self.centre[0]) / dt
            vy = (c[1] - self.centre[1]) / dt
            self.vel = (0.7 * self.vel[0] + 0.3 * vx,
                        0.7 * self.vel[1] + 0.3 * vy)
        self.box, self.centre = box, c
        self.last, self.missed = t, 0


class Monitor:
    """Tracking + finish-line crossings + rate + flags."""

    def __init__(self, args):
        self.args = args
        self.tracks = []
        self.events = []
        self.rounds = self.detections = 0
        self.tracks_total = self.peak_people = 0
        self.people_now = 0
        self.finishers = self.reverse = 0
        self.finish_times = []
        self.in_zone = self.peak_in_zone = 0
        self.longest_dwell = 0.0
        self.elapsed = 0.0
        self._last_t = None
        # flag name -> [since, fired, count, active, last]
        self.flags = {}
        self.counted_identities = []  # (hist, t, x)

    def reset_inflight(self, t):
        self.events.append(
            (t, "tracks reset at loop wrap (finisher "
                "totals kept)"))
        self.tracks = []
        self.in_zone = 0

    def _flag(self, name, condition, sustain, t, detail):
        # A brief detection flicker (<= 1.5 s below the
        # threshold) does not reset the sustain streak;
        # runners in a crowd drop in and out of
        # detection round to round.
        st = self.flags.setdefault(
            name, [None, False, 0, False, None])
        if condition:
            if st[0] is None:
                st[0], st[1] = t, False
            st[4] = t
            held = t - st[0]
            st[3] = held >= sustain
            if st[3] and not st[1]:
                st[1] = True
                st[2] += 1
                self.events.append(
                    (t, f"{name}: {detail} "
                        f"(sustained {held:.1f} s)"))
        elif st[0] is not None and st[4] is not None \
                and t - st[4] <= 1.5:
            st[3] = False
        else:
            st[0], st[1], st[3], st[4] = None, False, False, None

    def rate_per_minute(self, t):
        return sum(1 for ft in self.finish_times
                   if t - ft <= 60.0)

    def update(self, dets, t, frame=None):
        self.rounds += 1
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        self.elapsed = max(self.elapsed, t)
        self.detections += len(dets)
        pairs = []
        for tr in self.tracks:
            gap = min(t - tr.last, 1.0)
            px = tr.centre[0] + tr.vel[0] * gap
            py = tr.centre[1] + tr.vel[1] * gap
            for det in dets:
                c = Track._centre(det[0])
                d = math.hypot(c[0] - px, c[1] - py)
                if d < 220.0:
                    pairs.append((d, tr, det))
        pairs.sort(key=lambda p: p[0])
        matched_t, matched_d = set(), set()
        for _d, tr, det in pairs:
            if id(tr) in matched_t or id(det) in matched_d:
                continue
            matched_t.add(id(tr)); matched_d.add(id(det))
            tr.update(det[0], t, dt)
            if frame is not None and det[0][3] > 90:
                h = appearance_hist(frame, det[0])
                if h is not None:
                    tr.hist = h
        for tr in self.tracks:
            if id(tr) not in matched_t:
                tr.missed += 1
        for det in dets:
            if id(det) not in matched_d:
                hist = appearance_hist(frame, det[0]) \
                    if frame is not None else None
                tr = Track(det[0], t, hist)
                # Re-ID: if this looks like a runner who
                # was already counted (same kit colours,
                # recent, nearby), it is the same person
                # re-acquired -- never count them again.
                if hist is not None:
                    for ch, ct, cx in \
                            self.counted_identities:
                        if t - ct <= 4.0 and abs(
                                feet_of(det[0])[0] - cx) < 420 \
                                and hist_similarity(
                                    hist, ch) > 0.72:
                            tr.counted = True
                            break
                self.tracks.append(tr)
                self.tracks_total += 1
        self.tracks = [tr for tr in self.tracks
                       if tr.missed <= 15]
        self.people_now = 0
        self.in_zone = 0
        longest_dwell = 0.0
        for tr in self.tracks:
            if tr.missed:
                continue
            self.people_now += 1
            feet = feet_of(tr.box)
            side = side_of(feet)
            # A feet jump of >120 px in one round is an
            # identity switch (track re-matched to a
            # different runner), not a crossing: adopt
            # the new side without counting.
            if abs(feet[1] - tr.prev_feet_y) > 120:
                tr.side = side
                tr.pending_side = 0
                tr.pending_count = 0
            tr.prev_feet_y = feet[1]
            # A crossing must hold on the new side for
            # 2 consecutive rounds: a one-round partial
            # box (legs only, torso only) as a runner
            # passes the camera must not invent a
            # crossing in either direction.
            if side and tr.side and side != tr.side:
                if tr.pending_side == side:
                    tr.pending_count += 1
                else:
                    tr.pending_side = side
                    tr.pending_count = 1
                if tr.pending_count >= 2:
                    if side == 1 and not tr.counted:
                        tr.counted = True
                        if tr.hist is not None:
                            self.counted_identities.append(
                                (tr.hist, t, feet[0]))
                        self.finishers += 1
                        tr.finisher_no = self.finishers
                        self.finish_times.append(t)
                        self.events.append(
                            (t, f"FINISHER #{tr.id} crossed "
                                f"the line (total "
                                f"{self.finishers})"))
                    elif side == -1:
                        self.reverse += 1
                        self.events.append(
                            (t, f"REVERSE #{tr.id} crossed "
                                f"back over the line (total "
                                f"{self.reverse})"))
                    tr.side = side
                    tr.pending_side = 0
                    tr.pending_count = 0
            elif side:
                if not tr.side:
                    tr.side = side
                tr.pending_side = 0
                tr.pending_count = 0
            # Born past the line: a big runner first seen
            # below the line, moving down-frame, crossed
            # while clipped/undetected -- count once.
            if (not tr.counted and tr.born_side >= 0
                    and feet[1] > LINE_Y + HYST
                    and tr.box[3] > 200
                    and (tr.vel[1] > 0 or tr.vel[0] > 30)
                    and LINE_X[0] <= feet[0] <= LINE_X[1]
                    and t - tr.born_t >= 0.13):
                tr.counted = True
                if tr.hist is not None:
                    self.counted_identities.append(
                        (tr.hist, t, feet[0]))
                self.finishers += 1
                tr.finisher_no = self.finishers
                self.finish_times.append(t)
                self.events.append(
                    (t, f"FINISHER #{tr.id} first seen past "
                        f"the line (total "
                        f"{self.finishers})"))
            in_band = (LINE_X[0] <= feet[0] <= LINE_X[1]
                       and abs(feet[1] - LINE_Y)
                       <= self.args.line_band)
            if in_band:
                self.in_zone += 1
                if tr.zone_since is None:
                    tr.zone_since = t
                longest_dwell = max(
                    longest_dwell, t - tr.zone_since)
            else:
                tr.zone_since = None
        self.peak_people = max(self.peak_people,
                               self.people_now)
        self.peak_in_zone = max(self.peak_in_zone,
                                self.in_zone)
        self.longest_dwell = max(self.longest_dwell,
                                 longest_dwell)
        self.current_dwell = longest_dwell
        recent = sum(1 for ft in self.finish_times
                     if t - ft <= self.args.surge_window)
        self._flag(
            "FINISH SURGE",
            recent >= self.args.surge_count,
            self.args.flag_seconds, t,
            f"{recent} finishers in "
            f"{self.args.surge_window:.0f} s")
        self._flag(
            "LINE BLOCKED",
            longest_dwell >= self.args.blocked_seconds,
            0.5, t,
            f"runner dwelling on the line "
            f"{longest_dwell:.1f} s")

    def active_flags(self):
        return [n for n, st in self.flags.items() if st[3]]


def _figure(img, x, feet_y, h):
    """Magenta runner: body ellipse + head, feet at
    feet_y, total height h."""
    w = max(14, int(h * 0.34))
    cv2.ellipse(img, (int(x), int(feet_y - h * 0.42)),
                (w // 2, int(h * 0.42)), 0, 0, 360,
                (255, 0, 255), -1)
    cv2.circle(img, (int(x), int(feet_y - h * 0.92)),
               max(7, int(h * 0.13)), (255, 0, 255), -1)


def render_sim(t):
    """Rendered finish straight, same line, judged from
    pixels only. Runners approach the camera (feet move
    down-frame and grow), cross the line and exit; two
    go back the wrong way; one stops on the line
    (LINE BLOCKED should fire) and the steady stream
    should trip FINISH SURGE."""
    img = np.full((WORK_H, WORK_W, 3), (80, 110, 70),
                  np.uint8)                      # verges
    # Road trapezoid narrowing to the horizon.
    road = np.array([(330, 720), (560, 150), (980, 150),
                     (1280, 720)], np.int32)
    cv2.fillPoly(img, [road], (70, 70, 70))
    cv2.line(img, (LINE_X[0], LINE_Y), (LINE_X[1], LINE_Y),
             (255, 255, 255), 6)
    # Finishers: spawn every 1.4 s in rotating lanes,
    # feet travel 170 -> 800 over 5 s, height grows
    # with depth. Lanes stay clear of the blocked
    # figure at x=440.
    lanes = [620, 760, 900, 1040, 1160]
    k = 0
    spawn = 0.0
    while spawn <= t:
        age = t - spawn
        if age <= 5.0:
            frac = age / 5.0
            feet_y = 170 + frac * 630
            x = lanes[k % len(lanes)] + frac * 60
            h = 60 + frac * 230
            _figure(img, x, feet_y, h)
        k += 1
        spawn += 1.4
    # Two reverse runners (bottom -> top) mid-run.
    for start, lane in ((9.0, 540), (19.0, 540)):
        age = t - start
        if 0 <= age <= 5.0:
            frac = age / 5.0
            feet_y = 800 - frac * 630
            h = 290 - frac * 230
            _figure(img, lane, feet_y, h)
    # One runner stopped on the line from t=3.
    if t >= 3.0:
        _figure(img, 440, LINE_Y + 4, 210)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)
    return img


def draw_canvas(frame, mon, t):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (28, 28, 28),
                     np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    band = mon.args.line_band
    overlay = small.copy()
    cv2.rectangle(
        overlay,
        (int(LINE_X[0] * sx), int((LINE_Y - band) * sy)),
        (int(LINE_X[1] * sx), int((LINE_Y + band) * sy)),
        (0, 200, 255), -1)
    small = cv2.addWeighted(overlay, 0.14, small, 0.86, 0)
    cv2.line(small, (int(LINE_X[0] * sx), int(LINE_Y * sy)),
             (int(LINE_X[1] * sx), int(LINE_Y * sy)),
             (255, 255, 255), 3)
    label = f"FINISH LINE  in zone: {mon.in_zone}"
    lx = int(LINE_X[0] * sx) + 8
    ly = int((LINE_Y - band) * sy) - 10
    cv2.rectangle(small, (lx - 6, ly - 24),
                  (lx + 14 + len(label) * 11, ly + 4),
                  (20, 20, 20), -1)
    cv2.putText(small, label, (lx, ly - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 200, 255), 2)
    for tr in mon.tracks:
        if tr.missed > 3:
            continue
        x, y, w, h = tr.box
        col = TRACK_COLOURS[(tr.id - 1) % len(TRACK_COLOURS)]
        q1 = (int(x * sx), int(y * sy))
        q2 = (int((x + w) * sx), int((y + h) * sy))
        cv2.rectangle(small, q1, q2, col, 2)
        feet = feet_of(tr.box)
        cv2.circle(small, (int(feet[0] * sx),
                           int(feet[1] * sy)), 5, col, -1)
        if tr.finisher_no is not None:
            label = f"F{tr.finisher_no}"
            ly = max(24, q1[1])
            cv2.rectangle(small, (q1[0], ly - 24),
                          (q1[0] + 14 + len(label) * 11, ly),
                          (20, 20, 20), -1)
            cv2.putText(small, label, (q1[0] + 6, ly - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        col, 2)
    canvas[:VIDEO_H, :VIDEO_W] = small
    by = VIDEO_H
    active = mon.active_flags()
    if active:
        status = "  |  ".join(active)
        head_col = (40, 40, 180)
    else:
        status = (f"FINISHERS {mon.finishers}   "
                  f"REVERSE {mon.reverse}   "
                  f"RATE {mon.rate_per_minute(t)}/min")
        head_col = (70, 110, 60)
    cv2.rectangle(canvas, (0, by), (CANVAS_W, by + 52),
                  head_col, -1)
    cv2.putText(canvas, status[:58], (18, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s",
                (CANVAS_W - 150, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2)
    rows = [
        f"runners now {mon.people_now} peak "
        f"{mon.peak_people}  in finish zone now "
        f"{mon.in_zone} peak {mon.peak_in_zone}",
        f"longest line dwell {mon.longest_dwell:.1f}s  "
        f"finish rate (trailing 60s) "
        f"{mon.rate_per_minute(t)}/min",
        f"track segments {mon.tracks_total}  person "
        f"detections {mon.detections}  rounds {mon.rounds}",
    ]
    flag_txt = ", ".join(
        f"{n} x{st[2]}" for n, st in mon.flags.items()
        if st[2]) or "none yet"
    rows.append("flags: " + flag_txt)
    for i, row in enumerate(rows[:4]):
        cv2.putText(canvas, row, (18, by + 84 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (220, 220, 220), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"),
                   ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--surge-count", type=int, default=6)
    ap.add_argument("--surge-window", type=float,
                    default=15.0)
    ap.add_argument("--blocked-seconds", type=float,
                    default=6.0)
    ap.add_argument("--line-band", type=int, default=45)
    ap.add_argument("--flag-seconds", type=float, default=3.0)
    ap.add_argument("--conf", type=float, default=0.18)
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    mon = Monitor(args)
    cap = detector = None
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit()
                               else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        detector = YoloPeople(conf=args.conf)

    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (CANVAS_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    mon.events.append(
                        (t, f"video loop {loops} (source "
                            f"restarted; tracks reset)"))
                    mon.reset_inflight(t)
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 2 == 0:
            dets = blob_detections(frame) if args.simulate \
                else detector.detect(frame)
            mon.update(dets, t, frame)
        canvas = draw_canvas(frame, mon, t)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Marathon Finish Line Counter", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in mon.events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    overall = (60.0 * mon.finishers / mon.elapsed
               if mon.elapsed > 0 else 0.0)
    lines = [f"frames written: {i + 1}",
             f"detection rounds: {mon.rounds}",
             f"video loops: {loops}",
             f"person detections: {mon.detections}",
             f"track segments: {mon.tracks_total}",
             f"peak runners: {mon.peak_people}",
             f"runners at end: {mon.people_now}",
             f"finishers (towards/past camera): "
             f"{mon.finishers}",
             f"reverse crossings: {mon.reverse}",
             f"finish rate trailing 60s at end: "
             f"{mon.rate_per_minute(mon.elapsed)}/min",
             f"overall finish rate: {overall:.1f}/min",
             f"peak in finish zone: {mon.peak_in_zone}",
             f"in finish zone at end: {mon.in_zone}",
             f"longest line dwell: "
             f"{mon.longest_dwell:.1f}s"]
    for name, st in mon.flags.items():
        lines.append(f"flag {name}: {st[2]}")
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(mon.events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
