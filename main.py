#!/usr/bin/env python3
from pathlib import Path
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib
import os
import csv
import time
import argparse
import hailo
import math

from hailo_apps.hailo_app_python.core.gstreamer.gstreamer_app import app_callback_class
from hailo_apps.hailo_app_python.apps.detection.detection_pipeline import GStreamerDetectionApp

DEFAULT_CSV = "/home/pi/smartline_sessions.csv"
SEEK_DELAY_SEC = 0.8
BUS_POLL_TIMEOUT_NS = 3 * Gst.SECOND

def ensure_csv(path: str):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow([
                "video", "id", "session_index",
                "start_frame", "start_time_s",
                "end_frame", "end_time_s",
                "duration_s"
            ])
        print("✅ CSV created:", os.path.abspath(path))

def write_row(path: str, row):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)

def get_fps_from_pad(pad, default_fps=30.0) -> float:
    try:
        caps = pad.get_current_caps()
        if caps is None or caps.get_size() == 0:
            return default_fps
        s = caps.get_structure(0)
        if not s.has_field("framerate"):
            return default_fps
        num, den = s.get_fraction("framerate")
        if den == 0:
            return default_fps
        fps = float(num) / float(den)
        return fps if fps > 0 else default_fps
    except Exception:
        return default_fps

def is_person(det) -> bool:
    label = (det.get_label() or "").strip().lower()
    if label == "person":
        return True
    try:
        return det.get_class_id() == 0
    except Exception:
        return False

def bbox_iou(box1, box2) -> float:
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
        return 0.0
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    a1 = (x1_max - x1_min) * (y1_max - y1_min)
    a2 = (x2_max - x2_min) * (y2_max - y2_min)
    union = a1 + a2 - inter_area
    return inter_area / union if union > 0 else 0.0

def nms_suppress_with_meta(dets, iou_thr: float):
    """
    Greedy NMS for per-frame duplicate suppression.
    dets: list of dicts {bbox:[x1,y1,x2,y2], conf:float, uid:int|None}
    """
    if not dets:
        return []
    dets_sorted = sorted(dets, key=lambda d: d["conf"], reverse=True)
    kept = []
    for det in dets_sorted:
        if all(bbox_iou(det["bbox"], k["bbox"]) < iou_thr for k in kept):
            kept.append(det)
    return kept

class SimpleTracker:
    """IoU + center-distance tracker to keep IDs stable when boxes jitter."""

    def __init__(self, iou_match=0.35, max_age=45, center_ratio=0.15):
        self.iou_match = iou_match
        self.max_age = max_age
        self.center_ratio = center_ratio

        self.next_id = 1
        self.tracks = {}  # id -> {"bbox":[x1,y1,x2,y2],"age":int,"last_seen":frame,"diag":float,"hits":int}

    @staticmethod
    def _center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @staticmethod
    def _diag(box):
        x1, y1, x2, y2 = box
        return math.hypot(x2 - x1, y2 - y1)

    def _center_distance_ratio(self, box, ref_box, ref_diag):
        cx1, cy1 = self._center(box)
        cx2, cy2 = self._center(ref_box)
        dist = math.hypot(cx1 - cx2, cy1 - cy2)
        denom = max(ref_diag, self._diag(box), 1.0)
        return dist / denom

    def update(self, detections, frame_idx):
        """detections: list[[x1,y1,x2,y2,conf]] -> list of track ids (or -1)."""
        if not detections:
            for tid in list(self.tracks.keys()):
                self.tracks[tid]["age"] += 1
                if self.tracks[tid]["age"] > self.max_age:
                    self.tracks.pop(tid, None)
            return []

        det_ids = [-1] * len(detections)
        unmatched_tracks = set(self.tracks.keys())

        for det_idx, det in enumerate(detections):
            det_box = det[:4]
            best_track = None
            best_score = -1.0

            for tid in list(unmatched_tracks):
                t = self.tracks[tid]
                iou = bbox_iou(det_box, t["bbox"])
                center_ratio = self._center_distance_ratio(det_box, t["bbox"], t["diag"])
                gated = (iou >= self.iou_match) or (center_ratio <= self.center_ratio)
                if not gated:
                    continue
                score = iou - 0.5 * center_ratio
                if score > best_score:
                    best_score = score
                    best_track = tid

            if best_track is not None:
                t = self.tracks[best_track]
                t["bbox"] = det_box
                t["diag"] = self._diag(det_box)
                t["age"] = 0
                t["last_seen"] = frame_idx
                t["hits"] = t.get("hits", 0) + 1
                det_ids[det_idx] = best_track
                unmatched_tracks.discard(best_track)

        for det_idx, det in enumerate(detections):
            if det_ids[det_idx] != -1:
                continue
            new_id = self.next_id
            self.next_id += 1
            self.tracks[new_id] = {
                "bbox": det[:4],
                "diag": self._diag(det[:4]),
                "age": 0,
                "last_seen": frame_idx,
                "hits": 1,
            }
            det_ids[det_idx] = new_id

        for tid in list(unmatched_tracks):
            self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.max_age:
                self.tracks.pop(tid, None)

        return det_ids

def element_set_property_safe(element, prop: str, value, label: str) -> bool:
    if element is None:
        return False
    try:
        if element.find_property(prop) is None:
            return False
        element.set_property(prop, value)
        print(f"✅ {label} {prop}={value}")
        return True
    except Exception as e:
        print(f"⚠️ could not set {label} {prop}: {e}")
        return False

def get_element_by_any_name(pipeline: Gst.Pipeline, names):
    for name in names:
        elem = pipeline.get_by_name(name)
        if elem is not None:
            return elem
    return None

class UserState(app_callback_class):
    def __init__(
        self,
        video_name: str,
        csv_path: str,
        deadzone_sec: float,
        heartbeat_sec: float,
        tracker_iou: float,
        tracker_buffer_frames: int,
        center_ratio: float,
        nms_iou: float,
    ):
        super().__init__()
        self.use_frame = False  # pipeline draws preview+boxes
        self.video_name = video_name
        self.csv_path = csv_path
        self.deadzone_sec = float(deadzone_sec)
        self.heartbeat_sec = float(heartbeat_sec)
        self.nms_iou = nms_iou

        self.fps = 30.0
        self.frame_idx = 0

        self.tracker = SimpleTracker(
            iou_match=tracker_iou,
            max_age=tracker_buffer_frames,
            center_ratio=center_ratio,
        )

        # session tracking
        self.entry_frame = {}
        self.last_seen = {}
        self.grace_until = {}
        self.active = {}
        self.session_idx = {}

        ensure_csv(self.csv_path)
        print("CSV path:", os.path.abspath(self.csv_path))

        # heartbeat totals since last heartbeat
        self.last_heartbeat = time.time()
        self.hb_total_person_dets = 0
        self.hb_unique_ids_seen = set()
        self.hb_max_active_sessions = 0
        self.hb_frames = 0
        self.hb_sessions_closed = 0
        self.hb_tracks_created = 0

    def close_session(self, pid: int, end_frame: int):
        start_f = self.entry_frame.pop(pid, self.last_seen.get(pid, end_frame))
        end_f = self.last_seen.pop(pid, start_f)
        dur = max(0.0, (end_f - start_f) / float(self.fps))
        idx_ = self.session_idx.get(pid, 1)

        write_row(self.csv_path, [
            self.video_name, pid, idx_,
            start_f, start_f / float(self.fps),
            end_f, end_f / float(self.fps),
            round(dur, 3)
        ])
        self.active[pid] = False
        self.grace_until.pop(pid, None)
        self.hb_sessions_closed += 1

def probe_cb(pad, info, u: UserState, conf_min: float, stride: int):
    buf = info.get_buffer()
    if buf is None:
        return Gst.PadProbeReturn.OK

    u.frame_idx += 1
    frame_idx = u.frame_idx

    if stride > 1 and (frame_idx % stride) != 0:
        return Gst.PadProbeReturn.OK

    u.fps = get_fps_from_pad(pad, default_fps=u.fps)

    try:
        roi = hailo.get_roi_from_buffer(buf)
        dets = roi.get_objects_typed(hailo.HAILO_DETECTION)
    except Exception:
        return Gst.PadProbeReturn.OK

    person_dets = []
    for d in dets:
        conf = d.get_confidence()
        if conf < conf_min:
            continue
        if not is_person(d):
            continue
        bbox = d.get_bbox()
        x1 = int(bbox.xmin())
        y1 = int(bbox.ymin())
        x2 = int(bbox.xmax())
        y2 = int(bbox.ymax())
        uid = None
        try:
            track = d.get_objects_typed(hailo.HAILO_UNIQUE_ID)
            uid = track[0].get_id() if len(track) == 1 else None
        except Exception:
            uid = None
        person_dets.append({"bbox": [x1, y1, x2, y2], "conf": conf, "uid": uid})

    person_dets = nms_suppress_with_meta(person_dets, u.nms_iou)

    # Prefer Hailo tracker IDs; fall back to Python tracker only when missing.
    tracker_inputs = []
    tracker_indices = []
    final_ids = [-1] * len(person_dets)
    for idx, det in enumerate(person_dets):
        if det["uid"] is not None:
            final_ids[idx] = det["uid"]
        else:
            tracker_inputs.append(det["bbox"] + [det["conf"]])
            tracker_indices.append(idx)

    if tracker_inputs:
        tracker_results = u.tracker.update(tracker_inputs, frame_idx)
        for local_idx, pid in enumerate(tracker_results):
            final_ids[tracker_indices[local_idx]] = pid

    track_ids = final_ids

    seen_this_frame = set()
    ids_this_frame = set()

    for idx, pid in enumerate(track_ids):
        if pid == -1:
            continue
        ids_this_frame.add(pid)
        seen_this_frame.add(pid)

        if (pid not in u.active) or (not u.active[pid]):
            u.active[pid] = True
            u.entry_frame[pid] = frame_idx
            u.last_seen[pid] = frame_idx
            u.session_idx[pid] = u.session_idx.get(pid, 0) + 1
            u.hb_tracks_created += 1
        else:
            u.last_seen[pid] = frame_idx

        u.grace_until.pop(pid, None)

    # deadzone close
    grace_frames = max(1, int(u.deadzone_sec * u.fps))
    for pid in list(u.active.keys()):
        if not u.active.get(pid, False):
            continue
        if pid not in seen_this_frame and pid not in u.grace_until:
            u.grace_until[pid] = frame_idx + grace_frames
        if pid in u.grace_until and frame_idx > u.grace_until[pid]:
            u.close_session(pid, end_frame=frame_idx)

    # heartbeat totals
    unique_persons_this_frame = len(ids_this_frame)
    u.hb_total_person_dets += unique_persons_this_frame
    u.hb_unique_ids_seen.update(ids_this_frame)
    active_sessions = sum(1 for _, on in u.active.items() if on)
    u.hb_max_active_sessions = max(u.hb_max_active_sessions, active_sessions)
    u.hb_frames += 1

    now = time.time()
    if now - u.last_heartbeat >= u.heartbeat_sec:
        print(
            f"[HEARTBEAT] frame={frame_idx} fps~{u.fps:.1f} conf_min={conf_min} "
            f"TOTAL_since_last: frames={u.hb_frames} "
            f"person_ids_seen={u.hb_total_person_dets} "
            f"unique_ids_seen={len(u.hb_unique_ids_seen)} "
            f"max_active_sessions={u.hb_max_active_sessions} "
            f"sessions_closed={u.hb_sessions_closed} "
            f"tracks_created={u.hb_tracks_created} "
            f"csv={u.csv_path}"
        )
        u.last_heartbeat = now
        u.hb_total_person_dets = 0
        u.hb_unique_ids_seen.clear()
        u.hb_max_active_sessions = 0
        u.hb_frames = 0
        u.hb_sessions_closed = 0
        u.hb_tracks_created = 0

    return Gst.PadProbeReturn.OK

def dummy_callback(*_args, **_kwargs):
    return Gst.PadProbeReturn.OK

def schedule_seek(pipeline: Gst.Pipeline, start_sec: float):
    if start_sec <= 0:
        return False
    ns = int(start_sec * 1e9)
    ok = pipeline.seek_simple(
        Gst.Format.TIME,
        Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT,
        ns
    )
    print(f"✅ Seeked to {start_sec:.2f}s" if ok else "⚠️ Seek failed; starting from 0")
    return False

def perform_initial_seek(pipeline: Gst.Pipeline, start_sec: float):
    if start_sec <= 0:
        return False
    state_change, state, _ = pipeline.get_state(0)
    if state_change == Gst.StateChangeReturn.ASYNC or state != Gst.State.PLAYING:
        # Try again shortly once pipeline finishes preroll/transition
        return True
    return schedule_seek(pipeline, start_sec)

def apply_safe_tweaks_before_play(pipeline: Gst.Pipeline, force_fps: int, batch_size: int, sync: bool):
    # Put pipeline in READY so elements exist and accept properties cleanly
    pipeline.set_state(Gst.State.READY)
    pipeline.get_state(BUS_POLL_TIMEOUT_NS)

    hailonet = get_element_by_any_name(pipeline, ["inference_hailonet", "hailonet"])
    element_set_property_safe(hailonet, "batch-size", int(batch_size), "hailonet")
    element_set_property_safe(hailonet, "nms-score-threshold", 0.2, "hailonet")  # low enough; Python still filters

    tracker = get_element_by_any_name(pipeline, ["hailo_tracker", "hailotracker"])
    element_set_property_safe(tracker, "class-id", 0, "hailo_tracker")

    display = get_element_by_any_name(pipeline, ["hailo_display", "hailooverlay"])
    element_set_property_safe(display, "sync", bool(sync), "hailo_display")
    element_set_property_safe(display, "classes-to-display", "0", "hailo_display")

    fps_caps = pipeline.get_by_name("source_fps_caps")
    if fps_caps is not None and force_fps > 0 and fps_caps.find_property("caps") is not None:
        try:
            fps_caps.set_property("caps", Gst.Caps.from_string(f"video/x-raw, framerate={force_fps}/1"))
            print(f"✅ source fps capped to {force_fps} FPS")
        except Exception as e:
            print("⚠️ could not set source fps caps:", e)

def handle_bus_message(bus, msg, loop):
    mtype = msg.type
    if mtype == Gst.MessageType.ERROR:
        err, debug = msg.parse_error()
        print(f"❌ GStreamer error: {err} ({debug})")
        loop.quit()
    elif mtype == Gst.MessageType.WARNING:
        warn, debug = msg.parse_warning()
        print(f"⚠️ GStreamer warning: {warn} ({debug})")
    elif mtype == Gst.MessageType.EOS:
        print("End of video reached. Exiting.")
        loop.quit()
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--deadzone", type=float, default=30.0)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--force-fps", type=int, default=15)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--sync", action="store_true", help="Default is sync=false. Set to true for synced preview.")
    parser.add_argument("--heartbeat", type=float, default=30.0)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--track-iou", type=float, default=0.35, help="IoU threshold for associating detections to existing tracks.")
    parser.add_argument("--track-buffer", type=int, default=45, help="Frames to keep a track alive without a match.")
    parser.add_argument("--center-ratio", type=float, default=0.15, help="Normalized center distance allowed for matching.")
    parser.add_argument("--nms-iou", type=float, default=0.6, help="IoU threshold for per-frame duplicate suppression.")
    args, unknown = parser.parse_known_args()

    import sys
    sys.argv = [sys.argv[0], "-i", args.input] + unknown

    project_root = Path(__file__).resolve().parent.parent
    env_file = project_root / ".env"
    os.environ["HAILO_ENV_FILE"] = str(env_file)

    video_name = "rpi_camera" if args.input == "rpi" else os.path.basename(args.input)

    Gst.init(None)
    u = UserState(
        video_name,
        args.csv,
        args.deadzone,
        args.heartbeat,
        tracker_iou=args.track_iou,
        tracker_buffer_frames=args.track_buffer,
        center_ratio=args.center_ratio,
        nms_iou=args.nms_iou,
    )

    app = GStreamerDetectionApp(dummy_callback, u)
    pipeline = app.pipeline

    # ✅ Apply tweaks safely BEFORE PLAYING (prevents your segment warnings + missing overlay)
    apply_safe_tweaks_before_play(pipeline, args.force_fps, args.batch, sync=args.sync)

    identity = pipeline.get_by_name("identity_callback")
    if identity is None:
        raise RuntimeError("Could not find identity_callback in pipeline.")
    srcpad = identity.get_static_pad("src")
    if srcpad is None:
        raise RuntimeError("identity_callback has no src pad.")
    srcpad.add_probe(Gst.PadProbeType.BUFFER, lambda pad, info, _ud: probe_cb(pad, info, u, args.conf, args.stride), None)

    bus = pipeline.get_bus()
    bus.add_signal_watch()
    loop = GLib.MainLoop()
    bus.connect("message", handle_bus_message, loop)

    # Prefetch before PLAYING to reduce preroll hiccups
    pipeline.set_state(Gst.State.PAUSED)
    pipeline.get_state(BUS_POLL_TIMEOUT_NS)
    pipeline.set_state(Gst.State.PLAYING)

    # Optional seek (may still be unreliable on some long GOP files)
    if args.input != "rpi" and args.start_sec > 0:
        GLib.timeout_add(int(SEEK_DELAY_SEC * 1000), perform_initial_seek, pipeline, args.start_sec)

    try:
        loop.run()
    finally:
        end_frame = u.frame_idx
        for pid in list(u.active.keys()):
            if u.active.get(pid, False):
                u.close_session(pid, end_frame=end_frame)

        pipeline.set_state(Gst.State.NULL)
        print("Stopped cleanly. CSV:", os.path.abspath(u.csv_path))
