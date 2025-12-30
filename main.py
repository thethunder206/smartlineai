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

from hailo_apps.hailo_app_python.core.gstreamer.gstreamer_app import app_callback_class
from hailo_apps.hailo_app_python.apps.detection.detection_pipeline import GStreamerDetectionApp

DEFAULT_CSV = "/home/pi/smartline_sessions.csv"
SEEK_DELAY_SEC = 0.8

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

class UserState(app_callback_class):
    def __init__(self, video_name: str, csv_path: str, deadzone_sec: float, heartbeat_sec: float):
        super().__init__()
        self.use_frame = False  # pipeline draws preview+boxes
        self.video_name = video_name
        self.csv_path = csv_path
        self.deadzone_sec = float(deadzone_sec)
        self.heartbeat_sec = float(heartbeat_sec)

        self.fps = 30.0
        self.frame_idx = 0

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

def probe_cb(pad, info, u: UserState, conf_min: float, stride: int):
    buf = info.get_buffer()
    if buf is None:
        return Gst.PadProbeReturn.OK

    u.frame_idx += 1
    frame_idx = u.frame_idx

    if stride > 1 and (frame_idx % stride) != 0:
        return Gst.PadProbeReturn.OK

    u.fps = get_fps_from_pad(pad, default_fps=u.fps)

    roi = hailo.get_roi_from_buffer(buf)
    dets = roi.get_objects_typed(hailo.HAILO_DETECTION)

    seen_this_frame = set()
    person_dets_this_frame = 0
    ids_this_frame = set()

    for d in dets:
        conf = d.get_confidence()
        if conf < conf_min:
            continue
        if not is_person(d):
            continue

        person_dets_this_frame += 1

        track = d.get_objects_typed(hailo.HAILO_UNIQUE_ID)
        pid = track[0].get_id() if len(track) == 1 else None
        if pid is None:
            continue

        ids_this_frame.add(pid)
        seen_this_frame.add(pid)

        if (pid not in u.active) or (not u.active[pid]):
            u.active[pid] = True
            u.entry_frame[pid] = frame_idx
            u.last_seen[pid] = frame_idx
            u.session_idx[pid] = u.session_idx.get(pid, 0) + 1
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
    u.hb_total_person_dets += person_dets_this_frame
    u.hb_unique_ids_seen.update(ids_this_frame)
    active_sessions = sum(1 for _, on in u.active.items() if on)
    u.hb_max_active_sessions = max(u.hb_max_active_sessions, active_sessions)

    now = time.time()
    if now - u.last_heartbeat >= u.heartbeat_sec:
        print(
            f"[HEARTBEAT] frame={frame_idx} fps~{u.fps:.1f} conf_min={conf_min} "
            f"TOTAL_since_last: person_dets={u.hb_total_person_dets} "
            f"unique_ids_seen={len(u.hb_unique_ids_seen)} "
            f"max_active_sessions={u.hb_max_active_sessions} "
            f"csv={u.csv_path}"
        )
        u.last_heartbeat = now
        u.hb_total_person_dets = 0
        u.hb_unique_ids_seen.clear()
        u.hb_max_active_sessions = 0

    return Gst.PadProbeReturn.OK

def stop_on_eos(bus, msg, loop):
    if msg.type == Gst.MessageType.EOS:
        print("End of video reached. Exiting.")
        loop.quit()
    return True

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

def apply_safe_tweaks_before_play(pipeline: Gst.Pipeline, force_fps: int, batch_size: int, sync: bool):
    # Put pipeline in READY so elements exist and accept properties cleanly
    pipeline.set_state(Gst.State.READY)

    hailonet = pipeline.get_by_name("inference_hailonet")
    if hailonet is not None:
        try:
            hailonet.set_property("batch-size", int(batch_size))
            print(f"✅ hailonet batch-size={batch_size}")
        except Exception as e:
            print("⚠️ could not set hailonet batch-size:", e)

    display = pipeline.get_by_name("hailo_display")
    if display is not None:
        try:
            display.set_property("sync", bool(sync))
            print(f"✅ hailo_display sync={sync}")
        except Exception:
            pass

    fps_caps = pipeline.get_by_name("source_fps_caps")
    if fps_caps is not None and force_fps > 0:
        try:
            fps_caps.set_property("caps", Gst.Caps.from_string(f"video/x-raw, framerate={force_fps}/1"))
            print(f"✅ source fps capped to {force_fps} FPS")
        except Exception as e:
            print("⚠️ could not set source fps caps:", e)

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
    args, unknown = parser.parse_known_args()

    import sys
    sys.argv = [sys.argv[0], "-i", args.input] + unknown

    project_root = Path(__file__).resolve().parent.parent
    env_file = project_root / ".env"
    os.environ["HAILO_ENV_FILE"] = str(env_file)

    video_name = "rpi_camera" if args.input == "rpi" else os.path.basename(args.input)

    Gst.init(None)
    u = UserState(video_name, args.csv, args.deadzone, args.heartbeat)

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
    bus.connect("message", stop_on_eos, loop)

    # Now start PLAYING
    pipeline.set_state(Gst.State.PLAYING)

    # Optional seek (may still be unreliable on some long GOP files)
    if args.input != "rpi" and args.start_sec > 0:
        GLib.timeout_add(int(SEEK_DELAY_SEC * 1000), schedule_seek, pipeline, args.start_sec)

    try:
        loop.run()
    finally:
        end_frame = u.frame_idx
        for pid in list(u.active.keys()):
            if u.active.get(pid, False):
                u.close_session(pid, end_frame=end_frame)

        pipeline.set_state(Gst.State.NULL)
        print("Stopped cleanly. CSV:", os.path.abspath(u.csv_path))



