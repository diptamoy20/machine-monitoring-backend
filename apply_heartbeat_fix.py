#!/usr/bin/env python3
"""
Applies the stale-worker-heartbeat detection fix to factory_analytics/main_live.py.

Run ON THE SERVER, from the project root:
    cd /var/www/stage.beas.in/public_html/machine-monitoring-opencv
    python3 apply_heartbeat_fix.py

What it does:
  1. Backs up factory_analytics/main_live.py to
     factory_analytics/main_live.py.bak-<timestamp>
  2. Applies three exact-match text replacements:
       a) adds a WorkerStalledError exception class
       b) rewrites camera_pipeline()'s main loop to (i) detect a wedged
          RtspStreamReader (no frames, no reconnect attempts for 90s) and
          self-exit, and (ii) write a worker_heartbeat timestamp into
          shared_camera_status every 5s
       c) replaces _supervise_workers() with a version that also checks
          worker_heartbeat staleness for alive-but-hung workers
  3. Writes the patched file back.

If ANY of the three anchor strings is not found verbatim in the current
file (meaning the file has drifted from the version this script was
written against), it stops immediately and changes NOTHING - it will
never guess or partially apply.

After running:
  - Review with: git diff factory_analytics/main_live.py
  - Then: sudo systemctl restart main-live.service
  - Then watch: sudo journalctl -u main-live.service -f
  - Commit only after you're satisfied it's healthy (see workflow notes
    about server-side git discipline - don't let a later `git pull`
    silently wipe this like it did with the single-instance lock fix).
"""

import shutil
import sys
import time

TARGET = "factory_analytics/main_live.py"


def die(msg):
    print(f"\nABORTED - no changes written.\n{msg}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------
# Patch A: exception class, inserted right before camera_pipeline()
# ---------------------------------------------------------------------
ANCHOR_A_OLD = '''        if status == "offline" and previous_status != "offline":
            log_camera_offline_event(channel_key, now)
    except Exception as e:
        print(f"[CAMERA STATUS ERROR] {channel_key}: {e}")


def camera_pipeline(url, stop_event, shared_observations, shared_camera_status):'''

ANCHOR_A_NEW = '''        if status == "offline" and previous_status != "offline":
            log_camera_offline_event(channel_key, now)
    except Exception as e:
        print(f"[CAMERA STATUS ERROR] {channel_key}: {e}")


class WorkerStalledError(Exception):
    """Raised internally when a camera worker detects its RtspStreamReader
    is alive but has made no progress (no frames, no reconnect attempts)
    for STALL_TIMEOUT_SECONDS. Causes the worker to exit deliberately so
    _supervise_workers() respawns it via the normal dead-process path -
    is_alive() alone can't see this because the process and its threads
    are technically still running (e.g. wedged inside a blocking
    cv2.VideoCapture() call that never returns)."""
    pass


def camera_pipeline(url, stop_event, shared_observations, shared_camera_status):'''


# ---------------------------------------------------------------------
# Patch B: main loop - stall detection + heartbeat write
# ---------------------------------------------------------------------
ANCHOR_B_OLD = '''    fps = 25
    print(f"[{channel_key}] Detection & Tracking loop running.")
    last_status_ping = 0.0

    try:
        while not stop_event.is_set():
            raw_frame = reader.read()

            if raw_frame is None:
                time.sleep(0.04)
                continue

            now_mono = time.time()
            if now_mono - last_status_ping >= 3.0:
                set_camera_status(shared_camera_status, channel_key, cam_ip, "online")
                last_status_ping = now_mono'''

ANCHOR_B_NEW = '''    fps = 25
    print(f"[{channel_key}] Detection & Tracking loop running.")
    last_status_ping = 0.0

    STALL_TIMEOUT_SECONDS = 90.0
    HEARTBEAT_WRITE_INTERVAL_SECONDS = 5.0
    last_progress_time = time.time()
    last_reconnect_count = 0
    last_heartbeat_write = 0.0

    try:
        while not stop_event.is_set():
            raw_frame = reader.read()

            # --- Stall detection -------------------------------------------------
            # A worker whose background RtspStreamReader thread is wedged inside a
            # blocking call (e.g. cv2.VideoCapture() hanging on a dead RTSP
            # negotiation) keeps THIS outer loop alive and spinning - reader.read()
            # is non-blocking - but neither new frames nor reconnect attempts ever
            # advance. That's the exact case _supervise_workers() cannot see via
            # is_alive() alone. If nothing has moved for STALL_TIMEOUT_SECONDS,
            # exit deliberately so the supervisor's existing respawn-on-death path
            # picks it up on the next tick.
            metrics = reader.get_metrics()
            made_progress = (raw_frame is not None) or (metrics["reconnects"] != last_reconnect_count)
            if made_progress:
                last_progress_time = time.time()
                last_reconnect_count = metrics["reconnects"]
            elif time.time() - last_progress_time > STALL_TIMEOUT_SECONDS:
                print(f"[{channel_key}] STALL DETECTED: no frames and no reconnect "
                      f"attempts in {STALL_TIMEOUT_SECONDS:.0f}s (reader likely wedged "
                      f"in a blocking call). Exiting worker so the supervisor respawns it.",
                      flush=True)
                raise WorkerStalledError(channel_key)

            # --- Heartbeat ---------------------------------------------------------
            # Proves to the supervisor (a separate process) that this worker's main
            # loop is still executing at all, even while waiting on frames.
            # Independent safety net beyond the stall-detection above, which only
            # covers a wedged reader specifically.
            now_hb = time.time()
            if now_hb - last_heartbeat_write >= HEARTBEAT_WRITE_INTERVAL_SECONDS:
                try:
                    entry = dict(shared_camera_status.get(channel_key, {}))
                    entry["worker_heartbeat"] = now_hb
                    shared_camera_status[channel_key] = entry
                except Exception:
                    pass
                last_heartbeat_write = now_hb

            if raw_frame is None:
                time.sleep(0.04)
                continue

            now_mono = time.time()
            if now_mono - last_status_ping >= 3.0:
                set_camera_status(shared_camera_status, channel_key, cam_ip, "online")
                last_status_ping = now_mono'''


# ---------------------------------------------------------------------
# Patch C: catch WorkerStalledError alongside KeyboardInterrupt
# ---------------------------------------------------------------------
ANCHOR_C_OLD = '''    except KeyboardInterrupt:
        print(f"[{channel_key}] Interrupted.")
    finally:'''

ANCHOR_C_NEW = '''    except KeyboardInterrupt:
        print(f"[{channel_key}] Interrupted.")
    except WorkerStalledError:
        print(f"[{channel_key}] Exiting due to detected stall; supervisor will respawn.")
    finally:'''


# ---------------------------------------------------------------------
# Patch D: _supervise_workers() - add heartbeat-staleness check
# ---------------------------------------------------------------------
ANCHOR_D_OLD = '''def _supervise_workers(processes, stop_event, shared_observations, shared_camera_status):
    """Respawn camera workers that crashed or were killed (non-zero exit code).

    Called once per resolver tick. Before this, a dead worker stayed dead and
    its camera_log.json entry froze until the whole service was restarted.
    A worker that exits with code 0 chose to stop (for example no ROI for its
    channel) and is reported once, not respawned. A worker that is alive but
    hung is not detected here.
    """
    import re as _re
    from datetime import datetime as _dt

    if stop_event.is_set():
        return
    try:
        now = time.time()
        for i, p in enumerate(processes):
            if p.is_alive():
                continue
            url = config.RTSP_URLS[i]
            m = _re.search(r"channel=(\\d+)", url)
            ch = f"channel_{m.group(1)}" if m else f"worker_{i}"

            if p.exitcode == 0:
                if i not in _CLEAN_EXIT_REPORTED:
                    _CLEAN_EXIT_REPORTED.add(i)
                    print(f"[SUPERVISOR] Worker for {ch} exited cleanly (code 0); not respawning.", flush=True)
                continue
            if now - _LAST_RESPAWN.get(i, 0.0) < 30.0:
                continue

            print(f"[SUPERVISOR] Worker for {ch} died (exit code {p.exitcode}); respawning.", flush=True)
            entry = dict(shared_camera_status.get(ch, {}))
            entry["channel"] = ch
            entry["status"] = "offline"
            entry["last_checked"] = _dt.now().astimezone().isoformat()
            shared_camera_status[ch] = entry

            new_p = multiprocessing.Process(
                target=camera_pipeline,
                args=(url, stop_event, shared_observations, shared_camera_status),
                daemon=True,
            )
            new_p.start()
            processes[i] = new_p
            _LAST_RESPAWN[i] = now
    except Exception as e:
        print(f"[SUPERVISOR] error: {e}", flush=True)'''

ANCHOR_D_NEW = '''def _supervise_workers(processes, stop_event, shared_observations, shared_camera_status):
    """Respawn camera workers that crashed or were killed (non-zero exit code),
    AND workers that are alive but hung.

    Called once per resolver tick. Before this, a dead worker stayed dead and
    its camera_log.json entry froze until the whole service was restarted.
    A worker that exits with code 0 chose to stop (for example no ROI for its
    channel) and is reported once, not respawned.

    Two independent hang-detection layers now exist:
      1. Each worker self-detects a wedged RtspStreamReader (no frames, no
         reconnect attempts) and exits deliberately on its own - this
         function then respawns it via the normal dead-process path below,
         same as any other crash.
      2. As a safety net for any OTHER kind of stall (e.g. hung inside
         model.predict() or file I/O, not just the RTSP reader), this
         function also checks each worker's `worker_heartbeat` timestamp in
         shared_camera_status and force-terminates + respawns it if that
         heartbeat has gone stale while the process still reports alive.
    """
    import re as _re
    from datetime import datetime as _dt

    if stop_event.is_set():
        return

    HEARTBEAT_STALE_SECONDS = 150.0  # > worker's own STALL_TIMEOUT_SECONDS (90s) + margin

    try:
        now = time.time()
        for i, p in enumerate(processes):
            url = config.RTSP_URLS[i]
            m = _re.search(r"channel=(\\d+)", url)
            ch = f"channel_{m.group(1)}" if m else f"worker_{i}"

            if p.is_alive():
                # Layer 2: heartbeat-staleness check for a hung-but-alive worker.
                hb = shared_camera_status.get(ch, {}).get("worker_heartbeat")
                if hb is not None and (now - hb) > HEARTBEAT_STALE_SECONDS:
                    if now - _LAST_RESPAWN.get(i, 0.0) < 30.0:
                        continue
                    print(f"[SUPERVISOR] Worker for {ch} heartbeat stale "
                          f"({now - hb:.0f}s, threshold {HEARTBEAT_STALE_SECONDS:.0f}s) "
                          f"while process still alive; forcing respawn.", flush=True)
                    try:
                        p.terminate()
                        p.join(timeout=5)
                    except Exception as e:
                        print(f"[SUPERVISOR] error terminating hung worker for {ch}: {e}", flush=True)

                    entry = dict(shared_camera_status.get(ch, {}))
                    entry["channel"] = ch
                    entry["status"] = "offline"
                    entry["last_checked"] = _dt.now().astimezone().isoformat()
                    entry.pop("worker_heartbeat", None)
                    shared_camera_status[ch] = entry

                    new_p = multiprocessing.Process(
                        target=camera_pipeline,
                        args=(url, stop_event, shared_observations, shared_camera_status),
                        daemon=True,
                    )
                    new_p.start()
                    processes[i] = new_p
                    _LAST_RESPAWN[i] = now
                continue

            # Layer 1 (existing): dead-process respawn - now also the path a
            # self-detected stall (WorkerStalledError, non-zero exit) lands on.
            if p.exitcode == 0:
                if i not in _CLEAN_EXIT_REPORTED:
                    _CLEAN_EXIT_REPORTED.add(i)
                    print(f"[SUPERVISOR] Worker for {ch} exited cleanly (code 0); not respawning.", flush=True)
                continue
            if now - _LAST_RESPAWN.get(i, 0.0) < 30.0:
                continue

            print(f"[SUPERVISOR] Worker for {ch} died (exit code {p.exitcode}); respawning.", flush=True)
            entry = dict(shared_camera_status.get(ch, {}))
            entry["channel"] = ch
            entry["status"] = "offline"
            entry["last_checked"] = _dt.now().astimezone().isoformat()
            entry.pop("worker_heartbeat", None)
            shared_camera_status[ch] = entry

            new_p = multiprocessing.Process(
                target=camera_pipeline,
                args=(url, stop_event, shared_observations, shared_camera_status),
                daemon=True,
            )
            new_p.start()
            processes[i] = new_p
            _LAST_RESPAWN[i] = now
    except Exception as e:
        print(f"[SUPERVISOR] error: {e}", flush=True)'''


PATCHES = [
    ("A (WorkerStalledError class)", ANCHOR_A_OLD, ANCHOR_A_NEW),
    ("B (main loop stall detection + heartbeat write)", ANCHOR_B_OLD, ANCHOR_B_NEW),
    ("C (except WorkerStalledError)", ANCHOR_C_OLD, ANCHOR_C_NEW),
    ("D (_supervise_workers heartbeat check)", ANCHOR_D_OLD, ANCHOR_D_NEW),
]


def main():
    try:
        with open(TARGET, "r") as f:
            content = f.read()
    except FileNotFoundError:
        die(f"Could not find {TARGET} - run this from the project root.")

    for name, old, new in PATCHES:
        count = content.count(old)
        if count == 0:
            die(f"Patch {name}: anchor text not found verbatim in {TARGET}.\n"
                f"The file has drifted from the version this script was written "
                f"against - paste the current file contents back so the patch "
                f"can be regenerated against it.")
        if count > 1:
            die(f"Patch {name}: anchor text matched {count} times (expected exactly 1) "
                f"in {TARGET} - refusing to guess which one to patch.")

    backup_path = f"{TARGET}.bak-{int(time.time())}"
    shutil.copy2(TARGET, backup_path)
    print(f"Backed up original to {backup_path}")

    for name, old, new in PATCHES:
        content = content.replace(old, new, 1)
        print(f"Applied patch {name}")

    with open(TARGET, "w") as f:
        f.write(content)

    print(f"\nDone. {TARGET} patched successfully.")
    print("\nNext steps:")
    print(f"  1. git diff {TARGET}   # review the change")
    print("  2. sudo systemctl restart main-live.service")
    print("  3. sudo journalctl -u main-live.service -f   # watch it come up clean")
    print("  4. Once satisfied, commit (see deploy.sh / deploy.ps1 workflow).")


if __name__ == "__main__":
    main()
