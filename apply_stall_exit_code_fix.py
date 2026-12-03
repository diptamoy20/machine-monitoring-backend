#!/usr/bin/env python3
"""
Fixes a bug in the stale-worker-heartbeat patch applied on 2026-09-30.

ROOT CAUSE (confirmed from production logs on 2026-10-03):
  camera_pipeline()'s self-detected stall path (STALL_TIMEOUT_SECONDS=90s,
  raises WorkerStalledError) worked exactly as designed - it detected the
  hang and logged "Exiting due to detected stall; supervisor will
  respawn." - but the `except WorkerStalledError:` block only printed a
  message and let control fall through to `finally:` and then return
  normally. A multiprocessing worker that returns normally exits with
  code 0. _supervise_workers() treats exit code 0 as "this worker chose
  to stop on purpose (e.g. no ROI configured) - do NOT respawn it," which
  is exactly backwards for a self-detected stall: the one worker that
  correctly detected its own hang was the one guaranteed to never be
  respawned, because the log line
      "[SUPERVISOR] Worker for channel_23 exited cleanly (code 0); not
      respawning."
  is printed once (via _CLEAN_EXIT_REPORTED dedup) and then the dead
  process just sits in `processes[i]` forever, confirmed exitcode==0
  every tick, never replaced.

FIX: after logging the stall, raise SystemExit(1) so the worker process
actually exits with a non-zero code. multiprocessing's bootstrap maps an
uncaught SystemExit(N) to exitcode N, so this routes the self-detected
stall into the EXISTING "died (exit code 1); respawning" path in
_supervise_workers() instead of the clean-exit path. `finally:` still
runs first (same try/except/finally block), so cleanup (closing the
reader, stopping recorders, marking offline) is unaffected.

Run ON THE SERVER, from the project root:
    cd /var/www/stage.beas.in/public_html/machine-monitoring-opencv
    python3 apply_stall_exit_code_fix.py

If the anchor text is not found verbatim (file has drifted from the
version this was written against), it stops immediately and changes
nothing.
"""

import shutil
import sys
import time

TARGET = "factory_analytics/main_live.py"


def die(msg):
    print(f"\nABORTED - no changes written.\n{msg}", file=sys.stderr)
    sys.exit(1)


ANCHOR_OLD = '''    except KeyboardInterrupt:
        print(f"[{channel_key}] Interrupted.")
    except WorkerStalledError:
        print(f"[{channel_key}] Exiting due to detected stall; supervisor will respawn.")
    finally:'''

ANCHOR_NEW = '''    except KeyboardInterrupt:
        print(f"[{channel_key}] Interrupted.")
    except WorkerStalledError:
        print(f"[{channel_key}] Exiting due to detected stall; supervisor will respawn.")
        # Force a non-zero exit so _supervise_workers() respawns this worker via
        # its dead-process path, instead of mistaking a self-detected stall for
        # an intentional clean stop (exit code 0 means "don't respawn" there -
        # see the 2026-10-03 channel_23 incident this fixes). `finally:` below
        # still runs before the process actually exits.
        raise SystemExit(1)
    finally:'''


def main():
    try:
        with open(TARGET, "r") as f:
            content = f.read()
    except FileNotFoundError:
        die(f"Could not find {TARGET} - run this from the project root.")

    count = content.count(ANCHOR_OLD)
    if count == 0:
        die(f"Anchor text not found verbatim in {TARGET}.\n"
            f"The file has drifted from the version this script was written "
            f"against - paste the current content of the except/finally block "
            f"around 'WorkerStalledError' back so this can be regenerated.")
    if count > 1:
        die(f"Anchor text matched {count} times (expected exactly 1) in {TARGET} - "
            f"refusing to guess which one to patch.")

    backup_path = f"{TARGET}.bak-{int(time.time())}"
    shutil.copy2(TARGET, backup_path)
    print(f"Backed up original to {backup_path}")

    content = content.replace(ANCHOR_OLD, ANCHOR_NEW, 1)

    with open(TARGET, "w") as f:
        f.write(content)

    print(f"\nDone. {TARGET} patched successfully.")
    print("\nNext steps:")
    print(f"  1. python3 -c \"import ast; ast.parse(open('{TARGET}').read())\" && echo SYNTAX OK")
    print(f"  2. git --no-pager diff {TARGET}   # review the one-line change")
    print("  3. sudo systemctl restart main-live.service")
    print("  4. sleep 15 && cat camera_log.json && date   # confirm both channels online")
    print("  5. Once satisfied, commit (push access pending with Diptamoy, as before).")


if __name__ == "__main__":
    main()
