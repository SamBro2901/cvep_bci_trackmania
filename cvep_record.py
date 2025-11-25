#!/usr/bin/env python3
"""
cvep_multisquare_prbs_pygame_fixed.py

Robust, configurable multisquare cVEP stim using Pygame + pylsl.

Features:
 - set number of squares (--nsquares)
 - set PRBS length (--bits) and bit duration (--bitdur)
 - reproducible sequences via seed (--seed)
 - optional photodiode patch (--nophotodiode)
 - optional dry-run mode that prints markers instead of sending LSL (--dry)
 - saves CSV per run with timestamps
"""

import argparse
import csv
import os
import sys
import time
import uuid
from math import ceil, sqrt

import numpy as np

# Try to import optional libs and give useful errors
try:
    import pygame
except Exception as e:
    print("Error: pygame is required. Install: pip install pygame")
    raise

try:
    from pylsl import StreamInfo, StreamOutlet, local_clock
    LSL_AVAILABLE = True
except Exception:
    LSL_AVAILABLE = False

# --------- Defaults ----------
DEFAULT_NUM_SQUARES = 4
DEFAULT_NUM_BITS = 63
DEFAULT_BIT_DURATION = 0.06
SCREEN_WIDTH, SCREEN_HEIGHT = 1280, 720
SQUARE_SIZE = 200
BACKGROUND_COLOR = (0, 0, 0)
COLOR_ON = (255, 255, 255)
COLOR_OFF = (0, 0, 0)
SAVE_DIR = "runs"
DEFAULT_RUNID = str(uuid.uuid4())[:8]
PHOTODIODE_SIZE = 40
PHOTODIODE_POS = (10, 10)

# ---------- Utilities ----------
def gen_prbs(length=63, seed=None):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 2, size=length).tolist()

def create_lsl_outlet(name="CVEP_Markers"):
    """
    Create an LSL outlet for markers. If pylsl isn't installed, this won't be used
    (script supports --dry to avoid LSL).
    """
    if not LSL_AVAILABLE:
        raise RuntimeError("pylsl not available. Install with `pip install pylsl` or run with --dry.")
    info = StreamInfo(name, 'Markers', 1, 0, 'string', 'cvep_marker_stream')
    return StreamOutlet(info)

def compute_square_positions(n, screen_w, screen_h, size):
    """
    Create a grid of 'n' squares centered on the screen. Handles arbitrary n.
    Returns list of pygame.Rect-compatible (x,y,w,h) tuples.
    """
    cols = int(ceil(sqrt(n)))
    rows = int(ceil(n / cols))

    # spacing fraction of square size
    gap = size // 4

    total_w = cols * size + (cols - 1) * gap
    total_h = rows * size + (rows - 1) * gap

    start_x = (screen_w - total_w) // 2
    start_y = (screen_h - total_h) // 2

    rects = []
    for i in range(n):
        r = i // cols
        c = i % cols
        x = start_x + c * (size + gap)
        y = start_y + r * (size + gap)
        rects.append((x, y, size, size))
    return rects

# ---------- Main function ----------
def run_cvep_multisquare(runid,
                         nsquares=DEFAULT_NUM_SQUARES,
                         bits=DEFAULT_NUM_BITS,
                         bitdur=DEFAULT_BIT_DURATION,
                         screen_size=(SCREEN_WIDTH, SCREEN_HEIGHT),
                         seed=None,
                         save_dir=SAVE_DIR,
                         photodiode=True,
                         dry=False):
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, f"run_{runid}_sequence.csv")

    seq = gen_prbs(bits, seed)

    # initialize pygame
    pygame.init()
    try:
        screen = pygame.display.set_mode(screen_size)
    except Exception as e:
        print("Pygame failed to open a window. Check your display environment.")
        pygame.quit()
        raise

    pygame.display.set_caption(f"cVEP {nsquares}-Squares PRBS Stim (run {runid})")
    clock = pygame.time.Clock()

    rects_xywh = compute_square_positions(nsquares, screen_size[0], screen_size[1], SQUARE_SIZE)
    rects = [pygame.Rect(x, y, w, h) for (x, y, w, h) in rects_xywh]
    pd_rect = pygame.Rect(PHOTODIODE_POS[0], PHOTODIODE_POS[1], PHOTODIODE_SIZE, PHOTODIODE_SIZE)

    # LSL outlet (unless dry)
    outlet = None
    if not dry:
        if not LSL_AVAILABLE:
            print("Warning: pylsl not installed. Falling back to dry mode. Use --dry to silence this.")
            dry = True
        else:
            try:
                outlet = create_lsl_outlet()
            except Exception as e:
                print("Failed to create LSL outlet:", e)
                dry = True

    # CSV prepare
    f = open(csv_path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["runid", "square_id", "bit_index", "bit_value", "lsl_timestamp", "local_time_s", "flip_time_s", "note"])
    f.flush()

    # send start marker
    start_marker = f"{runid},start"
    ts_start = local_clock() if (outlet is not None) else ""
    if not dry and outlet is not None:
        outlet.push_sample([start_marker], timestamp=ts_start)
    writer.writerow([runid, -1, "start", "", ts_start, time.time(), "", "start_marker"])
    f.flush()

    print(f"Starting run {runid}: nsquares={nsquares}, bits={bits}, bitdur={bitdur:.3f}s, seed={seed}, dry={dry}")
    print("Press ESC to abort early.")

    try:
        for bit_idx, bit_val in enumerate(seq):
            t_bit_start = time.perf_counter()

            # handle events
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    raise KeyboardInterrupt
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                    raise KeyboardInterrupt

            # draw
            screen.fill(BACKGROUND_COLOR)
            draw_color = COLOR_ON if bit_val == 1 else COLOR_OFF
            for rect in rects:
                pygame.draw.rect(screen, draw_color, rect)
            if photodiode:
                pygame.draw.rect(screen, draw_color, pd_rect)

            pygame.display.flip()
            flip_time = time.perf_counter()
            lsl_ts = local_clock() if (outlet is not None) else ""

            # send markers (or print in dry)
            for sq_id in range(1, nsquares + 1):
                payload = f"{runid},square{sq_id},{bit_idx},{int(bit_val)}"
                if not dry and outlet is not None:
                    try:
                        outlet.push_sample([payload], timestamp=lsl_ts)
                    except Exception:
                        # fallback to printing if LSL send fails
                        print("LSL push_sample failed for payload:", payload)
                        print("Continuing in dry mode for this run.")
                        dry = True
                        outlet = None
                        print(payload)
                else:
                    # dry run: print payload
                    print("DRY MARKER:", payload)

                writer.writerow([runid, sq_id, bit_idx, int(bit_val), lsl_ts, time.time(), flip_time, "bit"])
            f.flush()

            # precise wait: wait until bitdur elapsed since t_bit_start
            t_end = t_bit_start + bitdur
            while time.perf_counter() < t_end:
                # small sleep to avoid 100% CPU
                time.sleep(0.0005)

        # send end marker
        end_marker = f"{runid},end"
        ts_end = local_clock() if (outlet is not None) else ""
        if not dry and outlet is not None:
            outlet.push_sample([end_marker], timestamp=ts_end)
        writer.writerow([runid, -2, "end", "", ts_end, time.time(), "", "end_marker"])
        f.flush()

        print("Run complete. CSV saved to:", csv_path)

    except KeyboardInterrupt:
        print("Run aborted by user.")
    except Exception as e:
        print("Unexpected error during run:", repr(e))
        raise
    finally:
        try:
            f.close()
        except Exception:
            pass
        pygame.quit()

# ---------- CLI ----------
def parse_args():
    p = argparse.ArgumentParser(description="Multisquare cVEP Pygame + LSL (fixed)")
    p.add_argument("--runid", default=DEFAULT_RUNID, help="unique run id label")
    p.add_argument("--nsquares", type=int, default=DEFAULT_NUM_SQUARES, help="number of squares")
    p.add_argument("--bits", type=int, default=DEFAULT_NUM_BITS, help="bits in PRBS")
    p.add_argument("--bitdur", type=float, default=DEFAULT_BIT_DURATION, help="seconds per bit")
    p.add_argument("--seed", type=int, default=None, help="PRBS seed (reproducible)")
    p.add_argument("--nophotodiode", action="store_true", help="disable photodiode patch")
    p.add_argument("--dry", action="store_true", help="dry-run: print markers instead of pushing LSL (useful if pylsl not installed)")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    try:
        run_cvep_multisquare(runid=args.runid,
                             nsquares=args.nsquares,
                             bits=args.bits,
                             bitdur=args.bitdur,
                             seed=args.seed,
                             photodiode=not args.nophotodiode,
                             dry=args.dry)
    except Exception as exc:
        print("Fatal error:", exc)
        sys.exit(1)
