"""
cvep_pygame.py
Simple cVEP stimulus presentation using pygame (no PsychoPy / pyglet).
- Generates an m-sequence (PRBS) and uses shifted versions for multiple targets.
- Frame-based toggling of on/off stimulus according to sequence bits.
- Optional LSL markers if pylsl is installed.
- Adjustable parameters: number of targets, frame_rate (set to your monitor's refresh), target positions/sizes.

Usage:
    python cvep_pygame.py

Requirements:
    pip install pygame
    Optional: pip install pylsl

Notes:
- For EEG/BCI experiments, ensure your display refresh (Hz) matches frame_rate and use fullscreen on a dedicated monitor.
- Pygame timing is good for many labs but not millisecond-guaranteed. For best timing, use a display with known timing and hardware triggers (parallel/TTL) or check timestamps from pylsl if available.
"""

import sys
import time
import math
import random
from collections import deque

try:
    import pygame
    from pygame.locals import *
except Exception as e:
    print("pygame is required. Install with: pip install pygame")
    raise

# Optional LSL marker outlet
use_lsl = False
try:
    from pylsl import StreamInfo, StreamOutlet, local_clock
    use_lsl = True
except Exception:
    use_lsl = False


# ---------------------------
# PARAMETERS (tweak these)
# ---------------------------
FRAME_RATE = 100             # frames per second (set this to your monitor refresh)
MSEQ_ORDER = 5              # m-seq order -> length = 2^order - 1 (order 5 -> length 31)
NUM_TARGETS = 4             # number of targets / stimulus channels
STIM_FREQ = 60.0 / 2        # not used directly — timing is frame-based (bits per frame)
BITS_PER_TRIAL = None       # if None, uses full m-seq length
TRIALS_PER_TARGET = 5       # number of trials to run per target (sequence repeats)
ISI_SECONDS = 0.5           # inter-stimulus interval between trials (blank screen)
STIM_SECONDS = None         # if set, override bits-per-trial with time-based duration

SCREEN_BG = (10, 10, 10)
TARGET_ON_COLOR = (255, 255, 255)
TARGET_OFF_COLOR = (30, 30, 30)
TARGET_SIZE = 200           # square size in pixels
FULLSCREEN = True

# Positions for 4 targets by default (quad corners). For other numbers, they are placed on a circle.
TARGET_POSITIONS = None     # None -> auto generate
# ---------------------------


def generate_m_sequence(order, tap_positions=None):
    """
    Generate a maximal length sequence (m-sequence) of given order using LFSR.
    Returns a list of 0/1 bits, length = 2^order - 1.
    tap_positions: list of tap indices (1-based) for the feedback polynomial. If None, uses common taps for small orders.
    """
    if order < 2:
        raise ValueError("order must be >= 2")

    # Common primitive polynomials taps for small orders (1-based index)
    default_taps = {
        2: [2, 1],
        3: [3, 2],
        4: [4, 3],
        5: [5, 3],
        6: [6, 5],
        7: [7, 6],
        8: [8, 6, 5, 4],
        9: [9, 5],
        10: [10, 7],
    }
    taps = tap_positions or default_taps.get(order)
    if taps is None:
        # fallback: use the two highest taps (not guaranteed primitive for high orders)
        taps = [order, order - 1]

    length = (1 << order) - 1
    # initialize register with ones
    reg = [(1) for _ in range(order)]
    seq = []
    for _ in range(length):
        output = reg[-1]
        seq.append(output)
        # XOR the selected taps to generate new bit
        feedback = 0
        for t in taps:
            feedback ^= reg[-t]  # taps are 1-based from left
        # shift right and insert feedback at start
        reg = [feedback] + reg[:-1]
    # Convert to 0/1 and optionally map 0->0,1->1
    return [int(b) for b in seq]


def shifted_sequences(base_seq, n_shifts):
    """Return n_shifts sequences, each circularly shifted by different offsets."""
    L = len(base_seq)
    sequences = []
    for s in range(n_shifts):
        shift = (s * (L // n_shifts)) % L  # spread shifts evenly
        seq = base_seq[-shift:] + base_seq[:-shift] if shift != 0 else base_seq[:]
        sequences.append(seq)
    return sequences


def positions_for_n(n, screen_w, screen_h, radius=None):
    """Place n targets evenly on a circle centered on screen."""
    if n == 1:
        return [(screen_w // 2, screen_h // 2)]
    if radius is None:
        radius = min(screen_w, screen_h) // 3
    cx, cy = screen_w // 2, screen_h // 2
    positions = []
    for i in range(n):
        theta = 2.0 * math.pi * i / n - math.pi / 2.0  # start at top
        x = int(cx + radius * math.cos(theta))
        y = int(cy + radius * math.sin(theta))
        positions.append((x, y))
    return positions


def init_lsl():
    """Initialize an LSL marker stream (if pylsl available)."""
    if not use_lsl:
        print("pylsl not available; LSL markers disabled.")
        return None
    info = StreamInfo('CVEP_Markers', 'Markers', 1, 0, 'int32', 'cvep_marker_stream')
    outlet = StreamOutlet(info)
    print("LSL outlet created.")
    return outlet


def main():
    pygame.init()

    # Create display
    if FULLSCREEN:
        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    else:
        screen = pygame.display.set_mode((1024, 768))

    screen_w, screen_h = screen.get_size()
    pygame.display.set_caption("cVEP (pygame)")

    clock = pygame.time.Clock()

    # Determine bits per trial
    base_mseq = generate_m_sequence(MSEQ_ORDER)
    mlen = len(base_mseq)
    bits_per_trial = BITS_PER_TRIAL or mlen
    if STIM_SECONDS is not None:
        bits_per_trial = int(round(STIM_SECONDS * FRAME_RATE))

    # Create shifted sequences for each target
    sequences = shifted_sequences(base_mseq, NUM_TARGETS)
    # Truncate/pad sequences to bits_per_trial for trials
    sequences = [ (seq * ((bits_per_trial // len(seq)) + 2))[:bits_per_trial] for seq in sequences ]

    # Target rectangles
    half = TARGET_SIZE // 2
    if TARGET_POSITIONS is None:
        positions = positions_for_n(NUM_TARGETS, screen_w, screen_h)
    else:
        positions = TARGET_POSITIONS

    rects = []
    for (x, y) in positions:
        rect = pygame.Rect(x - half, y - half, TARGET_SIZE, TARGET_SIZE)
        rects.append(rect)

    # LSL
    lsl_outlet = init_lsl()

    # Brief instructions screen
    screen.fill(SCREEN_BG)
    font = pygame.font.SysFont(None, 36)
    lines = [
        "cVEP stimulus (pygame)",
        f"Targets: {NUM_TARGETS}, m-seq order: {MSEQ_ORDER}, frames/trial: {bits_per_trial}",
        "Press SPACE to start trials. ESC to quit."
    ]
    for i, ln in enumerate(lines):
        surf = font.render(ln, True, (220, 220, 220))
        screen.blit(surf, (50, 50 + i * 40))
    pygame.display.flip()

    # Wait for start
    waiting = True
    while waiting:
        for ev in pygame.event.get():
            if ev.type == QUIT:
                pygame.quit(); sys.exit()
            if ev.type == KEYDOWN:
                if ev.key == K_ESCAPE:
                    pygame.quit(); sys.exit()
                if ev.key == K_SPACE:
                    waiting = False
        clock.tick(60)

    # MAIN TRIAL LOOP
    try:
        for target_idx in range(NUM_TARGETS):
            for trial in range(TRIALS_PER_TARGET):
                # Run one trial for the current target:
                # We'll present all targets simultaneously with their sequences; target_idx can be special marker
                # But cVEP paradigms often present all simultaneously and decode by sequence pattern.
                frame_count = 0
                trial_start_time = time.time()
                # Optionally mark trial start (LSL)
                if lsl_outlet:
                    lsl_outlet.push_sample([100 + target_idx])  # e.g., marker code for trial start

                running_trial = True
                while running_trial:
                    for ev in pygame.event.get():
                        if ev.type == QUIT:
                            pygame.quit(); sys.exit()
                        if ev.type == KEYDOWN:
                            if ev.key == K_ESCAPE:
                                pygame.quit(); sys.exit()

                    # Draw background
                    screen.fill(SCREEN_BG)

                    # Determine bit index for this frame
                    bit_idx = frame_count % bits_per_trial

                    # Draw each target according to its bit
                    for ti, rect in enumerate(rects):
                        bit = sequences[ti][bit_idx]
                        color = TARGET_ON_COLOR if bit == 1 else TARGET_OFF_COLOR
                        pygame.draw.rect(screen, color, rect)

                    # Optionally show small text about trial
                    info_text = f"Target set {target_idx+1}/{NUM_TARGETS}  Trial {trial+1}/{TRIALS_PER_TARGET}  Frame {frame_count+1}/{bits_per_trial}"
                    it_surf = font.render(info_text, True, (200, 200, 200))
                    screen.blit(it_surf, (20, screen_h - 40))

                    pygame.display.flip()

                    # Send per-frame marker if needed (caveat: many markers per frame could be heavy)
                    # Example: marker = 200 + bit_idx ; send only at frame 0 to mark trial start instead to keep load low
                    if lsl_outlet and bit_idx == 0:
                        # send a single marker per trial that includes trial id and target set
                        lsl_outlet.push_sample([1000 + target_idx * 100 + trial])

                    frame_count += 1
                    if frame_count >= bits_per_trial:
                        running_trial = False

                    # maintain requested frame rate
                    clock.tick(FRAME_RATE)

                # Trial ended: ISI blank
                if lsl_outlet:
                    lsl_outlet.push_sample([300 + target_idx])  # trial end marker
                isi_start = time.time()
                while (time.time() - isi_start) < ISI_SECONDS:
                    for ev in pygame.event.get():
                        if ev.type == QUIT:
                            pygame.quit(); sys.exit()
                        if ev.type == KEYDOWN and ev.key == K_ESCAPE:
                            pygame.quit(); sys.exit()
                    screen.fill(SCREEN_BG)
                    pygame.display.flip()
                    clock.tick(60)

        # finished all trials
        screen.fill(SCREEN_BG)
        done_surf = font.render("All trials finished. Press ESC to quit.", True, (220, 220, 220))
        screen.blit(done_surf, (50, 50))
        pygame.display.flip()
        waiting_finish = True
        while waiting_finish:
            for ev in pygame.event.get():
                if ev.type == QUIT:
                    pygame.quit(); sys.exit()
                if ev.type == KEYDOWN and ev.key == K_ESCAPE:
                    waiting_finish = False
            clock.tick(30)

    except KeyboardInterrupt:
        pass
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
