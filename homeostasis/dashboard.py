"""Live terminal view for a local job and NVIDIA device readings."""

from collections import deque
from contextlib import contextmanager
import curses
import os
import re
import subprocess
import textwrap
from threading import Event, Lock, Thread
from time import monotonic

from .direction_view import ARM_LABELS, DirectionHistory
from .telemetry import free_space, gib, gpu_readings


@contextmanager
def sample_gpus(enabled):
    latest = ((), "Reading NVIDIA devices...")
    stop = Event()

    def refresh():
        nonlocal latest
        while not stop.is_set():
            latest = gpu_readings()
            stop.wait(2)

    thread = Thread(target=refresh, daemon=True)
    if enabled:
        thread.start()
    try:
        yield lambda: latest
    finally:
        stop.set()
        if enabled:
            thread.join(timeout=2.1)


def view(screen, title, process, disks, gpu, run_dir):
    screen.timeout(200)
    output = deque(maxlen=250)
    lock = Lock()
    gpu_page = 0
    disk_lines = []
    next_disk_reading = 0
    started = monotonic()
    ended = None
    history = DirectionHistory(run_dir) if run_dir is not None else None
    arms = tuple(ARM_LABELS)
    arm_index = 0

    def collect():
        with process.stdout:
            for line in process.stdout:
                visible = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line).strip()
                if visible:
                    with lock:
                        output.append("".join(char for char in visible if char.isprintable()))

    reader = Thread(target=collect, daemon=True)
    if process is not None:
        reader.start()
    with sample_gpus(gpu) as readings:
        while True:
            now = monotonic()
            if now >= next_disk_reading:
                disk_lines = [f"{label}: {gib(free_space(path))} free" for label, path in disks]
                next_disk_reading = now + 1
                if history is not None:
                    history.refresh()
            status = process.poll() if process is not None else None
            if status is not None and ended is None:
                ended = now
                if history is not None:
                    history.refresh()
            # Wait for the reader to drain final messages after the process exits.
            finished = process is not None and status is not None and not reader.is_alive()
            devices, error = readings()
            rows, columns = screen.getmaxyx()
            screen.erase()

            def write(row, text, style=0):
                if row < rows and columns > 3:
                    screen.addnstr(row, 2, text, columns - 3, style)

            write(0, f"HOMEOSTASiS  /  {title}", curses.A_BOLD)
            state = "Complete" if status == 0 else f"Exit status {status}" if status is not None else "Live"
            write(1, f"{state}  |  {int((ended if ended is not None else now) - started)}s elapsed")
            row = 3
            for line in disk_lines:
                write(row, line)
                row += 1
            if history is not None and rows - row >= 7:
                arm = arms[arm_index]
                write(row, history.header(arm), curses.A_BOLD)
                row += 1
                if history.warning:
                    write(row, history.warning, curses.A_DIM)
                    row += 1
                if history.threshold is not None:
                    label = "Probe threshold" if history.smoke else "English alarm"
                    write(row, f"Anchor: 0 deg   * proposal   | {label}: {history.threshold:g} deg   + both", curses.A_DIM)
                    row += 1
                available = min(4, max(1, (rows - row - (7 if gpu else 4)) // 2))
                for line in history.rows(arm, columns - 3, available):
                    write(row, line)
                    row += 1
                row += 1
            if gpu and error:
                write(row, error)
                row += 1
            elif gpu:
                slots = max(1, (rows - row - (5 if process is not None else 2)) // 2)
                gpu_page %= max(1, (len(devices) + slots - 1) // slots)
                first = gpu_page * slots
                write(row, f"NVIDIA devices {first + 1}-{min(first + slots, len(devices))}/{len(devices)}  (g: more)", curses.A_BOLD)
                row += 1
                for name, stats in devices[first:first + slots]:
                    write(row, name)
                    write(row + 1, stats)
                    row += 2
            if process is not None:
                write(row + 1, "JOB OUTPUT", curses.A_BOLD)
                log_start = row + 2
                available = max(0, rows - log_start - 1)
                if available:
                    with lock:
                        recent = list(output)[-available:]
                    lines = [part for line in recent for part in textwrap.wrap(line, max(1, columns - 3))]
                    lines = lines[-available:]
                    for line_row, line in enumerate(lines, log_start):
                        write(line_row, line)
            footer = "Enter or q: return" if finished or process is None else "Ctrl-C: stop job   g: next GPU page"
            if history is not None:
                action = ("Enter: continue" if status == 0 else "Enter: return") if finished else "Ctrl-C: stop"
                footer = f"{action}  Tab: switch track{'  g: more GPUs' if gpu else ''}"
            write(rows - 1, footer, curses.A_DIM)
            screen.refresh()
            key = screen.getch()
            if key == 3:
                raise KeyboardInterrupt
            if key in (10, 13, curses.KEY_ENTER, ord("q"), 27) and (finished or process is None):
                return status
            if key == ord("g"):
                gpu_page += 1
            if key == 9 and history is not None:
                arm_index = (arm_index + 1) % len(arms)


def monitor(title, *, command=None, cwd=None, disks=(), gpu=False, run_dir=None):
    if command is None:
        return curses.wrapper(view, title, None, disks, gpu, run_dir)
    environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    environment.setdefault("TQDM_NCOLS", "76")
    environment.setdefault("TQDM_POSITION", "-1")
    with subprocess.Popen(command, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace", start_new_session=os.name != "nt",
                          creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)) as process:
        try:
            status = curses.wrapper(view, title, process, disks, gpu, run_dir)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
        if status:
            raise subprocess.CalledProcessError(status, command)
