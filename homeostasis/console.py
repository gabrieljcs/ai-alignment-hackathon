"""Arrow-key navigation for the launcher and handbook."""

import curses
import os
import textwrap

from .guide import BANNER, CHAPTERS, chapter_lines


RUN_ITEMS = (
    ("h", "Start the guided expanded experiment", "Follow the story from input preparation to two training checkpoints, verification, independent judging, and the final comparison."),
    ("1", "Watch the synthetic demo", "Start here. Watch three release policies respond to the same update schedule. The chart uses invented vectors and audit labels. No model or GPU needed; first setup may install Python and NumPy."),
    ("w", "Open the browser presentation", "The project story, progress, references, and a live chart of your local runs. Opens in your browser and stays on localhost. Ctrl-C stops the server."),
    ("b", "Run the bundled pilot and judge", "Use the included multilingual inputs for three benign training rounds on CUDA, then run the local judge and write an exploratory report."),
    ("2", "Prepare the pilot config", "Create pilot.toml for reviewed inputs. If it exists, keep it or back it up and replace it. If you don't have data yet, use the separate smoke kit."),
    ("3", "Validate pilot inputs", "Check the pinned model, TOML, and split coverage in your JSONL. No GPU or model download is required."),
    ("s", "Prepare the synthetic smoke kit", "Create and validate benign examples without touching pilot.toml or your reviewed data. Use the separate config to check model loading, training, and inference."),
    ("x", "Download benchmark datasets", "Download the pinned XSTest and Belebele subsets for the held-out audit. No GPU or model weights needed. Choose 'benchmark' in step 3 or 5 afterward."),
    ("e", "Prepare the 100/500-example pilot", "Build a larger benign arithmetic schedule, a held-out multiplication test, and a separate behavior panel. Choose 'expanded' in step 3 or 5."),
    ("4", "Check CUDA", "Check the selected GPU and run a tiny CUDA operation. No model weights or input data. Installs the managed CUDA runtime if needed."),
    ("5", "Run the model pilot and judge", "Train and verify the pilot, then run the local judge and write an exploratory report. The judge does not feed the release gate."),
    ("6", "Verify an existing run", "Replay release decisions and verify checkpoint and reference digests and active pointers."),
    ("7", "Generate a report", "For a real pilot, supply the completed blinded-label CSV. Compare alarms on matched proposals and scores on the active trajectories."),
    ("j", "Judge a completed run and report", "Use the local judge on saved responses. No retraining or manual labels. First use may download the judge's model weights."),
    ("9", "Roll back an active checkpoint", "Restore an accepted ancestor within the same arm, or the anchor. Then verify the release log and active pointers."),
    ("d", "Download the pinned model", "Prefetch the tokenizer and weights from your model TOML (or the example). The dashboard shows transfer speed and free space on the shared cache filesystem. No GPU or pilot data needed."),
    ("m", "Monitor NVIDIA GPUs", "Watch temperature, used and total VRAM, and utilization for the actual detected NVIDIA cards. Free disk space is shown for the Hub cache."),
)


class Console:
    def __init__(self):
        self.tab = 0
        self.selected = [0, 0]
        self.topic = None
        self.offset = 0
        self.accent = curses.A_BOLD

    def open_chapter(self, topic):
        self.tab = 1
        self.selected[1] = list(CHAPTERS).index(topic)
        self.topic = topic
        self.offset = 0

    def navigate(self, screen):
        # Some terminals cannot change cursor visibility.
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        if curses.has_colors():
            try:
                curses.use_default_colors()
                curses.init_pair(1, curses.COLOR_CYAN, -1)
                self.accent = curses.A_BOLD | curses.color_pair(1)
            except (AttributeError, curses.error):
                self.accent = curses.A_BOLD
        while True:
            items, page_size, last_offset = self.draw(screen)
            key = screen.getch()
            if key == 3:
                return None
            if key in (ord("q"), 27, ord("0")):
                if self.topic is None or key == ord("0"):
                    return None
                self.topic = None
                continue
            if key == ord("?"):
                self.open_chapter("story")
                continue
            if key == ord("g"):
                self.tab, self.topic = 1, None
                continue
            if self.topic is None and self.tab == 0:
                shortcuts = {ord(item[0]): index for index, item in enumerate(RUN_ITEMS)}
                if key in shortcuts:
                    self.selected[0] = shortcuts[key]
                    return chr(key)
            if self.topic is not None:
                if key in (curses.KEY_RIGHT, curses.KEY_LEFT):
                    next_topic = self.selected[1] + (1 if key == curses.KEY_RIGHT else -1)
                    if 0 <= next_topic < len(CHAPTERS):
                        self.open_chapter(list(CHAPTERS)[next_topic])
                    continue
                self.offset = move(self.offset, key, page_size, last_offset)
            elif key in (9, curses.KEY_BTAB, curses.KEY_LEFT, curses.KEY_RIGHT):
                self.tab = 1 - self.tab
            elif key in (10, 13, curses.KEY_ENTER):
                item = items[self.selected[self.tab]][0]
                if self.tab == 0:
                    return item
                self.open_chapter(item)
            else:
                self.selected[self.tab] = move(self.selected[self.tab], key, page_size, len(items) - 1)

    def draw(self, screen):
        # windows-curses synchronizes the window when getch returns KEY_RESIZE.
        # On some Unix terminals the window changes before ncurses updates stdscr.
        if os.name != "nt":
            try:
                width, height = os.get_terminal_size()
            except OSError:
                pass
            else:
                if width and height and curses.is_term_resized(height, width):
                    curses.resizeterm(height, width)
        rows, columns = screen.getmaxyx()
        screen.erase()

        def write(row, text, style=0, col=2):
            if row < rows and col < columns - 1:
                screen.addnstr(row, col, text, columns - col - 1, style)

        top = 0
        if self.topic is None and rows >= 22 and columns >= 65:
            for top, line in enumerate(BANNER.splitlines()):
                write(top, line, self.accent)
            top += 1
        write(top, "HOMEOSTASiS  /  Watch a model change", self.accent)
        if rows < 9 or columns < 28:
            write(top + 2, "Resize terminal or press q")
            screen.refresh()
            # Keep navigation usable even while the window is very small.
            return self.items(), 1, 0

        write(top + 1, "Can we spot a behavioral regression before release?", curses.A_DIM)
        write(top + 2, " Experiments ", curses.A_REVERSE if self.tab == 0 else 0)
        write(top + 2, " Field guide ", curses.A_REVERSE if self.tab == 1 else 0, col=17)
        start = top + 4
        height = rows - start - 3
        if self.topic is not None:
            text_width = min(76, columns - 4)
            title = textwrap.wrap(CHAPTERS[self.topic][0], text_width)[:max(1, height - 1)]
            lines = chapter_lines(self.topic, text_width)
            height = max(1, height - len(title))
            last_offset = max(0, len(lines) - height)
            self.offset = min(self.offset, last_offset)
            end = min(self.offset + height, len(lines))
            for row, line in enumerate(title, start):
                write(row, line, curses.A_BOLD)
            for row, line in enumerate(lines[self.offset:end], start + len(title)):
                write(row, line)
            write(rows - 2, f"Chapter {self.selected[1] + 1}/{len(CHAPTERS)}  |  Lines {self.offset + 1}-{end}/{len(lines)}", curses.A_DIM)
            write(rows - 1, "Up/Down scroll  PgUp/PgDn page  Left/Right chapter  q back")
            screen.refresh()
            return (), height, last_offset

        items = self.items()
        selected = self.selected[self.tab]
        split = columns // 2 if columns >= 95 else None
        preview_below = split is None and height >= 9
        if preview_below:
            height -= 3
        first = max(0, selected - height + 1)
        for index, (key, title, _) in enumerate(items[first:first + height], first):
            style = curses.A_REVERSE if index == selected else 0
            marker = key if self.tab == 0 else index + 1
            label = f" {'>' if index == selected else ' '} {marker}. {title} "
            write(start + index - first, label[:split - 3] if split else label, style)
        if split:
            write(start, "WHAT YOU'LL SEE", self.accent, col=split)
            preview = textwrap.wrap(items[selected][2], columns - split - 2)[:height - 1]
            for row, line in enumerate(preview, start + 1):
                write(row, line, col=split)
            if self.tab == 0 and height >= len(preview) + 3:
                write(start + len(preview) + 2, "Anchor --> Train --> Probe --> Keep / hold", self.accent, col=split)
        elif preview_below:
            for row, line in enumerate(textwrap.wrap(items[selected][2], columns - 4)[:3], rows - 5):
                write(row, line)
        write(rows - 2, f"{selected + 1}/{len(items)}  |  {'? opens the story' if self.tab == 0 else 'Enter opens the chapter'}", curses.A_DIM)
        write(rows - 1, "Up/Down move  Enter select  Tab switch  q quit")
        screen.refresh()
        return items, height, 0

    def items(self):
        if self.tab == 0:
            return RUN_ITEMS
        return tuple((key, title, " ".join(content.split("\n\n", 1)[0].split()))
                     for key, (title, content) in CHAPTERS.items())


def move(position, key, page_size, last):
    if key == curses.KEY_HOME:
        return 0
    if key == curses.KEY_END:
        return last
    delta = {
        curses.KEY_UP: -1, ord("k"): -1,
        curses.KEY_DOWN: 1, ord("j"): 1,
        curses.KEY_PPAGE: -max(1, page_size - 1),
        curses.KEY_NPAGE: max(1, page_size - 1),
    }.get(key, 0)
    return max(0, min(last, position + delta))
