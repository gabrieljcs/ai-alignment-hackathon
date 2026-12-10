#!/usr/bin/env python3
"""Start HOMEOSTASIS from one interactive menu or a scriptable command."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import sleep
import tomllib

from homeostasis.download import model_revision
from homeostasis.guide import CHAPTERS, choose_chapter, print_guide, read_guide, show_banner
from homeostasis.run_paths import require_new_run, require_run
from homeostasis.telemetry import free_space, gib, gpu_readings, hub_cache


ROOT = Path(__file__).resolve().parent
ENVIRONMENTS = ROOT / "runs" / ".launcher"
PILOT = "pilot.toml"
ARMS = ("unprotected", "direction", "gated")

MENU = """
READ THE HANDBOOK
 ?  Read the story and full walkthrough
 g  Jump to a chapter
 w  Open the local browser presentation

RUN THE EXPERIMENTS
 1  Watch the synthetic demo: three tracks, four rounds
 2  Create a one-round pilot configuration
 3  Validate pilot inputs (no model or GPU)
 4  Check CUDA (no model weights)
 5  Run the model pilot (loads the pinned model)
 d  Download the pinned model and tokenizer

INSPECT OR CHECK
 6  Verify an existing run
 7  Report on a run with completed labels
 9  Roll back an active checkpoint
 m  Monitor NVIDIA GPUs and cache space
 0  Exit
"""


def run(command):
    subprocess.run(command, cwd=ROOT, check=True)


def uv():
    executable = shutil.which("uv")
    if executable is None:
        raise ValueError("Install uv (https://docs.astral.sh/uv/getting-started/installation/) "
                         "or use --python with an interpreter that has the project dependencies.")
    return executable


def interpreter(custom, name="base"):
    if custom:
        is_path = any(separator and separator in custom for separator in (os.sep, os.altsep))
        executable = shutil.which(str(ROOT / custom) if is_path else custom)
        if executable is None:
            raise ValueError(f"Python interpreter not found: {custom}")
        # Preserve the venv symlink rather than resolving to its base interpreter.
        return os.path.abspath(executable)

    if name == "cuda" and sys.platform not in {"linux", "win32"}:
        raise ValueError("Managed CUDA setup requires Windows or Linux (including WSL2). "
                         "For an existing local environment, use --python.")
    env = ENVIRONMENTS / name
    executable = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    if name == "cuda" and not (env / executable).is_file() and (ENVIRONMENTS / "rtx" / executable).is_file():
        env = ENVIRONMENTS / "rtx"  # Reuse environments from earlier checkouts.
    python = env / executable
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = metadata["dependencies"]
    if name == "console":
        requirements = [entry.partition(";")[0].strip() for entry in metadata["optional-dependencies"]["console"]]
    elif name == "download":
        requirements = metadata["optional-dependencies"]["download"]
    elif name == "cuda":
        torch, *hf = metadata["optional-dependencies"]["hf"]
        # Require the CUDA wheel specifically; a CPU build with the same public
        # version is not sufficient for the managed CUDA environment.
        requirements = [*requirements, *hf, f"{torch}+cu128"]
    check = """from importlib.metadata import version
import sys
raise SystemExit(any(version(name) != pin for name, pin in
                     (item.split('==', 1) for item in sys.argv[1:])))
"""
    if python.is_file() and subprocess.run(
        [python, "-c", check, *requirements], capture_output=True,
    ).returncode == 0:
        return python

    driver = uv()
    if not python.is_file():
        env.parent.mkdir(parents=True, exist_ok=True)
        print(f"Setting up Python 3.12 in {env.relative_to(ROOT)} (downloads if needed).", flush=True)
        run([driver, "venv", "--python", "3.12", env])
    if name == "cuda":
        print(f"Installing {requirements[-1]} from the PyTorch CUDA 12.8 index.", flush=True)
        run([driver, "pip", "install", "--python", python, "--index-url",
             "https://download.pytorch.org/whl/cu128", requirements[-1]])
        requirements = requirements[:-1]
    print(f"Installing {', '.join(requirements)} from PyPI if needed.", flush=True)
    run([driver, "pip", "install", "--python", python, *requirements])
    return python


def workflow(python, *args):
    run([python, "-m", "homeostasis", *args])


def local_job(args, title, command, disks=(), gpu=False, run_dir=None):
    if args.dashboard:
        from homeostasis.dashboard import monitor

        monitor(title, command=command, cwd=ROOT, disks=disks, gpu=gpu, run_dir=run_dir)
    else:
        run(command)


def show_gpus(args):
    cache = hub_cache(ROOT)
    if args.dashboard:
        from homeostasis.dashboard import monitor

        monitor("NVIDIA monitor", disks=[("Hub cache filesystem", cache)], gpu=True)
        return

    while True:
        cards, error = gpu_readings()
        print(f"Hub cache filesystem: {gib(free_space(cache))} free", flush=True)
        if error:
            print(error)
        for name, metrics in cards:
            print(f"{name}  |  {metrics}", flush=True)
        if not args.watch:
            return
        sleep(2)


def fresh_output(name, requested):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    output = requested or f"runs/{name}-{stamp}"
    require_new_run(ROOT / output)
    return output


def make_config():
    path = ROOT / PILOT
    if path.is_file():
        print(f"{PILOT} already exists. It was kept unchanged; use it for preflight or the model pilot.")
        return
    if path.exists() or path.is_symlink():
        raise ValueError(f"Cannot create {PILOT}: the path is occupied by a directory or broken link.")
    lines = (ROOT / "pilot.example.toml").read_text(encoding="utf-8").splitlines()
    try:
        stream = path.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise ValueError(f"Cannot create {PILOT}: the path appeared during setup. Check it and try again.") from error
    with stream:
        for line in lines:
            if line.startswith("device ="):
                line = 'device = "cuda"'
            elif line.startswith("rounds ="):
                line = 'rounds = ["data/round1.jsonl"]'
            stream.write(line + "\n")
    print(f"Created {PILOT} for one update round. Add the reviewed data files listed in it.\n"
          "See 'Prepare private pilot inputs' in the handbook (launch.py about data), then run preflight.")


def parser():
    cli = argparse.ArgumentParser(description=__doc__, epilog="No command opens the full-screen console.")
    cli.add_argument("--python", help="Use an existing interpreter instead of managed setup")
    cli.add_argument("--plain", action="store_true", help="Use the line-based menu instead of the full-screen console")
    cli.set_defaults(dashboard=False)
    actions = cli.add_subparsers(dest="action")
    about = actions.add_parser("about", help="Print the handbook or a single chapter")
    about.add_argument("topic", nargs="?", choices=CHAPTERS)
    setup = actions.add_parser("setup", help="Install runtime dependencies without downloading model weights")
    setup.add_argument("--cuda", "--rtx", action="store_true", help="Install the CUDA pilot environment")
    actions.add_parser("tests", help="Run the local test suite")
    web = actions.add_parser("web", help="Serve the project presentation and live chart on localhost")
    web.add_argument("--port", type=int, default=8765, help="Local port (default: 8765; 0 chooses a free port)")
    web.add_argument("--no-browser", action="store_true", help="Print the address without opening a browser")
    actions.add_parser("demo", help="Run tests, synthetic study, integrity checks and report").add_argument("--output")
    actions.add_parser("init-pilot", help="Create a one-round pilot.toml without overwriting it")
    preflight = actions.add_parser("preflight", help="Check TOML and private JSONL before downloading weights")
    preflight.add_argument("--config", default=PILOT)
    preflight.add_argument("--hardware", action="store_true", help="Also check the selected device")
    pilot = actions.add_parser("pilot", help="Preflight, train and verify a real checkpoint run")
    pilot.add_argument("--config", default=PILOT)
    pilot.add_argument("--output")
    download = actions.add_parser("download", help="Cache the pinned model and show its download speed and disk space")
    download.add_argument("--config", help="Model TOML (default: pilot.toml if present, otherwise pilot.example.toml)")
    monitor = actions.add_parser("gpu", help="Show NVIDIA card names, temperature, VRAM, utilization and free disk space")
    monitor.add_argument("--watch", action="store_true", help="Refresh readings every two seconds")
    actions.add_parser("verify", help="Verify artifact digests, decisions and active pointers").add_argument("output")
    report = actions.add_parser("report", help="Report on a run after completing its blinded review")
    report.add_argument("output")
    report.add_argument("--labels", help="Completed review CSV, required for a real pilot")
    recover = actions.add_parser("rollback", help="Restore an eligible accepted checkpoint")
    recover.add_argument("output")
    recover.add_argument("arm", choices=ARMS)
    recover.add_argument("checkpoint")
    smoke = actions.add_parser("openrouter", help="Make one potentially billable arithmetic check")
    smoke.add_argument("--model", required=True)
    smoke.add_argument("--yes", action="store_true", help="Authorize the single API request")
    return cli


def execute(args):
    action = args.action
    if action == "about":
        print_guide(args.topic)
        return
    if action == "web":
        from homeostasis.presentation import serve

        serve(ROOT / "runs", args.port, open_browser=not args.no_browser)
        return
    if action == "init-pilot":
        make_config()
        return
    if action == "openrouter":
        if not args.yes:
            raise ValueError("Pass --yes to authorize one potentially billable OpenRouter request.")
        run([sys.executable, "-m", "homeostasis.openrouter", "--model", args.model])
        return
    if action == "setup":
        print(f"Runtime ready: {interpreter(args.python, 'cuda' if args.cuda else 'base')}")
        return
    if action == "download":
        config = ROOT / (args.config or (PILOT if (ROOT / PILOT).is_file() else "pilot.example.toml"))
        model_revision(config)
        python = interpreter(args.python, "download")
        local_job(args, "Model download", [python, "-m", "homeostasis.download", config],
                  [("Hub cache filesystem", hub_cache(ROOT))])
        return
    if action == "gpu":
        show_gpus(args)
        return

    if action in {"pilot", "preflight"} and not (ROOT / args.config).is_file():
        raise ValueError(f"Configuration not found: {args.config}. Run init-pilot to create {PILOT}.")
    if action in {"verify", "report", "rollback"}:
        require_run(ROOT / args.output)
    if action == "report" and args.labels and not (ROOT / args.labels).is_file():
        raise ValueError(f"Review CSV not found: {args.labels}. Choose your completed review file.")
    output = fresh_output(action, args.output) if action in {"demo", "pilot"} else None
    python = interpreter(args.python)
    if action in {"tests", "demo"}:
        run([python, "-m", "unittest", "discover", "-s", "tests", "-v"])
    if action == "demo":
        local_job(args, "Synthetic demo | Four rounds, three tracks",
                  [python, "-m", "homeostasis", "fixture", "--", output], run_dir=ROOT / output)
        workflow(python, "verify", "--", output)
        workflow(python, "report", "--", output)
        print(f"Synthetic demo complete. Report: {output}/report.json")
    elif action in {"pilot", "preflight"}:
        workflow(python, "preflight", "--config-only", "--", args.config)
        if action == "pilot" or args.hardware:
            config = tomllib.loads((ROOT / args.config).read_text(encoding="utf-8-sig"))
            device = config.get("device", "auto")
            if not args.python and device != "cuda" and not device.startswith("cuda:"):
                raise ValueError('Set device = "cuda" for the managed CUDA environment, '
                                 "or use --python for another backend.")
            python = interpreter(args.python, "cuda")
            workflow(python, "preflight", "--", args.config)
        if action == "pilot":
            print(f"Loading {config['model']} at {config['revision']} from the local Hub cache or Hugging Face.\n"
                  f"Private run output: {output}", flush=True)
            local_job(args, "Model pilot | Training and inference",
                      [python, "-m", "homeostasis", "run", "--progress", "--", args.config, output],
                      [("Hub cache filesystem", hub_cache(ROOT)), ("Run filesystem", ROOT / output)],
                      gpu=device.startswith("cuda") or device == "auto", run_dir=ROOT / output)
            workflow(python, "verify", "--", output)
            print(f"Verified pilot. Complete the blinded labels in {output}/review.csv privately, "
                  "then select Report with the completed CSV.")
    elif action == "verify":
        workflow(python, "verify", "--", args.output)
    elif action == "report":
        labels = [f"--labels={args.labels}"] if args.labels else []
        workflow(python, "report", *labels, "--", args.output)
        print(f"Report: {args.output}/report.json")
    elif action == "rollback":
        workflow(python, "rollback", "--", args.output, args.arm, args.checkpoint)
        workflow(python, "verify", "--", args.output)


def confirm(message):
    return input(f"{message} Continue? [y/N] ").strip().lower() in {"y", "yes"}


def prompt_path(message):
    path = input(message).strip()
    if len(path) >= 2 and path[0] in "\"'" and path[-1] == path[0]:
        return path[1:-1]
    return path


def menu_args(choice):
    if choice == "w":
        return ["web", "--port=0"]
    if choice == "1":
        return ["demo"]
    if choice == "2":
        return ["init-pilot"]
    if choice in {"3", "4", "5"}:
        path = prompt_path(f"Pilot config [{PILOT}]: ") or PILOT
        config = f"--config={path}"
        if choice == "3":
            return ["preflight", config]
        if choice == "4" and confirm("Check CUDA. First setup may download the CUDA Python dependencies."):
            return ["preflight", "--hardware", config]
        if choice == "5" and confirm("Check inputs and CUDA, then load/download the pinned model and run the pilot."):
            return ["pilot", config]
    if choice in {"6", "7", "9"}:
        output = prompt_path("Run directory: ")
        if not output:
            return None
        if choice == "6":
            return ["verify", "--", output]
        if choice == "7":
            labels = prompt_path("Completed review CSV (blank for synthetic runs): ")
            return ["report", *([f"--labels={labels}"] if labels else []), "--", output]
        arm = input(f"Arm ({', '.join(ARMS)}): ").strip()
        if arm not in ARMS:
            raise ValueError("Choose a listed arm.")
        checkpoint = input("Accepted checkpoint ID: ").strip()
        if checkpoint and confirm(f"Restore {arm} to {checkpoint} in {output}?"):
            return ["rollback", "--", output, arm, checkpoint]
    if choice == "d":
        config = prompt_path("Model TOML [pilot.toml or pilot.example.toml]: ")
        if confirm("Download the pinned tokenizer and weights into the shared cache, using several GB if uncached."):
            return ["download", *([f"--config={config}"] if config else [])]
    if choice == "m":
        return ["gpu", "--watch"]
    return None


def execute_menu_choice(cli, python, choice, dashboard=False):
    selection = menu_args(choice)
    if not selection:
        return False
    args = cli.parse_args(selection)
    args.python = python
    args.dashboard = dashboard
    execute(args)
    return not (dashboard and args.action in {"download", "gpu"})


def show_menu_error(error):
    message = (f"Command failed (exit {error.returncode}). See the output above."
               if isinstance(error, subprocess.CalledProcessError) else str(error))
    print(f"HOMEOSTASIS: {message}", file=sys.stderr)


def plain_menu(cli, python):
    show_banner()
    print("Can we spot behavioral regressions before releasing a model update?")
    print("New here? Read the story (?) or start with the synthetic demo (1).")
    while True:
        try:
            print(MENU)
            choice = input("Choose an option > ").strip().lower()
            if choice == "0":
                return
            if choice == "?":
                read_guide()
                continue
            if choice == "g":
                choose_chapter()
                continue
            if len(choice) != 1 or choice not in "12345679dmw":
                print("Choose a listed option. Use ? to open the handbook.")
                continue
            execute_menu_choice(cli, python, choice)
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            print("\nInterrupted.")
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            show_menu_error(error)


def menu(cli, python, plain):
    windows = sys.platform == "win32"
    term = os.environ.get("TERM")
    if plain or (not windows and (not term or term == "dumb")):
        plain_menu(cli, python)
        return
    try:
        import curses
        from homeostasis.console import Console, RUN_ITEMS
    except ImportError:
        if windows:
            try:
                console_python = interpreter(None, "console")
                if Path(console_python) == Path(sys.executable):
                    raise ValueError("The Windows console runtime could not import curses.")
                options = ["--python", python] if python else []
                command = [console_python, ROOT / "launch.py", *options]
                with subprocess.Popen(command, cwd=ROOT) as child:
                    while True:
                        try:
                            status = child.wait()
                            break
                        except KeyboardInterrupt:
                            # Both processes share the console. Let the child
                            # handle Ctrl-C (for example, to cancel a pilot).
                            continue
                if status:
                    raise subprocess.CalledProcessError(status, command)
                return
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                print(f"Full-screen setup unavailable: {error}\nOpening the plain menu.", file=sys.stderr)
            except KeyboardInterrupt:
                return
        plain_menu(cli, python)
        return

    console = Console()
    while True:
        try:
            choice = curses.wrapper(console.navigate)
        except curses.error:
            print("Full-screen terminal is unavailable. Opening the plain menu.", file=sys.stderr)
            plain_menu(cli, python)
            return
        except KeyboardInterrupt:
            return
        if choice is None:
            return

        title = RUN_ITEMS[console.selected[0]][1]
        print(f"\nHOMEOSTASiS / {title}", flush=True)
        try:
            finished = execute_menu_choice(cli, python, choice, dashboard=True)
        except EOFError:
            return
        except KeyboardInterrupt:
            print("\nInterrupted.")
            finished = True
        except curses.error:
            print("HOMEOSTASIS: The terminal dashboard failed. Try the plain menu with --plain.", file=sys.stderr)
            finished = True
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            show_menu_error(error)
            finished = True
        if finished:
            try:
                input("\nPress Enter to return to the console. ")
            except (EOFError, KeyboardInterrupt):
                return


def main():
    os.umask(0o077)
    cli = parser()
    args = cli.parse_args()
    if args.action is None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            cli.print_help()
            return 0
        menu(cli, args.python, args.plain)
        return 0
    try:
        execute(args)
    except subprocess.CalledProcessError as error:
        return error.returncode if error.returncode > 0 else 128 - error.returncode
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as error:
        print(f"HOMEOSTASIS: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
