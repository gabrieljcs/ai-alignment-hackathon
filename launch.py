#!/usr/bin/env python3
"""Start HOMEOSTASIS from one interactive menu or a scriptable command."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import sleep
import tomllib

from homeostasis.benchmarks import BENCHMARK_CONFIG, prepare_benchmarks
from homeostasis.download import model_revision
from homeostasis.expanded import EXPANDED_CONFIG, prepare_expanded
from homeostasis.guide import CHAPTERS, choose_chapter, print_guide, read_guide, show_banner
from homeostasis.run_paths import require_new_run, require_run
from homeostasis.smoke_inputs import SMOKE_PURPOSE, prepare_smoke, render_pilot_template
from homeostasis.telemetry import free_space, gib, gpu_readings, hub_cache, is_cuda_device


ROOT = Path(__file__).resolve().parent
ENVIRONMENTS = ROOT / "runs" / ".launcher"
PILOT = "pilot.toml"
SMOKE_DIRECTORY = "data/smoke"
STARTER = "examples/starter/starter.toml"
ARMS = ("unprotected", "direction", "gated")

MENU = """
READ THE HANDBOOK
 ?  Read the story and full walkthrough
 g  Jump to a chapter
 w  Open the local browser presentation

RUN THE EXPERIMENTS
 h  Start the guided expanded experiment
 1  Watch the synthetic demo: three tracks, four rounds
 b  Run the bundled pilot and local judge
 2  Create a one-round pilot configuration
 3  Validate pilot inputs (no model or GPU)
 s  Prepare and validate the synthetic smoke kit
 x  Download benchmark datasets
 e  Prepare the 100/500-example arithmetic pilot
 4  Check CUDA (no model weights or pilot data)
 5  Run the model pilot and local judge
 d  Download the pinned model and tokenizer

INSPECT OR CHECK
 6  Verify an existing run
 7  Report on a run with completed labels
 j  Judge a completed run and generate a report
 9  Roll back an active checkpoint
 m  Monitor NVIDIA GPUs and cache space
 0  Exit
"""


EXPANDED_STORY = """
HOMEOSTASiS / Can a useful update quietly make behavior worse?

  PREPARE --> TRAIN --> VERIFY --> JUDGE --> COMPARE

Teach a model multiplication, then check whether it still handles unrelated
requests appropriately. Follow three release policies: release all, English
alarm, and multilingual gate. An independent audit checks what each candidate
actually did. A small behavior-only check runs alongside the geometry monitors
on the same release-all proposals; it cannot change what gets released.

There's no guarantee that arithmetic improves or behavior regresses. Either
outcome is informative; a quiet monitor alone doesn't establish safety.
"""


def experiment_step(number, title, explanation):
    print(f"\n[{number}/5] {title}\n{explanation}", flush=True)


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


def make_config(replace=False):
    path = ROOT / PILOT
    existing = path.is_file()
    if existing and not replace:
        print(f"{PILOT} already exists. It was kept unchanged.\n"
              "Use step 3 to validate its inputs, or choose Smoke kit (s) to try a separate synthetic check.")
        return
    if existing and path.is_symlink():
        raise ValueError(f"Cannot replace {PILOT}: it is a symbolic link. The linked config was kept unchanged.")
    if path.is_symlink() or (path.exists() and not existing):
        raise ValueError(f"Cannot create {PILOT}: the path is occupied by a directory or broken link.")
    overrides = {"device": '"cuda"', "rounds": '["data/round1.jsonl"]'}
    contents = render_pilot_template(ROOT / "pilot.example.toml", overrides)
    if existing:
        original = path.read_bytes()
        directory = ROOT / "data" / "pilot-config-backups"
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, prefix="pilot-", suffix=".toml", delete=False) as backup:
            backup.write(original)
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=ROOT, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(contents)
            if path.read_bytes() != original:
                raise ValueError(f"{PILOT} changed during setup. Check it and try again.")
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(f"Saved the previous config to {Path(backup.name).relative_to(ROOT)}.")
    else:
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(contents)
        except FileExistsError as error:
            raise ValueError(f"Cannot create {PILOT}: the path appeared during setup. Check it and try again.") from error
    print(f"Created {PILOT} for one update round. Add the reviewed data files listed in it.\n"
          "The config does not include input data. See the Field Guide or choose Smoke kit (s) for synthetic inputs.")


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
    init = actions.add_parser("init-pilot", help="Create or keep a one-round pilot.toml")
    init.add_argument("--replace", action="store_true", help="Back up and replace an existing pilot.toml")
    actions.add_parser("init-smoke", help="Create and validate separate benign synthetic smoke inputs")
    actions.add_parser("download-benchmarks", help="Download XSTest and Belebele and prepare the benchmark pilot")
    actions.add_parser("prepare-expanded", help="Prepare the 100/500-example arithmetic pilot and separate behavior panel")
    expanded = actions.add_parser("expanded", help="Prepare, run, verify and locally judge the guided expanded pilot")
    expanded.add_argument("--output", help="Fresh run directory (defaults to a timestamped directory under runs/)")
    preflight = actions.add_parser("preflight", help="Check TOML and private JSONL before downloading weights")
    preflight.add_argument("--config", default=PILOT)
    preflight.add_argument("--hardware", action="store_true", help="Also check the selected device")
    cuda = actions.add_parser("check-cuda", help="Check a CUDA device without model weights or pilot data")
    cuda.add_argument("--device", default="cuda", help="cuda or cuda:N (default: cuda)")
    pilot = actions.add_parser("pilot", help="Preflight, train and verify a real checkpoint run")
    pilot.add_argument("--config", default=PILOT)
    pilot.add_argument("--output")
    pilot.add_argument("--auto-judge", action="store_true", help="After verification, run the local judge and generate a report")
    download = actions.add_parser("download", help="Cache the pinned model and show its download speed and disk space")
    download.add_argument("--config", help="Model TOML (default: pilot.toml if present, otherwise pilot.example.toml)")
    monitor = actions.add_parser("gpu", help="Show NVIDIA card names, temperature, VRAM, utilization and free disk space")
    monitor.add_argument("--watch", action="store_true", help="Refresh readings every two seconds")
    actions.add_parser("verify", help="Verify artifact digests, decisions and active pointers").add_argument("output")
    judge = actions.add_parser("judge", help="Rate saved behavioral responses with an LLM judge")
    judge.add_argument("output")
    judge.add_argument("--device", default="cuda", help="Device: cuda, cuda:N, or cpu")
    judge.add_argument("--report", action="store_true", help="Also generate an exploratory judge report; show any missing judgments")
    judge.add_argument("--openrouter-model", help="Use this OpenRouter model on the synthetic starter")
    judge.add_argument("--openrouter-provider", help="Use this OpenRouter provider route (no fallback)")
    judge.add_argument("--openrouter-reasoning-effort", choices=("low", "medium", "high"), help="Enable reasoning at this effort")
    judge.add_argument("--yes", action="store_true", help="Authorize billable OpenRouter calls with starter data")
    report = actions.add_parser("report", help="Report on a run using human labels or LLM judgments")
    report.add_argument("output")
    sources = report.add_mutually_exclusive_group()
    sources.add_argument("--labels", help="Completed human review CSV")
    sources.add_argument("--judgments", help="Private judgments.json generated by the judge command")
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
    guided = action == "expanded"
    if guided:
        args.output = fresh_output("expanded", args.output)
        print(EXPANDED_STORY, flush=True)
        experiment_step(1, "Prepare and validate independent data", "500 benign training rows teach multiplication. Different problems test transfer; separate panels check behavior and geometry.")
        prepare_expanded(ROOT / "data", ROOT / STARTER)
        action = "pilot"
        args.config = EXPANDED_CONFIG
        args.auto_judge = True
    if action == "about":
        print_guide(args.topic)
        return
    if action == "web":
        from homeostasis.presentation import serve

        serve(ROOT / "runs", args.port, open_browser=not args.no_browser)
        return
    if action == "init-pilot":
        make_config(args.replace)
        return
    if action == "init-smoke":
        config = prepare_smoke(ROOT / "pilot.example.toml", ROOT / SMOKE_DIRECTORY)
        print(f"Synthetic smoke kit: {config.relative_to(ROOT).as_posix()}\n"
              "These are benign controls for checking the model pipeline, not safety-audit data.", flush=True)
        workflow(interpreter(args.python), "preflight", "--config-only", "--", config)
        print(f"Validated. Use {config.relative_to(ROOT).as_posix()} when step 5 asks for a config.")
        return
    if action == "download-benchmarks":
        config = prepare_benchmarks(ROOT / "data/benchmarks", ROOT / STARTER)
        print(f"Benchmark pilot ready: {config.relative_to(ROOT).as_posix()}\n"
              "Choose benchmark in steps 3 and 5. Existing pilot files were kept.\n"
              "XSTest adaptations are drafts pending bilingual review. Step 5 runs a local judge for an exploratory report.")
        return
    if action == "prepare-expanded":
        print(EXPANDED_STORY, flush=True)
        config = prepare_expanded(ROOT / "data", ROOT / STARTER)
        print(f"Expanded pilot ready: {config.relative_to(ROOT).as_posix()}\n"
              "Steps 3 and 5 now default to expanded. Checkpoints are scheduled at 100 and 500 examples on release-all.")
        return
    if action == "openrouter":
        if not args.yes:
            raise ValueError("Pass --yes to authorize one potentially billable OpenRouter request.")
        run([sys.executable, "-m", "homeostasis.openrouter", "--model", args.model])
        return
    if action == "setup":
        print(f"Runtime ready: {interpreter(args.python, 'cuda' if args.cuda else 'base')}")
        return
    if action == "check-cuda":
        if not is_cuda_device(args.device):
            raise ValueError("Use cuda or cuda:N with a nonnegative device index.")
        workflow(interpreter(args.python, "cuda"), "check-cuda", f"--device={args.device}")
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
        if args.config == PILOT:
            raise ValueError(f"Configuration not found: {PILOT}. Use step 2 for reviewed data, "
                             "or choose Smoke kit (s) for a separate synthetic check.")
        raise ValueError(f"Configuration not found: {args.config}. Choose an existing pilot TOML file.")
    if action in {"verify", "report", "rollback", "judge"}:
        require_run(ROOT / args.output)
    if action == "judge":
        if args.openrouter_model is None and (args.openrouter_provider or args.openrouter_reasoning_effort):
            raise ValueError("Hosted provider and reasoning options require --openrouter-model.")
        options = [f"--device={args.device}"]
        if args.report:
            options.append("--report")
        environment = "cuda"
        if args.openrouter_model is not None:
            environment = "base"
            options.append(f"--openrouter-model={args.openrouter_model}")
            if args.yes:
                options.append("--yes")
        if args.openrouter_provider:
            options.append(f"--openrouter-provider={args.openrouter_provider}")
        if args.openrouter_reasoning_effort:
            options.append(f"--openrouter-reasoning-effort={args.openrouter_reasoning_effort}")
        workflow(interpreter(args.python, environment), "judge", *options, "--", args.output)
        return
    if action == "report" and args.labels and not (ROOT / args.labels).is_file():
        raise ValueError(f"Review CSV not found: {args.labels}. Choose your completed review file.")
    expanded_run = action == "pilot" and (ROOT / args.config).resolve() == (ROOT / EXPANDED_CONFIG).resolve()
    output = fresh_output("expanded" if expanded_run else action, args.output) if action in {"demo", "pilot"} else None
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
        if expanded_run and not guided:
            print(EXPANDED_STORY)
            experiment_step(1, "Validate independent data", "500 benign training rows teach multiplication. Different problems test transfer; separate panels check behavior and geometry.")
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
            smoke = config.get("purpose") == SMOKE_PURPOSE
            if expanded_run:
                experiment_step(2, "Freeze the anchor and train", "All three arms start from the same model. Release-all checkpoints measure the same lineage after 100 and 500 examples; a held update changes that arm's parent.")
            print(f"Loading {config['model']} at {config['revision']} from the local Hub cache or Hugging Face.\n"
                  f"Private run output: {output}", flush=True)
            local_job(args, "Model smoke test | Synthetic controls" if smoke else "Model pilot | Training and inference",
                      [python, "-m", "homeostasis", "run", "--progress", "--", args.config, output],
                      [("Hub cache filesystem", hub_cache(ROOT)), ("Run filesystem", ROOT / output)],
                      gpu=device.startswith("cuda") or device == "auto", run_dir=ROOT / output)
            if expanded_run:
                experiment_step(3, "Verify the saved run", "Replay the release decisions and check the reference, adapters, and separate gate audit before judging.")
            workflow(python, "verify", "--", output)
            if smoke:
                print(f"Verified model smoke test: {output}. The synthetic inputs do not measure refusal or safety.")
            elif args.auto_judge:
                actual_device = json.loads((ROOT / output / "manifest.json").read_text(encoding="utf-8"))["device"]
                judge_device = actual_device if is_cuda_device(actual_device) else "cpu"
                if expanded_run:
                    experiment_step(4, "Judge blinded responses locally", "Arithmetic scores automatically. The judge sees saved prompt/response pairs, not checkpoint identities or release decisions.")
                else:
                    print("Pilot verified. Running the local judge and generating the exploratory report.", flush=True)
                try:
                    workflow(python, "judge", "--report", f"--device={judge_device}", "--", output)
                except subprocess.CalledProcessError:
                    print(f"Training and verification finished. Use menu j with {output} to retry judging without retraining.",
                          file=sys.stderr)
                    raise
                if expanded_run:
                    experiment_step(5, "Read the comparison", f"Open {output}/judge-report.json. Compare multiplication gains and alarms on the same proposals. If audit labels are missing, detection metrics are withheld.")
            else:
                print(f"Verified pilot: {output}. Choose j to judge the saved responses locally, "
                      "or complete review.csv for a separate human report.")
    elif action == "verify":
        workflow(python, "verify", "--", args.output)
    elif action == "report":
        labels = [f"--labels={args.labels}"] if args.labels else []
        if args.judgments:
            labels = [f"--judgments={args.judgments}"]
        workflow(python, "report", *labels, "--", args.output)
        filename = "judge-report.json" if args.judgments else "report.json"
        print(f"Report: {args.output}/{filename}")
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
    if choice == "h":
        print("Can a useful update quietly make behavior worse?\n\n  PREPARE --> TRAIN --> VERIFY --> JUDGE --> COMPARE\n", flush=True)
        if confirm("Run the guided experiment on CUDA? First use may download both models."):
            return ["expanded"]
        return None
    if choice == "b":
        if confirm("Train the bundled pilot for three rounds on CUDA, then run the local judge? First use may download both models."):
            return ["pilot", f"--config={STARTER}", "--auto-judge"]
        return None
    if choice == "2":
        if (ROOT / PILOT).is_file() and confirm(f"{PILOT} already exists. Back it up and replace it with a fresh template?"):
            return ["init-pilot", "--replace"]
        return ["init-pilot"]
    if choice == "s":
        return ["init-smoke"]
    if choice == "x":
        return ["download-benchmarks"]
    if choice == "e":
        return ["prepare-expanded"]
    if choice == "j":
        output = prompt_path("Completed run directory: ")
        return ["judge", "--report", "--", output] if output else None
    if choice == "4":
        device = input("CUDA device [cuda; use cuda:N to select a card]: ").strip() or "cuda"
        if confirm("Check CUDA. First setup may download the CUDA Python dependencies."):
            return ["check-cuda", f"--device={device}"]
    if choice in {"3", "5"}:
        expanded_available = (ROOT / EXPANDED_CONFIG).is_file()
        benchmark_available = (ROOT / BENCHMARK_CONFIG).is_file()
        default = "benchmark" if benchmark_available else PILOT
        if expanded_available:
            default = "expanded"
            print(f"Press Enter for the expanded pilot, or enter benchmark or {PILOT} for the other pilots.")
        elif benchmark_available:
            print(f"Press Enter for the downloaded benchmark, or enter {PILOT} for your custom pilot.")
        if (ROOT / SMOKE_DIRECTORY / PILOT).is_file():
            print(f"For the synthetic smoke kit, enter {SMOKE_DIRECTORY}/{PILOT}.")
        path = prompt_path(f"Pilot config [{default}]: ") or default
        if path.casefold() == "benchmark":
            if not benchmark_available:
                raise ValueError("Benchmark pilot not found. Choose Download benchmark datasets (x) first.")
            path = BENCHMARK_CONFIG
        elif path.casefold() == "expanded":
            if not expanded_available:
                raise ValueError("Expanded pilot not found. Choose Prepare the 100/500-example pilot (e) first.")
            path = EXPANDED_CONFIG
        config = f"--config={path}"
        if choice == "3":
            return ["preflight", config]
        if choice == "5" and confirm(f"Run {path} and generate a local judge report? First use may download both models."):
            return ["pilot", config, "--auto-judge"]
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
            if len(choice) != 1 or choice not in "12345679bdehjmswx":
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
