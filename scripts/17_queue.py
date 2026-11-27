import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PY = sys.executable  # the venv's python, whatever it's called on this machine
DEV = ["data/dev_clean", "data/dev_hard", "data/dev_shadow"]
QUEUE_DIR = Path("outputs/queue")
SCREEN_STEPS = 8000  # about 35 minutes: enough to rank an idea

# screening runs: name -> extra arguments for 09_train.py. each is one change from s_base
SCREENS = {
    "s_base": [],
    "s_base_seed2": ["--seed", "2"],  # the noise floor at screening length
    "s_c10_shadow": ["--data", "cast_shadow=0.3"],
    "s_c8_ranges": ["--data", "black=0,110", "white=140,255", "max_tilt=75"],
    "s_c9_size640": ["--size", "640", "--batch", "16"],  # same pixels per step as 512 x 24
    "s_c33_ema": ["--ema", "0.999"],
    "s_c24_silu": ["--model", "act=silu"],
    "s_c25_hardswish": ["--model", "act=hardswish"],
    "s_c28_repvgg": ["--model", "block=repvgg"],
    "s_c31_coord": ["--model", "attention=coord"],
    "s_c29_inverted": ["--model", "block=inverted"],
    "s_c30_convnext": ["--model", "block=convnext", "act=gelu"],
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="night1", choices=list(PLANS), help="which list of jobs to run")
    parser.add_argument("--wait-for", default="runs/v0", help="start once this run has finished; '' to start now")
    parser.add_argument("--quick", action="store_true", help="tiny version of everything, to test the queue itself")
    return parser.parse_args()


def finished(run_dir, steps):
    # a run is finished when its log has a validation row at the last step
    log = Path(run_dir) / "log.csv"
    if not log.exists():
        return False
    with open(log) as f:
        rows = list(csv.reader(f))
    return any(row and row[0] == str(steps) for row in rows[1:])


def train_job(name, extra, steps, quick):
    args = ["scripts/09_train.py", "--out", f"runs/{name}", "--steps", str(steps), *extra]
    if quick:
        args += ["--batch", "2", "--size", "256", "--workers", "1", "--val-every", "10", "--val-scenes", "4"]
    elif steps < 30000:
        args += ["--val-every", "2000"]  # fewer pauses on short runs
    if (Path("runs") / name / "last.pt").exists():
        args.append("--resume")  # picks up after a crash or a restart
    return args


def night1(quick):
    dev = ["data/mini"] if quick else DEV
    steps_full, steps_screen = (20, 20) if quick else (30000, SCREEN_STEPS)
    jobs = [
        ("commit", ["git", "add", "-A"], None),
        ("commit2", ["git", "commit", "-m", "queue: evaluation, failure breakdown, pose, parts catalogue"], None),
        ("push", ["git", "push"], None),
        ("v0_eval", [PY, "scripts/11_evaluate.py", *dev, "data/dev_edge" if not quick else "data/mini",
                     "--weights", "runs/v0/best.pt", "--ablate", "--pr", "--out", "outputs/eval/v0"], None),
        ("v0_failures", [PY, "scripts/15_failures.py", *dev, "--weights", "runs/v0/best.pt"], None),
        ("v0_pose", [PY, "scripts/16_pose.py", "--make", "--weights", "runs/v0/best.pt", "--out", "outputs/eval/v0",
                     *(["--images", "5"] if quick else [])], None),
        ("v0_sweeps", [PY, "scripts/11_evaluate.py", "--sweep", "--weights", "runs/v0/best.pt", "--out", "outputs/eval/v0",
                       *(["--sweep-scenes", "2", "--only-sweep", "shadow kind"] if quick else [])], None),
        ("v0_seed2", [PY, *train_job("v0_seed2", ["--seed", "2"], steps_full, quick)], ("runs/v0_seed2", steps_full)),
        ("v0_seed2_eval", [PY, "scripts/11_evaluate.py", *dev, "--weights", "runs/v0_seed2/best.pt", "--cnn-only",
                           "--out", "outputs/eval/v0_seed2"], None),
    ]
    for name, extra in SCREENS.items():
        jobs.append((name, [PY, *train_job(name, extra, steps_screen, quick)], (f"runs/{name}", steps_screen)))
        jobs.append((f"{name}_eval", [PY, "scripts/11_evaluate.py", *dev, "--weights", f"runs/{name}/best.pt",
                                      "--cnn-only", "--out", f"outputs/eval/{name}"], None))
    jobs.append(("compare_full", [PY, "scripts/18_compare.py", "v0", "v0_seed2", "--baseline", "v0", "--noise", "v0_seed2",
                                  "--out", "outputs/queue/compare_full.md", *(["--datasets", "mini"] if quick else [])], None))
    jobs.append(("compare_screens", [PY, "scripts/18_compare.py", *SCREENS, "--baseline", "s_base", "--noise",
                                     "s_base_seed2", "--out", "outputs/queue/compare_screens.md",
                                     *(["--datasets", "mini"] if quick else [])], None))
    # what each part costs in time, measured the way it would be deployed
    for name, extra in SCREENS.items():
        if "--model" in extra:
            model = extra[extra.index("--model") + 1:]
            jobs.append((f"time_{name}", [PY, "scripts/12_benchmark.py", "--runs", "3" if quick else "50", "--model", *model],
                         None))
    jobs.append(("time_base", [PY, "scripts/12_benchmark.py", "--runs", "3" if quick else "50"], None))
    # does a longer schedule help? from scratch, so the learning rate decays over 60k instead of 30k
    steps_long = 40 if quick else 60000
    jobs.append(("v0_long", [PY, *train_job("v0_long", [], steps_long, quick)], ("runs/v0_long", steps_long)))
    jobs.append(("v0_long_eval", [PY, "scripts/11_evaluate.py", *dev, "--weights", "runs/v0_long/best.pt", "--cnn-only",
                                  "--out", "outputs/eval/v0_long"], None))
    jobs.append(("compare_long", [PY, "scripts/18_compare.py", "v0", "v0_seed2", "v0_long", "--baseline", "v0",
                                  "--noise", "v0_seed2", "--out", "outputs/queue/compare_long.md",
                                  *(["--datasets", "mini"] if quick else [])], None))
    return jobs


# plan 2 (27 nov): settle the night1 results. second seeds for the small gains, unseen shadow kinds, v1
SCREENS2 = {
    "s_c10_edge": ["--data", "cast_shadow=0.3", "cast_kinds=edge"],  # blinds and dapple stay unseen
    "s_base_seed3": ["--seed", "3"],
    "s_c29_inverted_seed2": ["--model", "block=inverted", "--seed", "2"],
    "s_c30_convnext_seed2": ["--model", "block=convnext", "act=gelu", "--seed", "2"],
    "s_c24_silu_seed2": ["--model", "act=silu", "--seed", "2"],
}


def q2(quick):
    dev = ["data/mini"] if quick else DEV
    hard_shadow = ["data/mini"] if quick else ["data/dev_hard", "data/dev_shadow"]
    steps_full, steps_screen = (20, 20) if quick else (30000, SCREEN_STEPS)
    mini = ["--datasets", "mini"] if quick else []
    jobs = []
    # why did these runs do what they did? minutes each
    for run in ["s_c10_shadow", "s_c8_ranges", "v0_long", "s_base"]:
        jobs.append((f"{run}_failures", [PY, "scripts/15_failures.py", *hard_shadow, "--weights", f"runs/{run}/best.pt"], None))
    for name, extra in SCREENS2.items():
        jobs.append((name, [PY, *train_job(name, extra, steps_screen, quick)], (f"runs/{name}", steps_screen)))
        jobs.append((f"{name}_eval", [PY, "scripts/11_evaluate.py", *dev, "--weights", f"runs/{name}/best.pt",
                                      "--cnn-only", "--out", f"outputs/eval/{name}"], None))
    jobs.append(("s_c10_edge_failures", [PY, "scripts/15_failures.py", *hard_shadow, "--weights", "runs/s_c10_edge/best.pt"],
                 None))
    runs = ["s_base", "s_base_seed2", "s_base_seed3", "s_c10_shadow", "s_c10_edge", "s_c8_ranges",
            "s_c24_silu", "s_c24_silu_seed2", "s_c29_inverted", "s_c29_inverted_seed2", "s_c30_convnext", "s_c30_convnext_seed2"]
    jobs.append(("compare_screens2", [PY, "scripts/18_compare.py", *runs, "--baseline", "s_base", "--noise", "s_base_seed2",
                                      "--out", "outputs/queue/compare_screens2.md", *mini], None))
    # the likely new baseline: v0 plus shadows in training, full length
    jobs.append(("v1", [PY, *train_job("v1", ["--data", "cast_shadow=0.3"], steps_full, quick)], ("runs/v1", steps_full)))
    jobs.append(("v1_eval", [PY, "scripts/11_evaluate.py", *dev, "data/dev_edge" if not quick else "data/mini",
                             "--weights", "runs/v1/best.pt", "--ablate", "--out", "outputs/eval/v1"], None))
    jobs.append(("v1_failures", [PY, "scripts/15_failures.py", *dev, "--weights", "runs/v1/best.pt"], None))
    jobs.append(("v1_pose", [PY, "scripts/16_pose.py", "--weights", "runs/v1/best.pt", "--out", "outputs/eval/v1"], None))
    jobs.append(("compare_v1", [PY, "scripts/18_compare.py", "v0", "v0_seed2", "v0_long", "v1", "--baseline", "v0",
                                "--noise", "v0_seed2", "--out", "outputs/queue/compare_v1.md", *mini], None))
    return jobs


PLANS = {"night1": night1, "q2": q2}


def log_line(text):
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {text}", flush=True)
    with open(QUEUE_DIR / "summary.txt", "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")


def main():
    args = parse_args()
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    log_line(f"plan {args.plan}")
    if args.wait_for and not args.quick:
        log_line(f"waiting for {args.wait_for} to finish")
        while not finished(args.wait_for, 30000):
            time.sleep(60)
        time.sleep(90)  # let it write its last checkpoint and close
    # git must never stop and ask for a password while nobody is there
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", PYTHONUNBUFFERED="1")
    for name, command, train_target in PLANS[args.plan](args.quick):
        done_marker = QUEUE_DIR / f"{name}.done"
        if done_marker.exists() or (train_target and finished(*train_target)):
            log_line(f"skip {name} (already done)")
            continue
        log_line(f"start {name}: {' '.join(command)}")
        start = time.time()
        with open(QUEUE_DIR / f"{name}.log", "w", encoding="utf-8") as log:
            try:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                        timeout=300 if command[0] == "git" else None)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        minutes = (time.time() - start) / 60
        if code == 0:
            done_marker.touch()
            log_line(f"done  {name} in {minutes:.1f} min")
        else:
            # one failed job shouldn't cost the rest of the night
            log_line(f"FAILED {name} (exit {code}) after {minutes:.1f} min, see outputs/queue/{name}.log")
    log_line("queue finished")


if __name__ == "__main__":
    main()
