"""Render the agent-demonstration video in parts.

    python -m video.make_video                  # everything (first run retrains three runs of A, a few minutes)
    python -m video.make_video --segments 3 4   # re-render only some parts, reusing the saved runs
    python -m video.make_video --suggest-seeds  # which TEST seeds make the clearest demo (from recorded results)
    python -m video.make_video --seed 7         # use another TEST seed (retrains, since the runs change)

Run from the repository root with ffmpeg on PATH. Everything is written to video/out/:
01_title.mp4 ... 07_end.mp4 (one per part), 00_full_video.mp4 (all parts joined) and
commentary.txt (a script to read over the video, timed to the parts).
"""

import argparse
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- edit these

TITLE = "Learning to train a learner"
SUBTITLE = "One Double DQN (B) learns to set the learning rate of another (A) as it learns CartPole"
CREDIT = "CM32032 Reinforcement Learning · Coursework 1"
SEED = 0  # the TEST seed whose runs are shown; --suggest-seeds lists good ones

B_RESULT = "p2_e3_lronly_s0"         # final B on TEST: the runs of A shown in parts 2, 3 and 4
RANDOM_RESULT = "p2_random_lronly"   # B's actions chosen at random: "B before training"
FIXED_RESULT = "p2_noop"             # fixed settings
B_TRAINING_RUNS = ("e3_lronly_s0", "e4_lronly_s1")  # results/outer/<run>/train_log.csv, for part 5

# ---------------------------------------------------------------- the rest

from video.data import (LAST_BLOCK, REPOSITORY, RESULTS, RunTask, collect_run, result_row,  # noqa: E402
                        training_curve)
from video.scenes import (AWAC_OFFLINE_LABEL, AWAC_ONLINE_LABEL, FINAL_B_LABEL, FIXED_LABEL, GATED_LABEL,  # noqa: E402
                          HP400_LABEL, RANDOM_LABEL, SEGMENTS, Story, first_different_block)
from video.style import (AWAC_COLOUR, B_COLOUR, FIXED, FPS, GATED, HEIGHT, HP400, RANDOM, SS, WIDTH,  # noqa: E402
                         _background, format_lr, mix)

OUT = Path(__file__).resolve().parent / "out"
CACHE = OUT / "data.pkl"
FADE_SECONDS = 0.4  # each part fades to the background at its end

FINAL_B_TEST = "p2_e3_lronly_s0+p2_e4_lronly_s1"  # final B = both of B's training seeds, as in the report
TEST_ROWS = [  # label, results name ("a+b" = per-seed mean of two files, as in the report), colour
    (RANDOM_LABEL, RANDOM_RESULT, RANDOM),
    (FIXED_LABEL, FIXED_RESULT, FIXED),
    (GATED_LABEL, "p2_lr_gate", GATED),
    (FINAL_B_LABEL, FINAL_B_TEST, B_COLOUR),
    (HP400_LABEL, "p2_lr_gate_hp400", HP400),
]
VAL_ROWS = [
    (GATED_LABEL, "val_lr_gate", GATED),
    (FINAL_B_LABEL, "val_e3_lronly_s0+val_e4_lronly_s1", B_COLOUR),
    (AWAC_ONLINE_LABEL, "val_awac_lronly_s0+val_awac_lronly_s1", AWAC_COLOUR),
    (AWAC_OFFLINE_LABEL, "val_awac_off_e3", mix(AWAC_COLOUR, (255, 255, 255), 0.35)),
]
GAME_BLOCKS = {B_RESULT: (0, 10, 20, LAST_BLOCK), RANDOM_RESULT: (10, 20, LAST_BLOCK), FIXED_RESULT: ()}


def main() -> None:
    arguments = parse_arguments()
    if arguments.suggest_seeds:
        suggest_seeds()
        return
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg was not found. Install it and make sure `ffmpeg -version` works in this terminal.")
    OUT.mkdir(parents=True, exist_ok=True)

    story = gather(arguments.seed, arguments.retrain)
    report(story)
    names = chosen_segments(arguments.segments)
    durations = render_all(story, names, arguments.jobs)
    durations = {name: durations.get(name) or segment_duration(name) for name, _ in SEGMENTS}
    if all(durations.values()):
        join_parts([name for name, _ in SEGMENTS if durations[name]])
    write_commentary(story, durations)
    print(f"\nDone. Files are in {OUT.relative_to(REPOSITORY)}{os.sep}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the agent-demonstration video in parts.")
    parser.add_argument("--seed", type=int, default=SEED, help=f"TEST seed to show (default {SEED})")
    parser.add_argument("--segments", nargs="+", help="only these parts, by number (1-7) or name")
    parser.add_argument("--retrain", action="store_true", help="retrain the runs of A even if they are saved")
    parser.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)),
                        help="parts rendered at once")
    parser.add_argument("--suggest-seeds", action="store_true", help="rank TEST seeds for the demo, then stop")
    return parser.parse_args()


# ---------------------------------------------------------------- data

def gather(seed: int, retrain: bool) -> Story:
    """The three runs of A (from the cache when it matches), plus the results and B's training curve."""
    key = {"seed": seed, "runs": GAME_BLOCKS}
    runs = None
    if CACHE.exists() and not retrain:
        saved = pickle.loads(CACHE.read_bytes())
        if saved.get("key") == key:
            runs = saved["runs"]
            print(f"Using the saved runs of A for seed {seed} ({CACHE.relative_to(REPOSITORY)}); --retrain to redo them.")
    if runs is None:
        print(f"Retraining A on TEST seed {seed} under {', '.join(GAME_BLOCKS)} (a few minutes)...")
        started = time.time()
        tasks = [RunTask(name, seed, blocks) for name, blocks in GAME_BLOCKS.items()]
        with ProcessPoolExecutor(max_workers=min(len(tasks), os.cpu_count() or 1)) as pool:
            runs = dict(zip(GAME_BLOCKS, pool.map(collect_run, tasks)))
        CACHE.write_bytes(pickle.dumps({"key": key, "runs": runs}))
        print(f"  done in {time.time() - started:.0f} s")

    print("Results for the bars (mean AUC over 30 seeds, 95% CI):")
    test_rows = [row for row in (result_row(*spec) for spec in TEST_ROWS) if row]
    val_rows = [row for row in (result_row(*spec) for spec in VAL_ROWS) if row]
    for panel, rows in (("TEST", test_rows), ("VAL", val_rows)):
        for row in rows:
            print(f"  {panel:<4}  {row.label:<22} {row.mean:.3f}  [{row.low:.3f}, {row.high:.3f}]")
    return Story(seed, TITLE, SUBTITLE, CREDIT, runs[RANDOM_RESULT], runs[FIXED_RESULT], runs[B_RESULT],
                 training_curve(B_TRAINING_RUNS), test_rows, val_rows, {"gated": verdict("p2_lr_gate", FINAL_B_TEST)})


def recorded_auc(name: str, seed: int) -> float | None:
    from brief_figures import auc
    return auc(name).get(seed) if (RESULTS / f"{name}.csv").exists() else None


def report(story: Story) -> None:
    """What the retrained runs show, next to the recorded results, so the seed can be checked before rendering."""
    print(f"\nRuns of A on TEST seed {story.seed} (retrained here; recorded = results/<name>.csv):")
    for label, run in (("Random choices", story.random_run), ("Fixed settings", story.fixed_run),
                       ("Final B", story.b_run)):
        recorded = recorded_auc(run.result_name, run.seed)
        games = ", ".join(f"block {block}: {game.steps}" for block, game in sorted(run.games.items()))
        print(f"  {label:<15} AUC {run.auc:.3f} (recorded {recorded:.3f})" if recorded is not None
              else f"  {label:<15} AUC {run.auc:.3f}", end="")
        print(f"   game steps: {games}" if games else "")
    fork = first_different_block(story.b_run, story.fixed_run)
    print(f"  B first changes the learning rate in block {fork}" if fork else "  B never changes the learning rate")
    problems = []
    if not story.b_run.games[LAST_BLOCK].balanced:
        problems.append(f"B's block-{LAST_BLOCK} game does not balance for all 500 steps")
    if story.b_run.auc <= story.random_run.auc:
        problems.append("random choices beat trained B on this seed")
    if fork is None:
        problems.append("B never changes the learning rate, so part 4 has no turning point")
    if problems:
        print("  Note: " + "; ".join(problems) + ". Consider another seed: python -m video.make_video --suggest-seeds")
    print("  (Small differences from the recorded AUC are normal on a different computer.)")


def suggest_seeds() -> None:
    """Rank TEST seeds by how clearly their recorded runs show learning, without retraining anything."""
    from brief_figures import auc, column, scores
    b_scores, b_auc, random_auc, fixed_auc = scores(B_RESULT), auc(B_RESULT), auc(RANDOM_RESULT), auc(FIXED_RESULT)
    b_lr, fixed_lr = column(B_RESULT, "lr"), column(FIXED_RESULT, "lr")
    rows = []
    for seed in sorted(b_auc):
        changed = [block for block in range(1, LAST_BLOCK + 1)
                   if not math.isclose(b_lr[seed][block], fixed_lr[seed][block], rel_tol=1e-9)]
        fork = changed[0] if changed else None
        clear = (b_scores[seed][LAST_BLOCK] >= 500) + (fork is not None and fork >= 3)
        rows.append((clear, b_auc[seed] - random_auc[seed], seed, fork))
    rows.sort(reverse=True)
    print("TEST seeds ranked for the demo, from the recorded results (best first):")
    print("  seed   B AUC   random   fixed   B-random   B's block-30 score   first lr change")
    for _, gap, seed, fork in rows[:8]:
        print(f"  {seed:>4}   {b_auc[seed]:.3f}   {random_auc[seed]:.3f}    {fixed_auc[seed]:.3f}    {gap:+.3f}"
              f"     {b_scores[seed][LAST_BLOCK]:>6.1f}               {fork if fork else '-'}")
    print("\nPick one with: python -m video.make_video --seed N   (the results card always uses all 30 seeds)")


# ---------------------------------------------------------------- rendering

def chosen_segments(requested) -> list[str]:
    names = [name for name, _ in SEGMENTS]
    if not requested:
        return names
    chosen = []
    for item in requested:
        match = [name for name in names if item == name or item.lstrip("0") == name[:2].lstrip("0")]
        if not match:
            sys.exit(f"Unknown part '{item}'. Parts: {', '.join(names)}")
        chosen += match
    return chosen


def render_all(story: Story, names: list[str], jobs: int) -> dict[str, float]:
    print(f"\nRendering {len(names)} part(s), {jobs} at a time...")
    durations = {}
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        for name, seconds, took in pool.map(render_segment, [(name, story) for name in names]):
            durations[name] = seconds
            print(f"  {name}.mp4  {seconds:5.1f} s of video  (rendered in {took:.0f} s)" if seconds
                  else f"  {name}: skipped (no data for it)")
    return durations


def ffmpeg_command(path: Path) -> list[str]:
    return ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path)]


def render_segment(job) -> tuple[str, float, float]:
    """Encode one part; the last FADE_SECONDS are blended into the background. Returns (name, seconds, render time)."""
    name, story = job
    started = time.time()
    frames = dict(SEGMENTS)[name](story)
    first = next(frames, None)
    if first is None:
        return name, 0.0, 0.0
    path = OUT / f"{name}.mp4"
    encoder = subprocess.Popen(ffmpeg_command(path), stdin=subprocess.PIPE)
    held, fade, count = deque(), round(FADE_SECONDS * FPS), 0
    for canvas in _chain(first, frames):
        held.append(canvas.pixels())
        if len(held) > fade:
            encoder.stdin.write(held.popleft())
        count += 1
    background = np.asarray(_background().reduce(SS), dtype=np.float32)
    for index, pixels in enumerate(held, start=1):
        amount = index / (len(held) + 1)
        frame = np.frombuffer(pixels, np.uint8).reshape(HEIGHT, WIDTH, 3).astype(np.float32)
        encoder.stdin.write((frame * (1 - amount) + background * amount).round().astype(np.uint8).tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f"ffmpeg failed while writing {path}")
    return name, count / FPS, time.time() - started


def _chain(first, rest):
    yield first
    yield from rest


def segment_duration(name: str) -> float | None:
    """Length of an already-rendered part, so commentary times stay right when only some parts are redone."""
    path = OUT / f"{name}.mp4"
    if not path.exists() or shutil.which("ffprobe") is None:
        return None
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                             str(path)], capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def join_parts(names: list[str]) -> None:
    listing = OUT / "parts.txt"
    listing.write_text("".join(f"file '{name}.mp4'\n" for name in names))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing.name,
                    "-c", "copy", "-movflags", "+faststart", "00_full_video.mp4"], cwd=OUT, check=True)
    listing.unlink()
    print("  00_full_video.mp4  all parts joined")


# ---------------------------------------------------------------- commentary

def verdict(base: str, other: str) -> str | None:
    """'above', 'below' or 'level': `other` against `base` by the report's paired 95% CI over the 30 seeds."""
    from brief_figures import paired_diff
    if any(not (RESULTS / f"{part}.csv").exists() for part in f"{base}+{other}".split("+")):
        return None
    _, low, high = paired_diff(base, other)
    return "above" if low > 0 else "below" if high < 0 else "level"


def compared(base: str, base_name: str) -> str:
    return {"above": f"above {base_name}", "below": f"below {base_name}", "level": f"level with {base_name}",
            None: f"compared with {base_name}"}[verdict(base, FINAL_B_TEST)]


def narration(story: Story) -> dict[str, str]:
    b, random_run, fixed = story.b_run, story.random_run, story.fixed_run
    before, after = b.games[0], b.games[LAST_BLOCK]
    lines = {}
    lines["01_title"] = ("In our project, one reinforcement-learning agent, B, learns to control how another "
                         "agent, A, learns.")
    ending = "it balances all 500." if after.balanced else f"it lasts {after.steps}."
    lines["02_a_learns"] = (f"A is a Double DQN learning CartPole. Untrained, it drops the pole after {before.steps} "
                            f"steps. After thirty blocks of training, from the same start, {ending}")
    lines["03_b_learns"] = ("B's job is to choose A's learning rate before every block. On the left, B before "
                            "training, choosing at random; on the right, trained B, on the same seed. The strips "
                            f"show the learning rate each one chose. On this seed, trained B's run scores an AUC of "
                            f"{b.auc:.2f}, against {random_run.auc:.2f} for random choices.")
    fork = first_different_block(b, fixed)
    if fork:
        decided = fork - 1
        verb = "cutting" if b.lrs[fork] < b.lrs[decided] else "raising"
        lines["04_b_acts"] = (f"Against fixed settings, the two runs are identical until B acts. After block "
                              f"{decided}, A scores {b.scores[decided]:.0f}, and B responds by {verb} the learning "
                              f"rate to {format_lr(b.lrs[fork])}. From there the runs separate: AUC "
                              f"{fixed.auc:.2f} with fixed settings, {b.auc:.2f} with B.")
    else:
        lines["04_b_acts"] = "On this seed B kept the learning rate unchanged, so its run matches fixed settings."
    curve = story.training
    if curve is not None:
        text = ("B had to learn this itself. Each point is one round of B's training, over both training seeds; "
                "early rounds are mostly random choices.")
        fixed_reference = curve.references.get("Fixed settings")
        above = next((int(r) for r, m in zip(curve.rounds, curve.mean) if fixed_reference and m > fixed_reference),
                     None)
        if above:
            text += f" By round {above}, A's runs first beat fixed settings."
        lines["05_b_training"] = text
    rows = {row.label: row for row in story.test_rows}
    if FINAL_B_LABEL in rows:
        text = (f"Across all thirty test seeds, final B scores {rows[FINAL_B_LABEL].mean:.2f}: "
                f"{compared(RANDOM_RESULT, 'random choices')}, {compared(FIXED_RESULT, 'fixed settings')}, "
                f"and {compared('p2_lr_gate', 'the hand-made score-gated rule')}.")
        if any(row.label.startswith("AWAC") for row in story.val_rows):
            text += " AWAC, which we added later, was compared on validation seeds only."
        lines["06_results"] = text
    lines["07_end"] = "So A learns to balance the pole, and B learns how to train it. Thanks for watching."
    return lines


def write_commentary(story: Story, durations: dict[str, float | None]) -> None:
    script = narration(story)
    out = ["Commentary for the demonstration video (written by make_video.py from the runs and results shown).",
           f"TEST seed {story.seed}. About 2.5 spoken words per second fits each part; '(fits)' or '(long)' says how",
           "this text compares. If a line runs long, trim it, or freeze the part's last frame in your editor.",
           "",
           "Checked against the data: 'above', 'below' and 'level with' come from the report's paired 95% CIs.",
           ""]
    clock = 0.0
    for name, _ in SEGMENTS:
        seconds = durations.get(name)
        if not seconds or name not in script:
            continue
        words = len(script[name].split())
        fits = "fits" if words <= seconds * 2.6 else f"long: aim for about {int(seconds * 2.5)} words"
        out.append(f"[{_clock(clock)} - {_clock(clock + seconds)}]  {name}.mp4  ({seconds:.1f} s, {words} words, {fits})")
        out.append(script[name])
        out.append("")
        clock += seconds
    out.append(f"Total: {_clock(clock)}")
    (OUT / "commentary.txt").write_text("\n".join(out), encoding="utf-8")
    print(f"  commentary.txt  timed script, {_clock(clock)} in total")


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


if __name__ == "__main__":
    main()
