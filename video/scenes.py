"""Drawing components (cart-pole, charts, strips, bars) and the seven segments built from them.

Each segment is a generator of Canvas frames; make_video encodes them. Times are in seconds.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from video.data import CARTPOLE_STEPS_PER_SECOND, LAST_BLOCK, TIME_LIMIT_STEPS, Game, ResultRow, Run, TrainingCurve
from video.style import (AWAC_COLOUR, B_COLOUR, BAD, FIXED, FPS, GATED, GOOD, GRID, HEIGHT, LR_COLOURS, MARGIN, PANEL,
                         PANEL_EDGE, RANDOM, TEXT, TEXT_2, TEXT_3, WIDTH, Canvas, appear, background_at, clamp,
                         ease_in_out, fade_text, format_lr, frames, mix)

DARK_TEXT = (12, 18, 30)
POLE_LIMIT = 12 * 2 * math.pi / 360  # CartPole ends the game past 12 degrees

# Row labels for the results card; make_video uses the same names, and the end card looks rows up by them.
RANDOM_LABEL, FIXED_LABEL, GATED_LABEL = "Random choices", "Fixed settings", "Score-gated rule"
FINAL_B_LABEL, HP400_LABEL = "Final B (2 seeds)", "Gated, period 400 *"
AWAC_ONLINE_LABEL, AWAC_OFFLINE_LABEL = "AWAC online (2 seeds)", "AWAC offline"


@dataclass
class Story:
    """Everything the segments show, gathered by make_video."""

    seed: int
    title: str
    subtitle: str
    credit: str
    random_run: Run   # B's actions chosen at random: B before training
    fixed_run: Run    # fixed settings
    b_run: Run        # final B
    training: TrainingCurve | None
    test_rows: list[ResultRow] = field(default_factory=list)
    val_rows: list[ResultRow] = field(default_factory=list)
    verdicts: dict[str, str] = field(default_factory=dict)  # "gated" -> "above" / "below" / "level", paired 95% CI


# ---------------------------------------------------------------- shared pieces

def header(canvas: Canvas, t: float, number: int, title: str, subtitle: str) -> None:
    """Section number, title and subtitle, easing in over the first second."""
    title_in, subtitle_in = appear(t, 0.0, 0.6), appear(t, 0.25, 0.6)
    chip = (MARGIN + 24, 86)
    canvas.circle(chip, 24, fill=mix(background_at(chip[1]), B_COLOUR, title_in))
    canvas.text(chip, str(number), 24, "bold", mix(background_at(chip[1]), DARK_TEXT, title_in), "mm")
    fade_text(canvas, (MARGIN + 66, 86), title, 40, title_in, "semibold", anchor="lm", rise=8)
    fade_text(canvas, (MARGIN + 66, 130), subtitle, 22, subtitle_in, fill=TEXT_2, anchor="lm", rise=8)
    divider = (WIDTH - 2 * MARGIN) * appear(t, 0.1, 0.9)
    canvas.line([(MARGIN, 168), (MARGIN + divider, 168)], GRID, 2)


def footer(canvas: Canvas, credit: str, note: str = "") -> None:
    canvas.text((MARGIN, HEIGHT - 32), credit, 16, fill=TEXT_3, anchor="ls")
    if note:
        canvas.text((WIDTH - MARGIN, HEIGHT - 32), note, 16, fill=TEXT_3, anchor="rs")


def panel(canvas: Canvas, box, amount: float = 1.0) -> None:
    middle = background_at((box[1] + box[3]) / 2)
    canvas.rect(box, fill=mix(middle, PANEL, amount), outline=mix(middle, PANEL_EDGE, amount), width=1.5, radius=22)


def badge(canvas: Canvas, xy, message: str, colour: tuple, amount: float, anchor_right: bool = False) -> None:
    """A rounded label in `colour`, fading in with `amount`."""
    if amount <= 0:
        return
    width = canvas.text_width(message, 20, "semibold") + 36
    x0 = xy[0] - width if anchor_right else xy[0]
    base = background_at(xy[1])
    canvas.rect((x0, xy[1], x0 + width, xy[1] + 40), fill=mix(base, mix(PANEL, colour, 0.18), amount),
                outline=mix(base, colour, amount * 0.8), width=1.5, radius=20)
    canvas.text((x0 + width / 2, xy[1] + 20), message, 20, "semibold", mix(base, colour, amount), "mm")


# ---------------------------------------------------------------- the cart-pole

def cartpole(canvas: Canvas, box, state, colour: tuple, fell: bool = False, dim: float = 0.0) -> None:
    """CartPole's state drawn to scale in `box`: track +-2.4, a pole of length 1."""
    x0, y0, x1, y1 = box
    scale = min((x1 - x0) * 0.88 / 4.8, (y1 - y0 - 80) / 1.5)
    spare = (y1 - y0) - 1.45 * scale - 34  # room above the pole tip; keep some of it below the track too
    centre_x, track_y = (x0 + x1) / 2, y1 - 34 - max(0.0, spare * 0.45)
    base = PANEL

    def tone(c):
        return mix(c, base, dim)

    canvas.line([(centre_x - 2.4 * scale, track_y), (centre_x + 2.4 * scale, track_y)], tone(TEXT_3), 3)
    for edge in (-2.4, 2.4):
        canvas.line([(centre_x + edge * scale, track_y - 12), (centre_x + edge * scale, track_y + 12)], tone(TEXT_3), 3)
    for tick in (-1.2, 0.0, 1.2):
        canvas.line([(centre_x + tick * scale, track_y + 6), (centre_x + tick * scale, track_y + 14)], tone(GRID), 2)

    cart_x = centre_x + float(state[0]) * scale
    angle = float(state[2])
    cart_width, cart_height, wheel = 0.46 * scale, 0.24 * scale, 0.065 * scale
    cart_bottom = track_y - 2 * wheel
    cart_top = cart_bottom - cart_height
    canvas.rect((cart_x - cart_width * 0.62, track_y - 4, cart_x + cart_width * 0.62, track_y + 4),
                fill=tone(mix(base, (0, 0, 0), 0.35)), radius=4)  # shadow
    for side in (-0.28, 0.28):
        canvas.circle((cart_x + side * cart_width, track_y - wheel), wheel, fill=tone((70, 82, 104)))
        canvas.circle((cart_x + side * cart_width, track_y - wheel), wheel * 0.4, fill=tone((150, 160, 178)))
    canvas.rect((cart_x - cart_width / 2, cart_top, cart_x + cart_width / 2, cart_bottom),
                fill=tone((214, 222, 235)), radius=8)
    canvas.line([(cart_x - cart_width / 2 + 10, cart_top + 6), (cart_x + cart_width / 2 - 10, cart_top + 6)],
                tone((240, 244, 250)), 2)

    pole_colour = tone(BAD if fell else colour)
    pivot = (cart_x, cart_top + 4)
    for limit in (-POLE_LIMIT, POLE_LIMIT):  # the game ends once the pole tilts past these
        end = (pivot[0] + math.sin(limit) * scale * 1.08, pivot[1] - math.cos(limit) * scale * 1.08)
        canvas.dashed(pivot, end, tone(mix(base, TEXT_3, 0.75)), 1.5, dash=7, gap=7)
    tip = (pivot[0] + math.sin(angle) * scale, pivot[1] - math.cos(angle) * scale)
    pole_width = 0.075 * scale
    canvas.line([pivot, tip], pole_colour, pole_width)
    canvas.circle(tip, pole_width / 2, fill=pole_colour)
    canvas.circle(pivot, pole_width * 0.75, fill=tone((90, 102, 126)))
    canvas.circle(pivot, pole_width * 0.3, fill=tone((200, 208, 222)))


def game_panel(canvas: Canvas, box, title: str, subtitle: str, colour: tuple, game: Game | None,
               step: float, amount: float = 1.0, finished: bool = False, idle_text: str = "") -> None:
    """A panel with one of A's games at `step`; `finished` shows the outcome badge."""
    panel(canvas, box, amount)
    x0, y0, x1, y1 = box
    fade_text(canvas, (x0 + 52, y0 + 38), title, 26, amount, "semibold", anchor="lm", rise=0)
    canvas.circle((x0 + 32, y0 + 38), 8, fill=mix(background_at(y0), colour, amount))
    fade_text(canvas, (x0 + 32, y0 + 72), subtitle, 18, amount, fill=TEXT_2, anchor="lm", rise=0)
    scene = (x0 + 20, y0 + 96, x1 - 20, y1 - 20)
    if game is None:
        cartpole(canvas, scene, np.zeros(4), colour, dim=0.7)
        if idle_text:
            canvas.text(((x0 + x1) / 2, (scene[1] + scene[3]) / 2 - 30), idle_text, 22, fill=TEXT_3, anchor="mm")
        return
    shown = min(int(step), game.steps)
    canvas.text((x1 - 32, y0 + 38), f"{shown}", 34, "bold", mix(background_at(y0), TEXT, amount), "rm")
    canvas.text((x1 - 32, y0 + 72), "steps balanced", 16, fill=TEXT_3, anchor="rm")
    fell = finished and not game.balanced
    cartpole(canvas, scene, game.states[shown], colour, fell=fell)
    if finished:
        message = f"Balanced all {TIME_LIMIT_STEPS} steps" if game.balanced else f"Fell after {game.steps} steps"
        badge(canvas, (x0 + 32, scene[1] + 4), message, GOOD if game.balanced else BAD, 1.0)


# ---------------------------------------------------------------- charts

@dataclass
class Axes:
    """Maps data to pixels inside `box` (the plotting area, not the panel)."""

    box: tuple
    x_range: tuple
    y_range: tuple

    def x(self, value: float) -> float:
        low, high = self.x_range
        return self.box[0] + (value - low) / (high - low) * (self.box[2] - self.box[0])

    def y(self, value: float) -> float:
        low, high = self.y_range
        return self.box[3] - (value - low) / (high - low) * (self.box[3] - self.box[1])


def draw_axes(canvas: Canvas, axes: Axes, y_ticks, x_ticks, y_label: str, x_label: str,
              y_format=lambda v: f"{v:g}") -> None:
    x0, y0, x1, y1 = axes.box
    for value in y_ticks:
        canvas.line([(x0, axes.y(value)), (x1, axes.y(value))], GRID, 1.5)
        canvas.text((x0 - 14, axes.y(value)), y_format(value), 17, fill=TEXT_3, anchor="rm")
    for value in x_ticks:
        canvas.text((axes.x(value), y1 + 14), f"{value:g}", 17, fill=TEXT_3, anchor="mt")
    canvas.text((x0 - 14, y0 - 26), y_label, 17, fill=TEXT_2, anchor="ls")
    canvas.text((x1, y1 + 44), x_label, 17, fill=TEXT_2, anchor="rt")


def draw_series(canvas: Canvas, axes: Axes, xs, values, colour: tuple, progress: float, width: float = 4.5,
                head: bool = True) -> None:
    """A line revealed up to index `progress` (fractional), with a glowing head while it moves."""
    if progress <= 0:
        return
    last = min(int(progress), len(values) - 1)
    points = [(axes.x(xs[i]), axes.y(values[i])) for i in range(last + 1)]
    fraction = progress - last
    if fraction > 0 and last + 1 < len(values):
        x = xs[last] + (xs[last + 1] - xs[last]) * fraction
        y = values[last] + (values[last + 1] - values[last]) * fraction
        points.append((axes.x(x), axes.y(y)))
    canvas.line(points, colour, width)
    if head:
        canvas.glow_dot(points[-1], width * 1.3, colour)


def draw_band(canvas: Canvas, axes: Axes, xs, low, high, colour: tuple, progress: float) -> None:
    last = min(int(progress), len(xs) - 1)
    if last < 1:
        return
    upper = [(axes.x(xs[i]), axes.y(high[i])) for i in range(last + 1)]
    lower = [(axes.x(xs[i]), axes.y(low[i])) for i in reversed(range(last + 1))]
    canvas.polygon(upper + lower, fill=mix(PANEL, colour, 0.28))


def nearest_lr_colour(lr: float) -> tuple:
    level = min(LR_COLOURS, key=lambda key: abs(math.log10(key) - math.log10(lr)))
    return LR_COLOURS[level]


def lr_strip(canvas: Canvas, axes: Axes, y: float, lrs, upto: float, label: str, colour: tuple) -> None:
    """One cell per block 1..30, coloured by the learning rate used, lined up with the chart's blocks."""
    canvas.circle((MARGIN + 34, y + 12), 7, fill=colour)
    canvas.text((MARGIN + 50, y + 12), label, 18, fill=TEXT_2, anchor="lm")
    cell = axes.x(1) - axes.x(0)
    for block in range(1, LAST_BLOCK + 1):
        left = axes.x(block - 0.5) + 1.5
        box = (left, y, left + cell - 3, y + 24)
        if block <= upto:
            canvas.rect(box, fill=nearest_lr_colour(lrs[block]), radius=4)
        else:
            canvas.rect(box, outline=GRID, width=1, radius=4)


def lr_legend(canvas: Canvas, right: float, y: float) -> None:
    x = right
    for level in sorted(LR_COLOURS):  # 3e-5, 1e-4, 1e-3 from the right
        text = f"lr {format_lr(level)}"
        x -= canvas.text_width(text, 17) + 8
        canvas.text((x, y + 10), text, 17, fill=TEXT_3, anchor="lm")
        x -= 30
        canvas.rect((x, y, x + 22, y + 20), fill=LR_COLOURS[level], radius=4)
        x -= 26


# ---------------------------------------------------------------- 1. title

def segment_title(story: Story):
    for frame in range(frames(6.5)):
        t = frame / FPS
        canvas = Canvas()
        amount = appear(t, 0.0, 0.9)
        icon = (WIDTH / 2 - 300, 230, WIDTH / 2 + 300, 470)
        sway = np.array([0.45 * math.sin(t * 0.8), 0, 0.12 * math.sin(t * 1.6 + 0.6), 0])
        cartpole(canvas, icon, sway, B_COLOUR, dim=0.85 - 0.6 * amount)
        fade_text(canvas, (WIDTH / 2, 560), story.title, 78, appear(t, 0.3, 0.9), "bold", anchor="mm")
        accent = 340 * appear(t, 0.9, 0.9)
        canvas.line([(WIDTH / 2 - accent, 625), (WIDTH / 2 + accent, 625)], B_COLOUR, 4)
        fade_text(canvas, (WIDTH / 2, 680), story.subtitle, 30, appear(t, 1.1, 0.9), fill=TEXT_2, anchor="mm")
        fade_text(canvas, (WIDTH / 2, 760), story.credit, 22, appear(t, 1.6, 0.9), fill=TEXT_3, anchor="mm")
        yield canvas


# ---------------------------------------------------------------- 2. A learns

def segment_a_learns(story: Story):
    before, after = story.b_run.games[0], story.b_run.games[LAST_BLOCK]
    slow, fast = 0.25, 2.0
    intro = 1.8
    right_duration = after.steps / (CARTPOLE_STEPS_PER_SECOND * fast)
    left_play = before.steps / (CARTPOLE_STEPS_PER_SECOND * slow)
    left_cycle = left_play + 1.0
    play = max(right_duration, 2 * left_cycle)
    total = intro + play + 4.5
    left_box, right_box = (MARGIN, 200, 940, 880), (980, 200, WIDTH - MARGIN, 880)
    for frame in range(frames(total)):
        t = frame / FPS
        canvas = Canvas()
        header(canvas, t, 1, "A learns to balance the pole",
               "A is a Double DQN learning CartPole · its greedy play from the same start · "
               "the game ends if the pole passes the dashed 12° lines")
        amount = appear(t, 0.3, 0.6)
        played = t - intro
        if played < 0:
            left_step, left_done = 0, False
        else:
            within = played % left_cycle if played < play else left_play
            left_step = min(within * CARTPOLE_STEPS_PER_SECOND * slow, before.steps)
            left_done = within >= left_play
        right_step = clamp(played * CARTPOLE_STEPS_PER_SECOND * fast, 0, after.steps) if played > 0 else 0
        right_done = played >= right_duration
        game_panel(canvas, left_box, "Before training", "Block 0 · untrained network · ¼× speed, replayed",
                   (130, 145, 170), before, left_step, amount, left_done)
        game_panel(canvas, right_box, "After training",
                   f"Block {LAST_BLOCK} · {LAST_BLOCK * 1000:,} training steps · {fast:g}× speed",
                   B_COLOUR, after, right_step, amount, right_done)
        verdict = appear(t, intro + play + 0.3, 0.7)
        fade_text(canvas, (WIDTH / 2, 950), f"{before.steps} steps   →   {after.steps} steps", 40, verdict,
                  "bold", anchor="mm")
        footer(canvas, story.credit, f"TEST seed {story.seed} · A trained under final B")
        yield canvas


# ---------------------------------------------------------------- 3. B learns (random vs trained)

def _play_seconds(games, speed: float) -> float:
    return max(2.2, max(game.steps for game in games) / (CARTPOLE_STEPS_PER_SECOND * speed) + 1.3)


def segment_b_learns(story: Story):
    random_run, b_run = story.random_run, story.b_run
    speed = 4.0
    phases = [("intro", 0, 0, 1.2)]
    previous = 0
    for block in (10, 20, LAST_BLOCK):
        phases.append(("grow", previous, block, 2.4))
        phases.append(("play", block, block, _play_seconds([random_run.games[block], b_run.games[block]], speed)))
        previous = block
    phases.append(("hold", LAST_BLOCK, LAST_BLOCK, 4.5))

    left_box, right_box = (MARGIN, 192, 940, 552), (980, 192, WIDTH - MARGIN, 552)
    chart_panel = (MARGIN, 572, WIDTH - MARGIN, 1012)
    axes = Axes((MARGIN + 200, 622, WIDTH - MARGIN - 60, 836), (0, LAST_BLOCK), (0, 500))
    blocks = list(range(LAST_BLOCK + 1))
    t = 0.0
    for kind, start, end, duration in phases:
        for frame in range(frames(duration)):
            local = frame / FPS
            canvas = Canvas()
            header(canvas, t, 2, "B learns how to train A",
                   "Before training, B picks learning rates at random · after training, it uses what it learned · same seed")
            amount = appear(t, 0.3, 0.6)
            if kind == "grow":
                progress = start + (end - start) * ease_in_out(local / duration)
            else:
                progress = end
            block_now = int(round(progress)) if kind != "grow" else int(progress)
            for box, run, title, colour in ((left_box, random_run, "B before training: random choices", RANDOM),
                                            (right_box, b_run, "B after training", B_COLOUR)):
                if kind == "play" or (kind == "hold"):
                    game = run.games[end]
                    step = local * CARTPOLE_STEPS_PER_SECOND * speed if kind == "play" else game.steps
                    finished = step >= game.steps
                    subtitle = f"A's play after block {end} · lr {format_lr(run.lrs[end])} · {speed:g}× speed"
                    game_panel(canvas, box, title, subtitle, colour, game, step, amount, finished)
                else:
                    game_panel(canvas, box, title, "A is training…", colour, None, 0, amount,
                               idle_text=f"block {block_now} of {LAST_BLOCK}" if kind == "grow" else "")
            panel(canvas, chart_panel, amount)
            draw_axes(canvas, axes, range(0, 501, 100), range(0, 31, 5), "A's evaluation score",
                      "block (1,000 training steps each)")
            canvas.dashed((axes.box[0], axes.y(475)), (axes.box[2], axes.y(475)), mix(PANEL, GOOD, 0.55), 2)
            canvas.text((axes.box[2] - 6, axes.y(475) + 6), "solved (475)", 15, fill=mix(PANEL, GOOD, 0.8),
                        anchor="rt")
            draw_series(canvas, axes, blocks, random_run.scores, RANDOM, progress, head=kind == "grow")
            draw_series(canvas, axes, blocks, b_run.scores, B_COLOUR, progress, head=kind == "grow")
            lr_strip(canvas, axes, 908, random_run.lrs, progress, "Random", RANDOM)
            lr_strip(canvas, axes, 940, b_run.lrs, progress, "Trained B", B_COLOUR)
            lr_legend(canvas, WIDTH - MARGIN - 30, 980)
            if kind == "hold":
                summary = appear(local, 0.2, 0.7)
                fade_text(canvas, (MARGIN + 30, 990), f"AUC of this run:  random {random_run.auc:.2f}   ·   "
                          f"trained B {b_run.auc:.2f}", 18, summary, "semibold", anchor="lm", rise=0)
            footer(canvas, story.credit, f"TEST seed {story.seed}")
            yield canvas
            t += 1 / FPS


# ---------------------------------------------------------------- 4. the moment B acts

def first_different_block(run: Run, other: Run) -> int | None:
    for block in range(1, LAST_BLOCK + 1):
        if not math.isclose(run.lrs[block], other.lrs[block], rel_tol=1e-9):
            return block
    return None


def segment_fork(story: Story):
    fixed, b_run = story.fixed_run, story.b_run
    fork = first_different_block(b_run, fixed)
    per_block = 0.2
    phases = [("intro", 0, 0, 1.2)]
    if fork is None:
        phases += [("grow", 0, LAST_BLOCK, LAST_BLOCK * per_block), ("hold", LAST_BLOCK, LAST_BLOCK, 3.5)]
    else:
        phases += [("grow", 0, fork - 1, (fork - 1) * per_block), ("pause", fork - 1, fork - 1, 5.0),
                   ("grow", fork - 1, LAST_BLOCK, (LAST_BLOCK - fork + 1) * per_block),
                   ("hold", LAST_BLOCK, LAST_BLOCK, 4.0)]
    chart_panel = (MARGIN, 192, WIDTH - MARGIN, 880)
    axes = Axes((MARGIN + 200, 250, WIDTH - MARGIN - 60, 800), (0, LAST_BLOCK), (0, 500))
    strips_panel = (MARGIN, 898, WIDTH - MARGIN, 1012)
    blocks = list(range(LAST_BLOCK + 1))
    t, callout_since = 0.0, None
    for kind, start, end, duration in phases:
        for frame in range(frames(duration)):
            local = frame / FPS
            canvas = Canvas()
            header(canvas, t, 3, "The moment B acts",
                   "Fixed settings and trained B on the same seed: identical runs until B changes the learning rate")
            amount = appear(t, 0.3, 0.6)
            progress = start + (end - start) * ease_in_out(local / duration) if kind == "grow" else end
            panel(canvas, chart_panel, amount)
            draw_axes(canvas, axes, range(0, 501, 100), range(0, 31, 5), "A's evaluation score",
                      "block (1,000 training steps each)")
            draw_series(canvas, axes, blocks, fixed.scores, FIXED, progress, head=kind == "grow")
            draw_series(canvas, axes, blocks, b_run.scores, B_COLOUR, progress, width=3.5, head=kind == "grow")
            if fork is not None and progress < fork - 0.5 and t > 1.0:
                fade_text(canvas, (axes.box[0] + 24, axes.box[1] + 10), "Identical so far: same seed, same settings",
                          20, appear(t, 1.2, 0.6), "semibold", fill=TEXT_2, anchor="la", rise=0)
            if fork is not None and progress >= fork - 1 and kind != "intro":
                callout_since = t if callout_since is None else callout_since
                _fork_callout(canvas, axes, fork, b_run, [fixed.scores, b_run.scores], appear(t, callout_since, 0.6))
            if fork is None and kind == "hold":
                fade_text(canvas, (axes.box[0] + 24, axes.box[1] + 10),
                          f"On this seed B kept the learning rate at {format_lr(b_run.lrs[1])}", 20,
                          appear(local, 0.2, 0.6), "semibold", anchor="la", rise=0)
            panel(canvas, strips_panel, amount)
            decided = fork is not None and progress >= fork - 1 and kind != "intro"
            shown = max(progress, fork) if decided else progress  # B's new choice appears with the callout
            lr_strip(canvas, axes, 912, fixed.lrs, shown, "Fixed settings", FIXED)
            lr_strip(canvas, axes, 944, b_run.lrs, shown, "Trained B", B_COLOUR)
            if decided:
                left = axes.x(fork - 0.5) + 1.5
                cell = axes.x(1) - axes.x(0)
                glow = appear(t, callout_since, 0.6)
                canvas.rect((left - 4, 940, left + cell + 1, 972), outline=mix(PANEL, B_COLOUR, glow), width=2.5,
                            radius=6)
            lr_legend(canvas, WIDTH - MARGIN - 30, 980)
            if kind == "hold":
                fade_text(canvas, (MARGIN + 30, 990), f"AUC of this run:  fixed settings {fixed.auc:.2f}   ·   "
                          f"trained B {b_run.auc:.2f}", 18, appear(local, 0.2, 0.7), "semibold", anchor="lm", rise=0)
            footer(canvas, story.credit, f"TEST seed {story.seed}")
            yield canvas
            t += 1 / FPS


def _fork_callout(canvas: Canvas, axes: Axes, fork: int, b_run: Run, series, amount: float) -> None:
    decision_block = fork - 1
    x = axes.x(decision_block + 0.5)
    canvas.dashed((x, axes.box[1]), (x, axes.box[3]), mix(PANEL, B_COLOUR, amount), 2.5)
    new_lr, old_lr = b_run.lrs[fork], b_run.lrs[decision_block]
    verb = "cuts" if new_lr < old_lr else "raises"
    lines = [f"After block {decision_block}, A scores {b_run.scores[decision_block]:.0f}",
             f"B {verb} the learning rate to {format_lr(new_lr)}"]
    width = max(canvas.text_width(line, 22, "semibold") for line in lines) + 44
    left, top = _quiet_spot(axes, x, width, 92, series)
    base = PANEL
    canvas.rect((left, top, left + width, top + 92), fill=mix(base, mix(PANEL, B_COLOUR, 0.16), amount),
                outline=mix(base, B_COLOUR, amount), width=2, radius=16)
    canvas.text((left + 22, top + 30), lines[0], 22, "semibold", mix(base, TEXT, amount), "lm")
    canvas.text((left + 22, top + 64), lines[1], 22, "semibold", mix(base, B_COLOUR, amount), "lm")


def _quiet_spot(axes: Axes, x: float, width: float, height: float, series) -> tuple[float, float]:
    """Where to put a box beside the line at x so it covers as little of the curves as possible."""
    points = []
    for values in series:
        for block in range(len(values) - 1):
            for step in np.linspace(0, 1, 12):
                points.append((axes.x(block + step), axes.y(values[block] + (values[block + 1] - values[block]) * step)))
    candidates = [(x + 24, axes.box[1] + 50), (x + 24, axes.box[3] - height - 40),
                  (x - 24 - width, axes.box[1] + 50), (x - 24 - width, axes.box[3] - height - 40),
                  (x + 24, (axes.box[1] + axes.box[3] - height) / 2), (x - 24 - width, (axes.box[1] + axes.box[3] - height) / 2)]
    inside = [c for c in candidates if c[0] >= axes.box[0] + 10 and c[0] + width <= axes.box[2]]

    def covered(corner):
        left, top = corner
        return sum(left - 12 <= px <= left + width + 12 and top - 12 <= py <= top + height + 12 for px, py in points)

    return min(inside or candidates[:1], key=covered)


# ---------------------------------------------------------------- 5. B's training

def segment_training(story: Story):
    curve = story.training
    if curve is None:
        return
    chart_panel = (MARGIN, 192, WIDTH - MARGIN, 880)
    axes = Axes((MARGIN + 200, 250, WIDTH - MARGIN - 330, 800), (0.5, curve.rounds[-1] + 0.5), (0, 0.8))
    strip_panel = (MARGIN, 898, WIDTH - MARGIN, 1012)
    fixed_reference = curve.references.get("Fixed settings")
    above = None
    if fixed_reference is not None:
        above = next((int(r) for r, m in zip(curve.rounds, curve.mean) if m > fixed_reference), None)
    grow = 8.0
    total = 1.2 + grow + 5.0
    xs = list(curve.rounds)
    for frame in range(frames(total)):
        t = frame / FPS
        canvas = Canvas()
        header(canvas, t, 4, "B improves as it trains",
               f"Mean AUC of A's runs in each of B's {len(xs)} training rounds · final B, both training seeds "
               "· band: 95% CI")
        amount = appear(t, 0.3, 0.6)
        progress = (len(xs) - 1) * ease_in_out((t - 1.2) / grow) if t > 1.2 else 0.0
        panel(canvas, chart_panel, amount)
        draw_axes(canvas, axes, [0, 0.2, 0.4, 0.6, 0.8], [1, 6, 12, 18, 24, 30, 36], "AUC of A's runs",
                  "B's training round", y_format=lambda v: f"{v:.1f}")
        for label, value in curve.references.items():
            colour = FIXED if label.startswith("Fixed") else GATED
            canvas.dashed((axes.box[0], axes.y(value)), (axes.box[2], axes.y(value)), mix(PANEL, colour, 0.8), 2)
            canvas.text((axes.box[2] + 16, axes.y(value)), f"{label}  {value:.2f}", 18, fill=colour, anchor="lm")
        draw_band(canvas, axes, xs, curve.low, curve.high, B_COLOUR, progress)
        draw_series(canvas, axes, xs, curve.mean, B_COLOUR, progress, head=progress < len(xs) - 1)
        if above is not None and progress >= above - 1:
            note = appear(t, 1.2 + grow * 0.5, 0.6) if progress < len(xs) - 1 else 1.0
            x = axes.x(above)
            canvas.dashed((x, axes.box[1] + 40), (x, axes.box[3]), mix(PANEL, GOOD, 0.7 * note), 2)
            fade_text(canvas, (x + 14, axes.box[1] + 52), f"First above fixed settings: round {above}", 20, note,
                      "semibold", fill=GOOD, anchor="lm", rise=0)
        panel(canvas, strip_panel, amount)
        canvas.text((axes.box[2] + 40, 936), "B's exploration rate ε", 18, fill=TEXT_2, anchor="lm")
        canvas.text((axes.box[2] + 40, 964), "share of B's choices made at random", 15, fill=TEXT_3, anchor="lm")
        cell = axes.x(2) - axes.x(1)
        for index, (round_number, epsilon) in enumerate(zip(curve.rounds, curve.epsilon)):
            left = axes.x(round_number - 0.5) + 1.5
            box = (left, 922, left + cell - 3, 976)
            if index <= progress:
                canvas.rect(box, fill=mix(PANEL, (210, 220, 236), 0.15 + 0.85 * float(epsilon)), radius=4)
                if index in (0, len(xs) - 1):
                    canvas.text(((box[0] + box[2]) / 2, 994), f"ε {epsilon:.2f}".rstrip("0").rstrip("."), 15,
                                fill=TEXT_3, anchor="mt")
            else:
                canvas.rect(box, outline=GRID, width=1, radius=4)
        footer(canvas, story.credit, "Training rounds include exploration, so they are not comparable with the test results")
        yield canvas


# ---------------------------------------------------------------- 6. results

def segment_results(story: Story):
    total = 13.5
    highest = max(row.high for row in story.test_rows + story.val_rows)
    top = max(0.8, math.ceil(highest * 10 + 0.5) / 10)  # same scale on both panels
    panels = [((MARGIN, 192, 1120, 930), "TEST", "30 seeds never used for choices", story.test_rows),
              ((1150, 192, WIDTH - MARGIN, 930), "VAL", "AWAC, added later, judged on VAL only", story.val_rows)]
    for frame in range(frames(total)):
        t = frame / FPS
        canvas = Canvas()
        header(canvas, t, 5, "Results across 30 runs",
               "AUC = mean evaluation score over the 30 blocks ÷ 500 · bars: mean · lines: 95% bootstrap CI")
        delay = 0.4
        for box, name, note, rows in panels:
            if not rows:
                continue
            _bars_panel(canvas, box, name, note, rows, t, delay, top)
            delay += 0.35 * len(rows) + 0.4
        fade_text(canvas, (MARGIN, 968), "* chosen on VAL, then evaluated once on TEST", 17, appear(t, 2.0, 0.6),
                  fill=TEXT_3, anchor="lm", rise=0)
        footer(canvas, story.credit)
        yield canvas


def _bars_panel(canvas: Canvas, box, name: str, note: str, rows: list[ResultRow], t: float, delay: float,
                top: float) -> None:
    panel(canvas, box, appear(t, delay - 0.3, 0.6))
    x0, y0, x1, y1 = box
    fade_text(canvas, (x0 + 32, y0 + 40), name, 28, appear(t, delay - 0.2, 0.6), "bold", anchor="lm", rise=0)
    fade_text(canvas, (x0 + 32 + canvas.text_width(name, 28, "bold") + 16, y0 + 42), note, 18,
              appear(t, delay - 0.1, 0.6), fill=TEXT_2, anchor="lm", rise=0)
    label_width = max(canvas.text_width(row.label, 20, "semibold") for row in rows) + 48
    axes = Axes((x0 + label_width, y0 + 100, x1 - 110, y1 - 70), (0, top), (0, 1))
    for tick in np.arange(0, top + 1e-9, 0.2):
        canvas.line([(axes.x(tick), axes.box[1] - 10), (axes.x(tick), axes.box[3] + 6)], GRID, 1.5)
        canvas.text((axes.x(tick), axes.box[3] + 16), f"{tick:.1f}", 16, fill=TEXT_3, anchor="mt")
    row_height = (axes.box[3] - axes.box[1]) / len(rows)
    for index, row in enumerate(rows):
        start = delay + 0.35 * index
        grow = appear(t, start, 0.9)
        y = axes.box[1] + row_height * (index + 0.5)
        fade_text(canvas, (x0 + 32, y), row.label, 20, appear(t, start - 0.1, 0.5), "semibold", anchor="lm", rise=0)
        if grow <= 0:
            continue
        bar_end = axes.x(row.mean * grow)
        canvas.rect((axes.x(0), y - 17, bar_end, y + 17), fill=mix(PANEL, row.colour, 0.85), radius=7)
        whisker = appear(t, start + 0.7, 0.4)
        if whisker > 0:
            colour = mix(PANEL, TEXT, whisker)
            canvas.line([(axes.x(row.low), y), (axes.x(row.high), y)], colour, 3)
            for end in (row.low, row.high):
                canvas.line([(axes.x(end), y - 10), (axes.x(end), y + 10)], colour, 3)
            canvas.text((axes.x(max(row.high, row.mean)) + 16, y), f"{row.mean:.3f}", 20, "bold", colour, "lm")


# ---------------------------------------------------------------- 7. end card

def takeaways(story: Story) -> list[tuple[str, tuple]]:
    """The end card's three lines, worded from the data so they cannot claim more than it shows."""
    before, after = story.b_run.games[0], story.b_run.games[LAST_BLOCK]
    ending = f"the full {after.steps}" if after.balanced else f"{after.steps}"
    lines = [(f"A learns CartPole: from {before.steps} steps of balancing to {ending}", GOOD)]
    test = {row.label: row for row in story.test_rows}
    final_b, random_row = test.get(FINAL_B_LABEL), test.get(RANDOM_LABEL)
    fixed_row, gated_row = test.get(FIXED_LABEL), test.get(GATED_LABEL)
    if final_b and random_row and fixed_row:
        lines.append((f"Trained B: AUC {final_b.mean:.2f} on TEST, against {random_row.mean:.2f} for random choices"
                      f" and {fixed_row.mean:.2f} for fixed settings", B_COLOUR))
    verdict = story.verdicts.get("gated")
    if final_b and gated_row and verdict:
        wording = {"level": "matched", "above": "beat", "below": "came close to"}[verdict]
        lines.append((f"B learned by itself and {wording} the hand-made score-gated rule "
                      f"({final_b.mean:.2f} vs {gated_row.mean:.2f})", GATED))
    val = {row.label: row for row in story.val_rows}
    awac, val_b = val.get(AWAC_OFFLINE_LABEL), val.get(FINAL_B_LABEL)
    if awac and val_b:
        lines.append((f"AWAC, trained offline on B's logged data, reached {awac.mean:.2f} on VAL "
                      f"(B: {val_b.mean:.2f})", AWAC_COLOUR))
    return lines


def segment_end(story: Story):
    lines = takeaways(story)
    spacing = 100 if len(lines) <= 3 else 86
    top = 540 - spacing * (len(lines) - 1) / 2
    for frame in range(frames(5.0 + 0.6 * len(lines))):
        t = frame / FPS
        canvas = Canvas()
        fade_text(canvas, (MARGIN + 160, top - 120), "What this showed", 52, appear(t, 0.1, 0.7), "bold",
                  anchor="lm")
        for index, (line, colour) in enumerate(lines):
            amount = appear(t, 0.6 + 0.6 * index, 0.7)
            y = top + spacing * index
            if amount > 0:
                canvas.circle((MARGIN + 180, y), 18, fill=mix(background_at(y), colour, amount))
                canvas.line([(MARGIN + 171, y + 1), (MARGIN + 178, y + 8), (MARGIN + 191, y - 7)],
                            mix(background_at(y), DARK_TEXT, amount), 4)
            fade_text(canvas, (MARGIN + 220, y), line, 30, amount, "semibold", anchor="lm", rise=0)
        fade_text(canvas, (WIDTH / 2, 960), story.credit, 22, appear(t, 2.6, 0.8), fill=TEXT_3, anchor="mm")
        yield canvas


SEGMENTS = [
    ("01_title", segment_title),
    ("02_a_learns", segment_a_learns),
    ("03_b_learns", segment_b_learns),
    ("04_b_acts", segment_fork),
    ("05_b_training", segment_training),
    ("06_results", segment_results),
    ("07_end", segment_end),
]
