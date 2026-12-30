"""Plot prequential MAGIC performance and drift-comparison statistics."""

import argparse
import pickle
from functools import wraps
from importlib.util import find_spec
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator, StrMethodFormatter


COLORS = {
    # Match the vector architecture in paper/magic_net_ensemble_architecture.svg.
    "Ignore": "#d9a400",
    "PiggyMask": "#5555ff",
    "PiggyMask_last": "#7b2cbf",
    "HeadOnly": "#0072b2",
    "Expand": "#338000",
}
NAMES = {"PiggyMask": "Mask-Rand", "PiggyMask_last": "Mask-Last"}
INITIAL_COLOR = "#777777"
MASK_COLORS = {"weight_ih": "#0072b2", "weight_hh": "#cc79a7"}
ENSEMBLE_COLOR = "#56b4e9"
ENSEMBLE_ALPHA = 0.10
ABSTRACT_BODY_FONT = 8.5
ABSTRACT_HEADING_FONT = 9.5


def paper_style(*, use_tex=True, graphical_abstract=False):
    """SciencePlots science+ieee context, also for displaying/saving figures."""
    # Read the installed SciencePlots styles directly. SciencePlots 2.1.1
    # registers them through matplotlib.style.core, which is not exposed
    # by recent Matplotlib versions.
    spec = find_spec("scienceplots")
    if spec is None or spec.origin is None:
        raise ImportError("Paper plots require SciencePlots: pip install SciencePlots")
    styles = Path(spec.origin).parent / "styles"
    font_size = ABSTRACT_BODY_FONT if graphical_abstract else 7
    tick_size = 7 if graphical_abstract else 5
    settings = {
        "font.size": font_size,
        "axes.labelsize": font_size,
        "legend.fontsize": font_size,
        "xtick.labelsize": tick_size,
        "ytick.labelsize": tick_size,
        "axes.titlesize": font_size,
        "axes.labelpad": 2.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "ytick.right": False,
        "ytick.labelright": False,
        "text.usetex": use_tex,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    if graphical_abstract:
        # Match the physical width of the independently exported architecture.
        # A tight crop would rescale its fonts when the PDFs are combined.
        settings["savefig.bbox"] = None
    if not use_tex:
        settings.update({"font.serif": ["Times", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix"})
    return plt.style.context([styles / "science.mplstyle", styles / "journals/ieee.mplstyle", settings])


def _paper_style(function):
    """Apply SciencePlots locally without changing the caller's global style."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        if not kwargs.get("paper", False):
            return function(*args, **kwargs)
        with paper_style(use_tex=kwargs.get("paper_tex", True),
                         graphical_abstract=kwargs.get("graphical_abstract", False)):
            return function(*args, **kwargs)
    return wrapped


def _load(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def _comparison_intervals(choices, histories, detections, batch_size, delay):
    decisions = [choice for choice in choices if "final_perf" in choice]
    if len(decisions) != len(histories):
        raise ValueError(
            "Confronti aperti o log incompleti. Specificare ensemble_intervals "
            "con una coppia (detection, decisione) per ciascun confronto. "
            "Usare None come decisione per un confronto ancora aperto."
        )
    intervals = []
    previous_end = -1
    for choice, history in zip(decisions, histories):
        start = choice["data_point_counter"] + delay
        if start not in detections or start <= previous_end:
            raise ValueError(
                "Impossibile allineare i contatori alle detection. Controllare "
                "batch_size, delay e iteration. Per decisioni forzate usare "
                "ensemble_intervals con i timestamp effettivi."
            )
        end = start + len(history) * batch_size - 1
        intervals.append((start, end))
        previous_end = end
    return intervals


def _trim_between_events(
    ax, intervals, events, batch_size, context_batches, stream_length, *,
    paper=False, shared_axes=None,
):
    """Compress gaps while preserving the original data-point coordinates."""
    context = context_batches * batch_size
    gaps = []
    first_event = events[0] if events else stream_length
    if first_event > 2 * context:
        gaps.append((max(0, context - 1), first_event - context))
    for _, decision in intervals:
        if decision is None:
            continue
        next_event = next(
            (event for event in events if event > decision), stream_length
        )
        if next_event - decision > 2 * context:
            gaps.append((decision + context, next_event - context))
    if not gaps:
        return

    # Leave a narrow, explicitly marked break with an invertible axis transform.
    widths = [min(batch_size / 2, (end - start) / 2) for start, end in gaps]

    def forward(values):
        values = np.asarray(values, dtype=float)
        result = values.copy()
        for (start, end), width in zip(gaps, widths):
            result -= np.clip(values - start, 0, end - start) * (
                1 - width / (end - start)
            )
        return result

    starts = [float(forward(start)) for start, _ in gaps]

    def inverse(values):
        values = np.asarray(values, dtype=float)
        result = values.copy()
        for (start, end), width, compressed_start in zip(gaps, widths, starts):
            result += np.clip(values - compressed_start, 0, width) * (
                (end - start) / width - 1
            )
        return result

    for line in ax.lines:
        x = np.asarray(line.get_xdata(orig=False))
        y = np.asarray(line.get_ydata(orig=False), dtype=float).copy()
        for start, end in gaps:
            y[(x > start) & (x < end)] = np.nan
        line.set_ydata(y)

    limits = ax.get_xlim()
    if ax.get_autoscalex_on():
        projected = forward(ax.dataLim.intervalx)
        margin = ax.margins()[0] * (projected[1] - projected[0])
        limits = inverse(projected + [-margin, margin])
    ax.set_xscale("function", functions=(forward, inverse))
    ax.set_xlim(*limits)
    ticks = MaxNLocator(nbins=12).tick_values(*forward(limits))
    ticks = np.unique(np.rint(inverse(ticks)))
    ticks = [
        tick for tick in ticks
        if limits[0] <= tick <= limits[1]
        and not any(start < tick < end for start, end in gaps)
    ]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}" if paper else "{x:,.0f}"))
    if paper:
        ax.xaxis.set_minor_locator(NullLocator())
    for (start, end), compressed_start, width in zip(gaps, starts, widths):
        center = float(inverse(compressed_start + width / 2))
        if limits[0] <= center <= limits[1]:
            for panel in shared_axes if shared_axes is not None else (ax,):
                panel.text(
                    center, 0 if paper else 0.015, "//",
                    transform=panel.get_xaxis_transform(),
                    ha="center", va="center", fontsize=8 if paper else 13,
                    clip_on=False, zorder=10,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.1},
                )
    return gaps


def _draw_mask_violin(ax, position, masks, width, *, paper=False):
    """Split violin: input-hidden on the left, hidden-hidden on the right."""
    for key, color, side in (
        ("weight_ih", MASK_COLORS["weight_ih"], -1),
        ("weight_hh", MASK_COLORS["weight_hh"], 1),
    ):
        values = np.asarray(masks[key], dtype=float).ravel()
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        if np.all(values == values[0]):
            # A constant/binary mask can have no density to estimate.
            ax.hlines(values[0], min(position, position + side * width / 2),
                      max(position, position + side * width / 2),
                      color=color, linewidth=2)
            continue
        violin = ax.violinplot(
            values, positions=[position], widths=width, showextrema=False,
        )
        body = violin["bodies"][0]
        for path in body.get_paths():
            vertices = path.vertices
            vertices[:, 0] = (
                np.minimum(vertices[:, 0], position) if side < 0
                else np.maximum(vertices[:, 0], position)
            )
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.65)
        if paper:
            body.set_linewidth(0.5)
            # A short median line provides a comparable location statistic.
            ax.hlines(np.median(values), min(position, position + side * width / 5),
                      max(position, position + side * width / 5),
                      color=color, linewidth=0.8, zorder=4)


def _decision_states(checkpoints, ends, intervals, decisions):
    """Recover committed model state at each decision from concept-end snapshots.

    In the supervised setting each concept has one selection. If several
    selections occur within a concept, only the last one's pool is observable;
    leave earlier pool counts unknown instead of reporting future counts.
    """
    completed = [(end, decisions[i]) for i, (_, end) in enumerate(intervals)
                 if end is not None]
    pools = {}
    previous = 0
    for i, (end, checkpoint) in enumerate(zip(ends, checkpoints)):
        last_point = end if i == len(ends) - 1 else end - 1
        manager = checkpoint.manager
        selected = [point for point, _ in completed if previous <= point <= last_point]
        if selected and not manager.in_expansion:
            heads = getattr(manager, "historical_heads", None)
            pools[selected[-1]] = (
                len(heads) if heads is not None else None,
                len(manager.forgotten_models),
            )
        previous = last_point + 1

    initial = checkpoints[0].manager
    size = initial.model.hidden_size
    states = []
    for point, decision in completed:
        winner = decision["choice"]
        size = decision.get("chosen_hidden_size", size + initial.hidden_mult
                            if winner == "Expand" else size)
        heads, backbones = pools.get(point, (None, None))
        states.append((point, winner, size, heads, backbones))
    return states


def _pack_box_centers(anchors, widths, axis_width, gap=1.5):
    """Try a single row, balancing the shifts needed for adjacent boxes."""
    anchors = np.asarray(anchors, dtype=float)
    widths = np.asarray(widths, dtype=float)
    if not len(widths) or widths.sum() + gap * (len(widths) - 1) > axis_width:
        return None
    distances = (widths[:-1] + widths[1:]) / 2 + gap
    centers = np.clip(anchors, widths / 2, axis_width - widths / 2)
    rightward = centers.copy()
    for i, distance in enumerate(distances, 1):
        rightward[i] = max(rightward[i], rightward[i - 1] + distance)
    rightward[-1] = min(rightward[-1], axis_width - widths[-1] / 2)
    for i in range(len(distances) - 1, -1, -1):
        rightward[i] = min(rightward[i], rightward[i + 1] - distances[i])
    leftward = centers.copy()
    for i in range(len(distances) - 1, -1, -1):
        leftward[i] = min(leftward[i], leftward[i + 1] - distances[i])
    leftward[0] = max(leftward[0], widths[0] / 2)
    for i, distance in enumerate(distances, 1):
        leftward[i] = max(leftward[i], leftward[i - 1] + distance)
    packed = (rightward + leftward) / 2
    # A distant box is harder to associate with its selection. Prefer
    # staggered rows to moving it by more than half of its own width.
    return packed if np.all(np.abs(packed - anchors) <= widths / 2) else None


def _draw_decision_boxes(ax, states, *, paper=False):
    """Place compact two-column snapshots below the performance panel.

    Use display-space widths to keep the boxes apart even on compressed axes.
    When decisions are close, use a second row and keep the connector anchored
    to the true decision coordinate. Return the required height in points.
    """
    fig = ax.figure
    renderer = RendererAgg(int(fig.bbox.width), int(fig.bbox.height), fig.dpi)
    px_per_pt = fig.dpi / 72
    fontsize = ax.title.get_fontsize() if paper else 8
    boxpad = 0.15 if paper else 0.25
    padding = boxpad * fontsize
    boxgap = 1.0 if paper else 1.5
    labels = ("Hidden size", "Pooled heads", "Pooled backbones")
    left, right = ax.get_xlim()
    axis_width = ax.bbox.width / px_per_pt
    items = []
    for point, winner, *values in sorted(states, key=lambda state: state[0]):
        if not left <= point <= right:
            continue
        textprops = {"size": fontsize}
        cols = [
            VPacker(children=[TextArea(t, textprops=textprops) for t in items],
                    align=align, pad=0, sep=0.25)
            for items, align in ((labels, "left"),
                                 ([str(v) if v is not None else "--" for v in values], "right"))
        ]
        content = HPacker(children=cols, align="top", pad=0, sep=0.8 if paper else 1.6)
        content.set_figure(fig)
        bounds = content.get_bbox(renderer)
        width = bounds.width / px_per_pt + 2 * padding
        height = bounds.height / px_per_pt + 2 * padding
        anchor = (ax.get_xaxis_transform().transform((point, 0))[0] - ax.bbox.x0) / px_per_pt
        items.append((point, winner, content, width, height, anchor))
    packed = _pack_box_centers([item[-1] for item in items],
                               [item[3] for item in items], axis_width, gap=boxgap)
    lanes = []
    layout = []
    for i, (point, winner, content, width, height, anchor) in enumerate(items):
        # The initial-state box belongs at the beginning of the stream. It
        # may extend into the otherwise unused left margin, provided it
        # remains inside the figure. This also leaves room for the first
        # decision without creating an unnecessary extra row of boxes.
        left_margin = max(0, ax.bbox.x0 / px_per_pt - 2) if winner is None else 0
        left_bound = width / 2 - min(left_margin, width / 2)
        center = packed[i] if packed is not None else np.clip(
            anchor, left_bound, max(left_bound, axis_width - width / 2))
        start, end = center - width / 2, center + width / 2
        if packed is not None:
            lane = 0
            lanes = [end]
        else:
            for lane, occupied_until in enumerate(lanes):
                if start >= occupied_until + boxgap:
                    lanes[lane] = end
                    break
            else:
                lane = len(lanes)
                lanes.append(end)
        layout.append((point, winner, content, center - anchor, lane, width, height))
    row_height = max((item[-1] for item in layout), default=0) + 2.5
    for point, winner, content, shift, lane, width, _ in layout:
        color = INITIAL_COLOR if winner is None else COLORS.get(winner, "red")
        # Connect to the part of the upper edge nearest the actual selection,
        # rather than drawing a slanted connector to the center of the box.
        relx = np.clip(0.5 - shift / (width - 2 * padding), 0, 1)
        box = AnnotationBbox(
            content, (point, 0), xycoords=ax.get_xaxis_transform(),
            xybox=(shift, -3 - padding - lane * row_height), boxcoords="offset points",
            box_alignment=(0.5, 1), annotation_clip=False, fontsize=fontsize,
            bboxprops={"boxstyle": f"square,pad={boxpad}", "facecolor": "white",
                       "edgecolor": color, "linewidth": 0.6},
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6,
                        "shrinkA": 0, "shrinkB": 0, "relpos": (relx, 1)},
            zorder=6,
        )
        box.set_gid("decision-state")
        ax.add_artist(box)
    return 3 + len(lanes) * row_height


def _plot_model_details(
    mask_ax, directory, key, iteration, suffix, task_drifts, stream_length,
    intervals, decisions, batch_size, *, paper=False, xlim=None,
    max_violin_width=None,
):
    """Plot concept-end frozen masks and return initial/committed snapshots."""
    checkpoint_path = directory / f"checkpoints{suffix}_it{iteration}.pkl"
    if not checkpoint_path.exists():
        raise ValueError(f"{checkpoint_path} assente: serve WRITE_CHECKPOINTS=True")
    checkpoints = _load(checkpoint_path)[key]
    ends = [*task_drifts, stream_length - 1]
    if len(checkpoints) != len(ends):
        raise ValueError(
            "Numero di checkpoint diverso dal numero di fine-concetto. "
            "Se la campagna è in esecuzione, attendere il checkpoint finale."
        )
    if not checkpoints:
        raise ValueError("Nessun checkpoint disponibile")
    initial_manager = checkpoints[0].manager
    states = _decision_states(checkpoints, ends, intervals, decisions)
    # A supervised drift checkpoint at the end of concept 0 still contains
    # the original network and its empty pool. With earlier unsupervised
    # detections this checkpoint may already have adapted, so do not claim
    # it represents the initial model in that case.
    if not initial_manager.in_expansion and all(start >= ends[0] for start, _ in intervals):
        states.insert(0, (0, None, initial_manager.model.hidden_size,
                          len(getattr(initial_manager, "historical_heads", {})),
                          len(initial_manager.forgotten_models)))

    # Only concept-end checkpoints provide the displayed distributions.
    # Shift the entire glyph left of its checkpoint boundary; this is a
    # graphical offset, not a change to the timestamp of the measurement.
    span = xlim[1] - xlim[0] if xlim is not None else stream_length
    width = 0.026 * span if paper else 5 * batch_size
    if max_violin_width is not None:
        width = min(width, max_violin_width)
    for start, end, checkpoint in zip([0, *task_drifts], ends, checkpoints):
        manager = checkpoint.manager
        if manager.in_expansion or end <= start:
            continue
        frozen = manager.mask_list[manager.curr_task_idx]
        masks = manager.model.get_frozen_piggymasks(frozen)
        glyph_width = min(width, 0.75 * (end - start))
        position = end - 0.6 * glyph_width
        _draw_mask_violin(mask_ax, position, masks, glyph_width, paper=paper)
    mask_ax.set_ylabel("Mask value" if paper else "Maschere effettive")
    if initial_manager.threshold_fn == "sigmoid":
        mask_ax.set_ylim(-0.02, 1.02)
        if paper:
            mask_ax.yaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
    mask_ax.legend(
        handles=[
            Patch(facecolor=MASK_COLORS["weight_ih"], alpha=0.65, label="Input-hidden"),
            Patch(facecolor=MASK_COLORS["weight_hh"], alpha=0.65, label="Hidden-hidden"),
        ],
        loc="lower right" if paper else "best",
        bbox_to_anchor=(1, 1.01) if paper else None,
        frameon=False, ncol=2, borderaxespad=0 if paper else 0.5,
    )
    if paper and initial_manager.threshold_fn != "sigmoid":
        mask_ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if paper:
        mask_ax.grid(False)
    else:
        mask_ax.grid(alpha=0.2)
    return states


def _plot_magic_performance(ax, task, boundaries, intervals, decisions, batch_size,
                            period, *, paper=False):
    """Show initial MAGIC, then only the committed model outside comparisons."""
    # The per-candidate histories are drawn separately during comparisons.
    # The chosen model is used from the next point after the decision;
    # a suppressed drift does not change the committed model.
    in_ensemble = object()
    transitions = {0: None}
    for i, (start, end) in enumerate(intervals):
        transitions[start] = in_ensemble
        if end is not None and i < len(decisions):
            transitions[end + 1] = decisions[i]["choice"]
    events = sorted(transitions)
    labeled = False
    for left, right in zip(boundaries, boundaries[1:]):
        samples = np.arange(left, right) if not paper else np.unique(np.r_[
            left, np.arange(left + batch_size - 1, right, batch_size), right - 1
        ])
        cuts = [left, *(event for event in events if left < event < right), right]
        for start, stop in zip(cuts, cuts[1:]):
            winner = transitions[max(event for event in events if event <= start)]
            if winner is in_ensemble:
                continue
            # Do not draw the overall MAGIC trajectory during the comparison
            # or link its unseen last score to the chosen candidate's curve.
            points = np.unique(np.r_[
                start, samples[(samples >= start) & (samples < stop)], stop - 1,
            ])
            line, = ax.plot(
                points, task[points], color=COLORS.get(winner, INITIAL_COLOR),
                linestyle="-", linewidth=1.0 if paper else 1.1,
                alpha=0.85 if winner is None else 1.0,
                label=f"MAGIC {period} (reset al drift supervisionato)"
                if not paper and winner is None and not labeled else "_nolegend_",
            )
            line.set_gid("magic-performance")
            if winner is None:
                labeled = True


@_paper_style
def plot_magic_ensemble(
    directory,
    model="MAGIC_Net_gru",
    *,
    mode="cumulative",
    batch_size=128,
    delay=0,
    iteration=-1,
    suffix="",
    rolling_window=None,
    ensemble_intervals=None,
    trim_between_events=False,
    context_batches=5,
    xlim=None,
    ax=None,
    show_details=False,
    paper=False,
    paper_tex=True,
    graphical_abstract=False,
    abstract_title=None,
    figsize=None,
):
    """Return (figure, axes) from the pickle files written by EvaluatePrequential.

    mode selects task cumulative Kappa or rolling Kappa.
    Ensemble rolling Kappa uses the logged 10-minibatch window, or cumulative
    scores when the requested rolling window covers the entire comparison
    (e.g. 50 minibatches for 50-minibatch supervised comparisons).
    x coordinates are zero-based stream indices, including label delay.

    Legacy ensemble logs support cumulative mode only. Explicit intervals can
    handle forced decisions and pending comparisons, whose exact timestamps
    cannot be recovered from the old counters. Samples remain spaced one batch
    apart from the detection. A pending interval ends with None.

    choices/ensemble files contain the latest written iteration only.
    trim_between_events omits the middle of each decision-to-next-event gap,
    retaining context_batches minibatches at each end. Both supervised drifts
    and detections count as events. The initial concept is trimmed at both ends
    in the same way. The final decision-to-end interval is also trimmed.
    Short gaps and ongoing ensemble comparisons are kept.
    Axis labels retain original indices and // marks each cut.
    In single-panel legacy mode the y-axis starts at 0.3 and ends at the
    visible curve maximum (0.31 if all visible values are below 0.3).
    show_details adds a shared-x panel for masks on frozen recurrent connections
    at concept end, and decision boxes for committed hidden size, pooled heads
    (excluding the active head), and archived backbones. It requires concept
    checkpoints, but does not require the optional selection snapshots.
    With supervised drift, the pool counts are recovered at selection time.
    During comparisons, only candidate scores are displayed. After each
    selection, the observed MAGIC score uses the winner's color.
    With show_details=True the return value contains an array of two axes.
    paper=True uses SciencePlots science+ieee, English labels, batch-end
    performance samples, data-point x coordinates, and compact paper sizing.
    graphical_abstract=True (with paper=True) uses larger fonts and a compact
    figure for combination with the architecture diagram. It also explains the two
    mask initializations and adds a heading (overridable via abstract_title).
    Set paper_tex=False to render with mathtext instead of LaTeX.
    figsize overrides the default figure size (in inches).
    """
    if mode not in ("cumulative", "rolling"):
        raise ValueError("mode must be 'cumulative' or 'rolling'")
    if graphical_abstract and not paper:
        raise ValueError("graphical_abstract requires paper=True")
    if batch_size <= 0 or delay < 0:
        raise ValueError("batch_size must be positive and delay nonnegative")
    if not isinstance(context_batches, int) or context_batches < 0:
        raise ValueError("context_batches must be a nonnegative integer")
    if paper and show_details and trim_between_events and not context_batches:
        raise ValueError("Paper violins require positive context_batches when trimming")
    directory = Path(directory)
    performance = _load(directory / f"performance{suffix}.pkl")
    key = model if model.endswith("_anytime") else model + "_anytime"
    if key not in performance:
        raise ValueError(f"Modello assente: {key}. Disponibili: {list(performance)}")
    data = performance[key]
    iterations = len(data["task"]["kappa"])
    if not -iterations <= iteration < iterations:
        raise ValueError(f"Iteration fuori intervallo: {iteration}")
    iteration %= iterations
    if iteration != iterations - 1:
        raise ValueError(
            "choices ed ensemble_perf salvano solo l'ultima iterazione. "
            "Usare i file archiviati della stessa iterazione."
        )
    name = model.replace("_anytime", "").lower()
    choices = _load(directory / f"choices_{name}{suffix}.pkl")
    histories = _load(directory / f"ensemble_perf_{name}{suffix}.pkl")
    detections = _load(directory / f"drifts{suffix}.pkl")[iteration]
    task_drifts = data["drifts"][iteration]
    if mode == "rolling":
        expected_window = 10 * batch_size
        rolling_window = expected_window if rolling_window is None else rolling_window
        if rolling_window != expected_window and (
            rolling_window <= 0 or rolling_window % batch_size != 0
            or any(len(history) * batch_size > rolling_window for history in histories)
        ):
            raise ValueError(
                f"Rolling ensemble disponibile per {expected_window} punti "
                "o per una finestra che copre ogni confronto completo."
            )
        period = f"rolling_{rolling_window}"
    else:
        period = "task"
    if period not in data:
        raise ValueError(f"Periodo {period} assente. Disponibili: {list(data)}")
    task = np.asarray(data[period]["kappa"][iteration], dtype=float)

    if ensemble_intervals is None:
        ensemble_intervals = _comparison_intervals(
            choices, histories, detections, batch_size, delay
        )
    if len(ensemble_intervals) != len(histories):
        raise ValueError("Serve un intervallo per ciascun confronto in ensemble_perf")
    decisions = [choice for choice in choices if "final_perf" in choice]
    if len(decisions) > len(histories):
        raise ValueError("choices ed ensemble_perf contengono confronti diversi")
    if show_details:
        if ax is not None:
            raise ValueError("show_details crea due assi condivisi; omettere ax")
        default_size = ((13.5 / 2.54, 9.0 / 2.54) if graphical_abstract
                        else (7.2, 4.8) if paper else (16, 10))
        fig, axes = plt.subplots(
            2, 1, sharex=True, figsize=figsize or default_size,
            gridspec_kw={"height_ratios": [2.4, 1.0] if graphical_abstract else [2.4, 1.5]},
        )
        ax = axes[0]
    elif ax is None:
        _, ax = plt.subplots(figsize=figsize or ((7.2, 2.8) if paper else (16, 6)))
    boundaries = sorted({0, len(task), *task_drifts})
    _plot_magic_performance(ax, task, boundaries, ensemble_intervals, decisions,
                            batch_size, period, paper=paper)

    for i, (history, interval) in enumerate(zip(histories, ensemble_intervals)):
        start, end = interval
        decision = decisions[i] if i < len(decisions) else None
        if end is not None and decision is None:
            raise ValueError("Manca la scelta per un intervallo concluso")
        if end is None and decision is not None:
            raise ValueError("L'intervallo aperto corrisponde a una scelta già conclusa")
        points = start + (np.arange(len(history)) + 1) * batch_size - 1
        if end is not None and len(points) and points[-1] > end:
            raise ValueError("Un campione ensemble cade dopo la decisione specificata")
        values = []
        for point in history:
            if "cumulative" in point:
                if mode == "rolling" and rolling_window == 10 * batch_size:
                    values.append(point.get("rolling_10mb", point.get("rolling", {})))
                else:
                    values.append(point["cumulative"])
            elif mode == "cumulative" or rolling_window != 10 * batch_size:
                values.append(point)
            else:
                raise ValueError("Il log legacy contiene solo Kappa cumulative")
        if history and not any(values):
            raise ValueError(f"Statistiche {mode} assenti per il confronto {i}")
        candidates = sorted({name for point in values for name in point})
        for candidate in candidates:
            ax.plot(
                points, [point.get(candidate, np.nan) for point in values],
                color=COLORS.get(candidate), marker=None if paper else ".", markersize=4,
                linestyle="-", linewidth=1.0 if paper else 1.5, label=NAMES.get(candidate, candidate),
            )
        phase_end = end if end is not None else len(task) - 1
        ax.axvspan(start, phase_end, color=ENSEMBLE_COLOR if paper else "steelblue",
                   alpha=ENSEMBLE_ALPHA if paper else 0.055, linewidth=0)
        if decision is not None:
            winner = decision["choice"]
            ax.axvline(
                end, color=COLORS.get(winner, "red"), linewidth=0.9 if paper else 2,
                label="_nolegend_",
            )
            if paper and len(points) and winner in values[-1]:
                ax.scatter(points[-1], values[-1][winner], s=12,
                           color=COLORS.get(winner, "red"), zorder=5)
        if not show_details and len(points) >= 30:
            ax.axvline(
                points[29], color="black", linestyle="-.", linewidth=1.2,
                zorder=3, label="30 minibatch di ensemble",
            )
    for position in task_drifts:
        ax.axvline(
            position, color="black", linestyle="--", linewidth=1,
            label="Drift" if paper else "Drift supervisionato",
        )
    for position in detections:
        if show_details and position in task_drifts:
            continue
        ax.axvline(
            position, color="#56b4e9", linestyle=":", linewidth=1.5,
            label="Detection",
        )
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if paper:
        unique["Ensemble phase"] = Patch(facecolor=ENSEMBLE_COLOR, alpha=ENSEMBLE_ALPHA)
        ordered = [label for label in ("Ignore", "Mask-Rand", "Mask-Last", "Expand", "HeadOnly")
                   if label in unique]
        events = [label for label in unique if label not in ordered]
        single_legend_row = len(unique) <= 6
        if graphical_abstract:
            # One strategy/event legend below the experimental heading. Only
            # this legend explains the two mask initializations; the SVG key
            # describes the parameter and mask states instead.
            entries = ordered + events
            ncol = min(3, len(entries))
            legend_rows = int(np.ceil(len(entries) / ncol))
            labels = [label for col in range(ncol) for label in entries[col::ncol]]
            display_labels = {
                "Mask-Rand": "Mask-Rand: random mask init.",
                "Mask-Last": "Mask-Last: init. from previous masks",
            }
            fig_height_pt = ax.figure.get_figheight() * 72
            legend_y = 1 - (ABSTRACT_HEADING_FONT + 7) / fig_height_pt
            ax.figure.suptitle(abstract_title or "Online adaptation across concepts",
                               x=0.52, y=0.985, fontsize=ABSTRACT_HEADING_FONT,
                               fontweight="normal", va="top")
        elif single_legend_row:
            labels = ordered + events
            ncol = len(labels)
        else:
            # Matplotlib fills legend columns first. Interleave events to
            # keep them on a separate row when more strategies are present.
            ncol = max(len(ordered), len(events))
            labels = [label for i in range(ncol) for label in (
                ordered[i] if i < len(ordered) else None,
                events[i] if i < len(events) else None,
            ) if label is not None]
        ax.figure.legend(
            [unique[label] for label in labels],
            [display_labels.get(label, label) for label in labels] if graphical_abstract else labels,
            loc="upper center", bbox_to_anchor=(0.52, legend_y if graphical_abstract else 0.995),
            ncol=ncol, frameon=False, columnspacing=1.1,
            handlelength=1.6, handletextpad=0.45, borderaxespad=0.2,
        )
    else:
        ax.legend(
            unique.values(), unique.keys(),
            loc="lower center" if show_details else "upper center",
            bbox_to_anchor=(0.5, 1.02 if show_details else -0.16),
            ncol=min(5, len(unique)), frameon=False,
        )
    ax.set(
        xlabel="N. of data points" if paper else "Data point (indice da 0)",
        ylabel="Cohen's Kappa" if paper else "Kappa",
        title=f"{model} — {mode} — iterazione {iteration}",
    )
    if show_details:
        ax.set(xlabel="", title="")
        if not paper:
            fig.suptitle(f"{model} — {mode} — iterazione {iteration}")
        states = _plot_model_details(
            axes[1], directory, key, iteration, suffix, task_drifts,
            len(task), ensemble_intervals, decisions, batch_size, paper=paper, xlim=xlim,
            max_violin_width=(0.85 * context_batches * batch_size
                              if paper and trim_between_events else None),
        )
        if graphical_abstract:
            axes[1].set_title("Mask distributions on frozen weights", loc="left",
                              fontsize=ABSTRACT_HEADING_FONT, pad=3)
        for detail_ax in axes[1:]:
            for position in task_drifts:
                detail_ax.axvline(position, color="black", linestyle="--", linewidth=1)
            for position in detections:
                if position not in task_drifts:
                    detail_ax.axvline(position, color="#56b4e9", linestyle=":", linewidth=1.5)
            for i, (start, end) in enumerate(ensemble_intervals):
                detail_ax.axvspan(start, end if end is not None else len(task) - 1,
                                  color=ENSEMBLE_COLOR if paper else "steelblue",
                                  alpha=ENSEMBLE_ALPHA if paper else 0.055, linewidth=0)
                if end is not None:
                    detail_ax.axvline(end, color=COLORS.get(decisions[i]["choice"], "red"),
                                      linewidth=0.9 if paper else 1.5)
        axes[-1].set_xlabel("N. of data points" if paper else "Data point (indice da 0)")
    if xlim is not None:
        ax.set_xlim(*xlim)
    elif paper and len(task) > 1:
        # Match the paper's axes: no empty padding before/after the stream.
        ax.set_xlim(0, len(task) - 1)
    gaps = None
    if trim_between_events:
        gaps = _trim_between_events(
            ax, ensemble_intervals, sorted(set(task_drifts) | set(detections)),
            batch_size, context_batches, len(task), paper=paper,
            shared_axes=axes if show_details else None,
        )
    if paper and not gaps:
        xmin, xmax = ax.get_xlim()
        ticks = MaxNLocator(nbins=8, integer=True).tick_values(xmin, xmax)
        ax.xaxis.set_major_locator(FixedLocator(
            [t for t in ticks if max(0, xmin) <= t <= min(xmax, len(task) - 1)]
        ))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        ax.xaxis.set_minor_locator(NullLocator())
    left, right = ax.get_xlim()
    visible_max = 0.3
    visible_min = 0.0
    for line in ax.lines:
        if line.get_transform() is not ax.transData:
            continue  # Vertical event markers use axes coordinates for y.
        x = np.asarray(line.get_xdata(orig=False))
        y = np.asarray(line.get_ydata(orig=False))
        visible = np.isfinite(y) & (x >= left) & (x <= right)
        if visible.any():
            visible_max = max(visible_max, float(y[visible].max()))
            visible_min = min(visible_min, float(y[visible].min()))
        # Include visible portions of segments crossing an x-limit.
        for boundary in (left, right):
            i = np.searchsorted(x, boundary)
            if 0 < i < len(x) and np.isfinite(y[i - 1 : i + 1]).all():
                value = np.interp(boundary, x[i - 1 : i + 1], y[i - 1 : i + 1])
                visible_max = max(visible_max, float(value))
                visible_min = min(visible_min, float(value))
    if show_details:
        # Show the post-drift warm-up as well, including negative Kappa.
        if paper:
            lower = max(-1, np.floor(2 * visible_min) / 2)
            ax.set_ylim(lower, 1.02)
            ax.yaxis.set_major_locator(FixedLocator(np.arange(lower, 1.01, 0.5)))
        else:
            ax.set_ylim(min(0, ax.get_ylim()[0]), 1.02)
    else:
        ax.set_ylim(0.3, visible_max if visible_max > 0.3 else 0.31)
    if paper:
        ax.grid(False)
    else:
        ax.grid(alpha=0.2)
    if paper:
        if show_details:
            top = 0.91 if single_legend_row else 0.865
            if graphical_abstract:
                top = legend_y - (legend_rows * 1.35 + 2.1) * ABSTRACT_BODY_FONT / fig_height_pt
            fig.subplots_adjust(left=0.095 if graphical_abstract else 0.087, right=0.98,
                                top=top, bottom=0.095)
            fig.align_ylabels(axes)
            # Concept labels, without changing event coordinates.
            projected = ax.xaxis.get_transform()
            lo, hi = ax.get_xlim()
            plo, phi = projected.transform([lo, hi])
            for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
                left, right = max(lo, start), min(hi, end)
                if right <= left:
                    continue
                pleft, pright = projected.transform([left, right])
                if pright - pleft >= (phi - plo) * 0.065:
                    center = projected.inverted().transform([(pleft + pright) / 2])[0]
                    ax.text(center, 1.035, f"Concept {i}", transform=ax.get_xaxis_transform(),
                            ha="center", va="bottom", fontsize=ax.title.get_fontsize())
        else:
            ax.set_title("")
            ax.figure.subplots_adjust(left=0.11, right=0.985, top=0.80, bottom=0.18)
    else:
        ax.figure.tight_layout(rect=(0, 0, 1, 0.96) if show_details else None)
    if show_details:
        # Reserve a band for the boxes and the mask legend, without adding an
        # axis or changing the shared data-point scale. Keep numeric x labels.
        for panel in axes:
            panel.tick_params(axis="x", which="both", bottom=False, top=False)
        boxes_height = _draw_decision_boxes(ax, states, paper=paper)
        available = fig.get_figheight() * 72 * (fig.subplotpars.top - fig.subplotpars.bottom)
        detail_gap = 17 if graphical_abstract else 15 if paper else 22
        gap = min((boxes_height + detail_gap) / available, 0.65)
        fig.subplots_adjust(hspace=2 * gap / (1 - gap))
    elif paper:
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
    return ax.figure, axes if show_details else ax


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--model", default="MAGIC_Net_gru")
    parser.add_argument("--mode", choices=["cumulative", "rolling"], default="cumulative")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument("--rolling-window", type=int, help="Finestra in data point")
    parser.add_argument("--show-details", action="store_true")
    parser.add_argument("--paper", action="store_true", help="SciencePlots style")
    parser.add_argument("--graphical-abstract", action="store_true",
                        help="Compact graphical-abstract layout and larger fonts (requires --paper)")
    parser.add_argument("--abstract-title", help="Title of the graphical-abstract plot")
    parser.add_argument("--no-tex", action="store_true", help="Use mathtext in paper mode")
    parser.add_argument("--figsize", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--xlim", nargs=2, type=int)
    parser.add_argument("--trim-between-events", action="store_true")
    parser.add_argument("--context-batches", type=int, default=5)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    fig, _ = plot_magic_ensemble(
        args.directory, args.model, mode=args.mode, batch_size=args.batch_size,
        delay=args.delay, iteration=args.iteration, suffix=args.suffix, xlim=args.xlim,
        rolling_window=args.rolling_window, show_details=args.show_details,
        paper=args.paper, paper_tex=not args.no_tex, figsize=args.figsize,
        graphical_abstract=args.graphical_abstract,
        abstract_title=args.abstract_title,
        trim_between_events=args.trim_between_events,
        context_batches=args.context_batches,
    )
    with paper_style(use_tex=not args.no_tex, graphical_abstract=args.graphical_abstract) if args.paper else plt.rc_context():
        if args.save:
            fig.savefig(args.save, dpi=300 if args.paper else 180,
                        bbox_inches=None if args.graphical_abstract else "tight")
        plt.show()
