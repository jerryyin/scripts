#!/usr/bin/env python3
"""Plot and tabulate InferenceX AgentX points as throughput per GPU against interactivity.

    agentx_frontier.py --point SERIES=RESULT.json [--point ...] [--published TABLE.json]
                       [--x intvty|e2e_norm_intvty] [--min-conc N] [--max-conc N]
                       [--title TEXT] [--out PNG] [--csv CSV]

--point: one InferenceX AgentX result (the `agentic-c<N>.json` that `python3 -m infx.bench agentic`
writes, scored by `process_agentic_result`), in the series SERIES ("tokenspeed", "vllm",
"tokenspeed ep8", ...). A glob is expanded. --published: a `table.json` of the dashboard rows
(the reference_table.py reader's output: rows with engine, gpus, conc, tput_per_gpu,
intvty_p90, date); each engine's published frontier per GPU count is drawn in its colour with hollow markers (dashed for its smallest GPU count, dotted with squares for larger ones) and listed in the CSV; --best-of LABEL draws all of them as one frontier instead, each point labelled with its engine and layout.

Y is total (input plus output) tokens/s per GPU, linear by default (--y-max, --y-step; --y-scale log); X is P90 interactivity,
1 / P90 inter-token latency (`--x intvty`, the dashboard's default) or the P90
end-to-end-normalized interactivity (`--x e2e_norm_intvty`). Each series' Pareto frontier is
drawn as a line (walking from high to low interactivity, a point joins when it raises
throughput); points off it are drawn faded. Labels read `c<conc> <layout>`, the layout from the
result: tp<N>, dp<N> (data-parallel attention) or dep<N> (data-parallel attention with expert
parallelism). The style follows lightseekorg/amd-tracking#40's figure.

Writes the CSV (one row per point and published row) without matplotlib; the PNG needs it.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

ENGINE_COLORS = {"tokenspeed": "tab:red", "vllm": "tab:blue", "sglang": "tab:green", "atom": "tab:purple"}
EXTRA_COLORS = ["tab:orange", "tab:brown", "tab:pink", "tab:olive", "tab:cyan", "tab:gray"]
CSV_FIELDS = ["series", "source", "engine", "layout", "gpus", "conc", "tput_per_gpu", "output_tput_per_gpu",
              "intvty_p90", "e2e_norm_intvty_p90", "ttft_p90_s", "itl_p50_ms", "requests", "date", "file"]


def layout(tp: int, ep: int, dp_attention: bool) -> str:
    if dp_attention and ep > 1:
        return f"dep{ep}"
    if dp_attention:
        return f"dp{tp}"
    return f"tp{tp}"


def truthy(value) -> bool:
    return str(value).lower() in ("1", "true", "yes")


def read_result(series: str, path: Path) -> dict:
    """One InferenceX AgentX result as a CSV row."""
    d = json.loads(path.read_text(encoding="utf-8"))
    m = d["request_metrics"]
    lat, tput = m["latency"], m["throughput"]["per_gpu"]
    tp, ep = int(d.get("tp") or 1), int(d.get("ep") or 1)
    return {
        "series": series, "source": "measured", "engine": d.get("framework", ""),
        "layout": layout(tp, ep, truthy(d.get("dp_attention"))), "gpus": int(d.get("num_gpus") or tp),
        "conc": int(d["conc"]), "tput_per_gpu": tput["total_tput_tps"], "output_tput_per_gpu": tput["output_tput_tps"],
        "intvty_p90": lat["intvty"]["p90"], "e2e_norm_intvty_p90": lat["e2e_norm_intvty"]["p90"],
        "ttft_p90_s": lat["ttft"]["p90"], "itl_p50_ms": lat["itl"]["p50"] * 1000,
        "requests": d.get("num_requests_successful"), "date": "", "file": str(path),
    }


def read_published(path: Path, min_conc: int, max_conc: int) -> list[dict]:
    """Dashboard rows of a reference_table.py table.json, within the concurrency range."""
    rows = []
    for r in json.loads(path.read_text(encoding="utf-8"))["rows"]:
        if not min_conc <= int(r["conc"]) <= max_conc:
            continue
        lay = str(r.get("layout", ""))
        short = "dep" + lay.split("EP")[1].split()[0].split("+")[0] if "EP" in lay and "DPA" in lay else (
            "dp" + str(r["gpus"]) if "DPA" in lay else "tp" + str(r["gpus"]))
        rows.append({
            "series": f"{r['engine']} (InferenceX)", "source": f"InferenceX {r['id']}", "engine": r["engine"],
            "layout": short, "gpus": r["gpus"], "conc": int(r["conc"]), "tput_per_gpu": r["tput_per_gpu"],
            "output_tput_per_gpu": r.get("output_tput_per_gpu"), "intvty_p90": r.get("intvty_p90"),
            "e2e_norm_intvty_p90": r.get("e2e_norm_intvty_p90", ""), "ttft_p90_s": r.get("ttft_p90_s"),
            "itl_p50_ms": r.get("itl_median_ms"), "requests": r.get("requests"), "date": r.get("date", ""), "file": "",
        })
    return rows


def frontier(points: list[dict], x: str) -> list[dict]:
    """Pareto frontier from high to low interactivity: a point joins when it raises throughput."""
    front, best = [], float("-inf")
    for r in sorted(points, key=lambda r: -float(r[x])):
        if float(r["tput_per_gpu"]) > best:
            front.append(r)
            best = float(r["tput_per_gpu"])
    return front


def colors_for(series: list[str]) -> dict[str, str]:
    out, extra = {}, iter(EXTRA_COLORS)
    for s in series:
        out[s] = ENGINE_COLORS.get(s.split()[0].lower()) if s.lower() in ENGINE_COLORS else next(extra, "black")
    return out


DASHBOARD_COLORS = {"tokenspeed": "#ec6a72", "vllm": "#8f1014", "sglang": "#2e8b57", "atom": "#6a3d9a"}


def place_labels(fig, ax, items: list) -> None:
    """Draw (text, (x, y), colour, is_tag) labels one by one, each at the first candidate offset whose box
    overlaps no label already drawn, no data point and stays inside the axes; tags (boxed series names) first."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    taken = []
    points = [ax.transData.transform(xy) for _, xy, _, _ in items]
    inside = ax.get_window_extent(renderer)
    tag_offsets = [(8, 10), (8, -24), (10, 26), (10, -44), (-10, 12), (-10, -26), (14, 46), (14, -64)]
    label_offsets = [(5, 6), (5, -12), (-5, 6), (-5, -12), (8, 18), (8, -24), (-8, 18), (-8, -24)]
    for text, xy, colour, is_tag in items:
        chosen = None
        for dx, dy in tag_offsets if is_tag else label_offsets:
            style = dict(fontsize=8.5, color="white", fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.3", fc=colour, ec="white", lw=1.2)) if is_tag else dict(
                fontsize=7, color=colour)
            a = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha="left" if dx >= 0 else "right",
                            **style)
            box = a.get_window_extent(renderer).expanded(1.05, 1.15)
            clash = (any(box.overlaps(b) for b in taken) or any(box.contains(px, py) for px, py in points)
                     or box.x0 < inside.x0 or box.x1 > inside.x1 or box.y0 < inside.y0 or box.y1 > inside.y1)
            if not clash:
                chosen = box
                break
            a.remove()
        if chosen is None:  # nowhere free: keep the first candidate
            dx, dy = (tag_offsets if is_tag else label_offsets)[0]
            a = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", **style)
            chosen = a.get_window_extent(renderer)
        taken.append(chosen)


def plot_dashboard(series: dict[str, list[dict]], x: str, title: str, out: Path, y_max: float | None,
                   y_step: float | None, x_max: float | None, hardware: str = "MI355X",
                   point_labels: bool = False, colors: dict[str, str] | None = None, legend: bool = False) -> None:
    """The InferenceX dashboard's "Optimal Only" view: one smooth curve per series through its frontier,
    small dots, one boxed name tag per curve, no per-point labels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    fig, ax = plt.subplots(figsize=(10, 5.6))
    seen: dict[str, int] = {}
    colors = colors or {}
    def order(kv):  # per engine, the newest publication first, so it takes the engine's own colour
        words = kv[0].split()
        return (words[0], "".join(chr(255 - ord(ch)) for ch in " ".join(words[1:])))

    tags: list = []
    labels: list = []
    for name, pts in sorted(series.items(), key=order):
        front = sorted(frontier([{**r, "x": float(r[x])} for r in pts], "x"), key=lambda r: r["x"])
        if not front:
            continue
        engine = name.split()[0].lower()
        n = seen.setdefault(engine, 0)
        seen[engine] += 1
        c = colors.get(name) or (DASHBOARD_COLORS.get(engine, "black") if n == 0 else
                                 ["#d4823a", "#b8860b", "#556b2f"][(n - 1) % 3])
        xs = np.array([r["x"] for r in front])
        ys = np.array([float(r["tput_per_gpu"]) for r in front])
        if len(front) >= 3:
            from scipy.interpolate import PchipInterpolator

            grid = np.linspace(xs[0], xs[-1], 200)
            ax.plot(grid, PchipInterpolator(xs, ys)(grid), color=c, lw=1.8)
        elif len(front) == 2:
            ax.plot(xs, ys, color=c, lw=1.8)
        ax.scatter(xs, ys, color=c, s=14, zorder=3)
        if point_labels:
            for r in front:
                labels.append((f"{str(r['layout']).upper()} C={r['conc']}", (r["x"], float(r["tput_per_gpu"])), c, False))
        tag = front[len(front) // 2]
        pretty = {"tokenspeed": "TokenSpeed", "vllm": "vLLM", "sglang": "SGLang", "atom": "ATOM"}
        label = " ".join(pretty.get(w.lower(), w) for w in name.split())
        if legend:
            ax.plot([], [], color=c, lw=1.8, marker="o", markersize=4, label=f"{hardware} ({label})")
        else:
            tags.append((f"{hardware} ({label})", (tag["x"], float(tag["tput_per_gpu"])), c, True))
    ax.set_xlabel("P90 Interactivity (tok/s/user)" if x == "intvty" else "P90 E2E Normalized Interactivity (tok/s/user)")
    ax.set_ylabel("Token Throughput per Chip (tok/s/chip)")
    ax.set_ylim(0, y_max) if y_max else ax.set_ylim(bottom=0)
    ax.set_xlim(0, x_max) if x_max else ax.set_xlim(left=0)
    place_labels(fig, ax, tags + labels)
    if legend:  # TokenSpeed first, then the other engines; within one engine by GPU count
        handles, names = ax.get_legend_handles_labels()
        rank = {"TokenSpeed": 0, "vLLM": 1, "SGLang": 2, "ATOM": 3}

        def key(pair):
            inner = pair[1][pair[1].find("(") + 1:-1].split()
            gpus = next((int(w.split("-")[0]) for w in inner if w.endswith("-GPU")), 0)
            return rank.get(inner[0], 9), gpus, pair[1]

        pairs = sorted(zip(handles, names), key=key)
        ax.legend([h for h, _ in pairs], [n for _, n in pairs], loc="upper right", frameon=True, fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_ylim(0, y_max) if y_max else ax.set_ylim(bottom=0)
    ax.set_xlim(0, x_max) if x_max else ax.set_xlim(left=0)
    if y_step:
        ax.yaxis.set_major_locator(MultipleLocator(y_step))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax.grid(color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def plot(measured: list[dict], published: list[dict], x: str, title: str, out: Path, y_scale: str = "linear",
         y_max: float | None = None, y_step: float | None = None, x_max: float | None = None,
         best_label: str | None = None, by_date: bool = False) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = list(dict.fromkeys(r["series"] for r in measured))
    color = colors_for(series)
    fig, ax = plt.subplots(figsize=(9, 6))
    for s in series:
        pts = [r for r in measured if r["series"] == s]
        front = frontier(pts, x)
        ax.plot([r[x] for r in front], [r["tput_per_gpu"] for r in front], color=color[s], alpha=0.6, marker="o", label=s)
        off = [r for r in pts if r not in front]
        if off:
            ax.scatter([r[x] for r in off], [r["tput_per_gpu"] for r in off], color=color[s], alpha=0.25)
        for r in front:
            ax.annotate(f"c{r['conc']} {r['layout']}", (r[x], r["tput_per_gpu"]), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")
    if published and by_date:
        key = "intvty_p90" if x == "intvty" else "e2e_norm_intvty_p90"
        groups = list(dict.fromkeys((r["engine"], r["date"]) for r in published))
        shade = {}
        for engine, date in groups:
            rows = [{**r, "x": r[key]} for r in published if r["engine"] == engine and r["date"] == date
                    and r.get(key) not in (None, "")]
            n = shade.setdefault(engine, 0)
            shade[engine] += 1
            base = ENGINE_COLORS.get(engine, "black")
            c = base if n == 0 else EXTRA_COLORS[(n - 1) % len(EXTRA_COLORS)]
            front = frontier(rows, "x")
            ax.plot([r["x"] for r in front], [r["tput_per_gpu"] for r in front], color=c, alpha=0.7, ls="--",
                    marker="o", markerfacecolor="white", markersize=7, markeredgewidth=1.5,
                    label=f"{engine}, InferenceX published {date}")
            off = [r for r in rows if r not in front]
            ax.scatter([r["x"] for r in off], [r["tput_per_gpu"] for r in off], facecolors="white", edgecolors=c,
                       s=40, linewidths=1.2, alpha=0.8)
            for r in rows:
                ax.annotate(f"c{r['conc']} {r['layout']}", (r["x"], r["tput_per_gpu"]), fontsize=7, xytext=(4, 4),
                            textcoords="offset points", color="dimgray")
    elif published and best_label:
        key = "intvty_p90" if x == "intvty" else "e2e_norm_intvty_p90"
        rows = [{**r, "x": r[key]} for r in published if r.get(key) not in (None, "")]
        front = frontier(rows, "x")
        dates = sorted({r["date"] for r in front if r["date"]})
        ax.plot([r["x"] for r in front], [r["tput_per_gpu"] for r in front], color="tab:blue", alpha=0.7, ls="--",
                marker="o", markerfacecolor="white", markersize=7, markeredgewidth=1.5,
                label=f"{best_label}, InferenceX published {', '.join(dates)}")
        for r in front:
            ax.annotate(f"c{r['conc']} {r['engine']} {r['layout']}", (r["x"], r["tput_per_gpu"]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points", color="dimgray")
    elif published:
        key = "intvty_p90" if x == "intvty" else "e2e_norm_intvty_p90"
        measured_at = {(m["engine"], m["gpus"], m["conc"]) for m in measured}
        groups = list(dict.fromkeys((r["engine"], int(r["gpus"])) for r in published))
        for engine, gpus in groups:
            rows = [r for r in published if r["engine"] == engine and int(r["gpus"]) == gpus and r.get(key) not in (None, "")]
            if not rows:
                continue
            c = ENGINE_COLORS.get(engine, "black")
            dates = sorted({r["date"] for r in rows if r["date"]})
            layouts = "/".join(dict.fromkeys(r["layout"] for r in rows))
            front = frontier([{**r, "x": r[key]} for r in rows], "x")
            ax.plot([r["x"] for r in front], [r["tput_per_gpu"] for r in front], color=c, alpha=0.6,
                    ls="--" if gpus == min(g for e, g in groups if e == engine) else ":",
                    marker="o" if gpus == min(g for e, g in groups if e == engine) else "s",
                    markerfacecolor="white", markersize=7, markeredgewidth=1.5,
                    label=f"{engine} {layouts} ({gpus} GPUs), InferenceX published {', '.join(dates)}")
            for r in front:
                if (engine, gpus, r["conc"]) in measured_at:
                    continue
                ax.annotate(f"c{r['conc']} {r['layout']}", (r["x"], r["tput_per_gpu"]), fontsize=7, xytext=(-40, -12),
                            textcoords="offset points", color="dimgray")
    ax.set_xlabel("P90 interactivity (tok/s/user)" if x == "intvty" else "P90 E2E normalized interactivity (tok/s/user)")
    ax.set_ylabel("Total throughput per GPU (tok/s)")
    if y_scale == "log":
        ax.set_yscale("log")
    else:
        from matplotlib.ticker import FuncFormatter, MultipleLocator
        ax.set_ylim(0, y_max) if y_max else ax.set_ylim(bottom=0)
        if y_step:
            ax.yaxis.set_major_locator(MultipleLocator(y_step))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    if x_max:
        ax.set_xlim(0, x_max)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--point", action="append", default=[], metavar="SERIES=RESULT.json")
    parser.add_argument("--published", type=Path, help="reference_table.py table.json of dashboard rows")
    parser.add_argument("--x", choices=["intvty", "e2e_norm_intvty"], default="intvty")
    parser.add_argument("--min-conc", type=int, default=0)
    parser.add_argument("--max-conc", type=int, default=1 << 30)
    parser.add_argument("--best-of", metavar="LABEL",
                        help="draw the published rows as ONE frontier named LABEL (the best published point at each "
                             "interactivity, any engine and layout) instead of one line per engine and GPU count")
    parser.add_argument("--by-date", action="store_true",
                        help="one published line per engine and publication date (all its points drawn, the line "
                             "through its frontier), e.g. vLLM 2026-12-03 against vLLM 2026-11-03")
    parser.add_argument("--style", choices=["frontier", "dashboard"], default="frontier",
                        help="dashboard: the InferenceX dashboard's Optimal Only view, one smooth curve per engine "
                             "(measured series by name, published rows by engine across dates), one name tag each")
    parser.add_argument("--point-labels", action="store_true",
                        help="with --style dashboard: label every drawn point with its layout and concurrency "
                             "(e.g. DEP8 C=1024)")
    parser.add_argument("--legend", action="store_true",
                        help="with --style dashboard: name the curves in a legend box instead of tags on the curves")
    parser.add_argument("--color", action="append", default=[], metavar="SERIES=#RRGGBB",
                        help="with --style dashboard: the colour of one curve, by its series name (repeatable)")
    parser.add_argument("--split-gpus", action="append", default=[], metavar="ENGINE",
                        help="with --style dashboard: one curve per GPU count for ENGINE (repeatable), e.g. vLLM's "
                             "2-GPU points beside its 8-GPU DEP8 points")
    parser.add_argument("--split-dates", action="append", default=[], metavar="ENGINE",
                        help="with --style dashboard: one curve per publication date for ENGINE (repeatable)")
    parser.add_argument("--y-scale", choices=["linear", "log"], default="linear")
    parser.add_argument("--y-max", type=float, help="top of a linear throughput axis (tok/s/GPU)")
    parser.add_argument("--y-step", type=float, help="tick spacing of a linear throughput axis, e.g. 50000")
    parser.add_argument("--x-max", type=float, help="right end of the interactivity axis")
    parser.add_argument("--title", default="DeepSeek-V4.1-Flash AgentX, MI355X")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args(argv)
    measured = []
    for spec in args.point:
        series, sep, pattern = spec.partition("=")
        if not sep:
            parser.error(f"--point {spec!r}: expected SERIES=RESULT.json")
        paths = sorted(glob.glob(pattern)) or [pattern]
        measured += [read_result(series, Path(p)) for p in paths]
    measured = [r for r in measured if args.min_conc <= r["conc"] <= args.max_conc]
    published = read_published(args.published, args.min_conc, args.max_conc) if args.published else []
    if not measured and not published:
        parser.error("no points")
    x = "intvty_p90" if args.x == "intvty" else "e2e_norm_intvty_p90"
    for r in measured:
        r["intvty"] = r["intvty_p90"]
        r["e2e_norm_intvty"] = r["e2e_norm_intvty_p90"]
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(sorted(measured, key=lambda r: (r["series"], r["conc"])) + published)
    if args.out and args.style == "dashboard":
        series: dict[str, list[dict]] = {}
        for r in measured:
            series.setdefault(r["series"], []).append(r)
        key = "intvty_p90" if args.x == "intvty" else "e2e_norm_intvty_p90"
        for r in published:
            if r.get(key) not in (None, ""):
                name = r["engine"]
                if r["engine"] in args.split_gpus:
                    name += f" {r['gpus']}-GPU"
                if r["engine"] in args.split_dates:
                    name += f" {r['date']}"
                series.setdefault(name, []).append({**r, "intvty": r[key], "e2e_norm_intvty": r[key]})
        plot_dashboard(series, args.x, args.title, args.out, args.y_max, args.y_step, args.x_max,
                       point_labels=args.point_labels, colors=dict(c.split("=", 1) for c in args.color),
                       legend=args.legend)
    elif args.out:
        plot(measured, published, args.x, args.title, args.out, args.y_scale, args.y_max, args.y_step, args.x_max,
             args.best_of, args.by_date)
    for r in sorted(measured, key=lambda r: (r["series"], r["conc"])):
        print(f"{r['series']:<16} c{r['conc']:<5} {r['layout']:<6} {r['tput_per_gpu']:>11,.0f} tok/s/GPU  "
              f"{r[x]:>6.1f} {args.x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
