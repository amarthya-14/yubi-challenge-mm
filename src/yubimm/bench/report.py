"""Aggregates benchmark sessions into Markdown, JSON and a self-contained HTML report."""

from __future__ import annotations

import html
import json
import platform
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from yubimm.bench.runner import AGENTS, TaskResult
from yubimm.bench.stats import PairedComparison, paired_bootstrap

LABEL = {"sentinel": "Sentinel (ours)", "avellaneda": "Avellaneda-Stoikov", "naive": "Naive fixed-spread",
         "penny": "Penny-jumper"}


@dataclass
class Summary:
    rows: dict  # (mode, agent) -> aggregate dict
    by_scenario: dict  # (mode, scenario, agent) -> mean pnl
    comparisons: dict  # (mode, baseline) -> PairedComparison
    invariants: dict
    curves: dict  # scenario -> agent -> mean arena equity curve
    env: dict


def _agg(ms) -> dict:
    pnl = np.array([m.pnl for m in ms])
    return {
        "sessions": len(ms),
        "mean_pnl": float(pnl.mean()),
        "median_pnl": float(np.median(pnl)),
        "p05_pnl": float(np.percentile(pnl, 5)),
        "profitable": float(np.mean(pnl > 0)),
        "sharpe": float(np.mean([m.sharpe for m in ms])),
        "max_dd": float(np.mean([m.max_drawdown for m in ms])),
        "adverse": float(np.mean([m.adverse_10 for m in ms])),
        "max_pos": int(max(m.max_abs_position for m in ms)),
        "uptime": float(np.mean([m.uptime for m in ms])),
        "volume": float(np.mean([m.volume for m in ms])),
        "lat_p50": float(np.median([m.lat_p50_us for m in ms])),
        "lat_p99": float(np.max([m.lat_p99_us for m in ms])),
    }


def summarise(results: list[TaskResult], env: dict) -> Summary:
    groups: dict = defaultdict(list)
    for r in results:
        for m in r.metrics:
            groups[(m.mode, m.agent)].append(m)
    rows = {k: _agg(v) for k, v in groups.items()}

    by_scn: dict = defaultdict(list)
    paired: dict = defaultdict(dict)  # (mode, agent) -> {(scenario, seed): pnl}
    for r in results:
        for m in r.metrics:
            by_scn[(m.mode, m.scenario, m.agent)].append(m.pnl)
            paired[(m.mode, m.agent)][(m.scenario, m.seed)] = m.pnl
    by_scenario = {k: float(np.mean(v)) for k, v in by_scn.items()}

    comps = {}
    for mode in ("solo", "arena"):
        ours = paired.get((mode, "sentinel"), {})
        for base in AGENTS[1:]:
            theirs = paired.get((mode, base), {})
            keys = sorted(set(ours) & set(theirs))
            if keys:
                comps[(mode, base)] = paired_bootstrap(np.array([ours[k] for k in keys]),
                                                       np.array([theirs[k] for k in keys]))

    curves: dict = defaultdict(lambda: defaultdict(list))
    for r in results:
        arena = [m for m in r.metrics if m.mode == "arena"]
        if arena:
            for name, path in r.pnl_paths.items():
                curves[arena[0].scenario][name].append(path)
    mean_curves = {s: {a: np.mean(np.array([p[: min(map(len, ps))] for p in ps]), axis=0).tolist()
                       for a, ps in d.items()} for s, d in curves.items()}

    inv = {
        "sessions": len(results),
        "runs": int(sum(len({m.agent for m in r.metrics}) if r.metrics and r.metrics[0].mode == "solo" else 1
                        for r in results)),
        "conservation_ok": all(r.conservation_ok for r in results),
        "crossed_book_steps": int(sum(r.crossed_steps for r in results)),
        "position_limit_breaches": int(sum(r.position_breaches for r in results)),
    }
    return Summary(rows, by_scenario, comps, inv, mean_curves, env)


# ---------------------------------------------------------------------------- markdown
def _fmt_cmp(c: PairedComparison) -> str:
    sig = "yes" if c.significant else "no"
    return f"{c.mean_diff:+,.0f} | [{c.ci_low:+,.0f}, {c.ci_high:+,.0f}] | {c.win_rate:.0%} | {sig} | {c.n}"


def to_markdown(s: Summary) -> str:
    out = ["# Benchmark results", ""]
    e = s.env
    out.append(f"Held-out evaluation: seeds {e['seeds']}, {e['steps']} steps per session, "
               f"{e['n_random']} randomized out-of-sample markets, modes: {', '.join(e['modes'])}. "
               f"PnL in tick x lot units, marked to the simulator's hidden true value. "
               f"Python {e['python']}, numpy {e['numpy']}, {e['machine']}, {e['workers']} worker processes, "
               f"wall time {e['wall_s']:.1f}s.")
    out.append("")
    for mode in ("arena", "solo"):
        if not any(m == mode for m, _ in s.rows):
            continue
        title = "Head-to-head arena (all agents in one book)" if mode == "arena" else "Solo (each agent alone, same market)"
        out += [f"## {title}", "",
                "| Agent | Mean PnL | Median | 5th pct | % profitable | Sharpe/session | Max DD | Adverse/lot | Max abs pos | Uptime | p50 / p99 latency (us) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a in AGENTS:
            r = s.rows.get((mode, a))
            if not r:
                continue
            lat = f"{r['lat_p50']:.0f} / {r['lat_p99']:.0f}" if r["lat_p99"] > 0 else "n/a"
            out.append(f"| {LABEL[a]} | {r['mean_pnl']:,.0f} | {r['median_pnl']:,.0f} | {r['p05_pnl']:,.0f} | "
                       f"{r['profitable']:.0%} | {r['sharpe']:.2f} | {r['max_dd']:,.0f} | {r['adverse']:.2f} | "
                       f"{r['max_pos']} | {r['uptime']:.0%} | {lat} |")
        out.append("")
        out += ["Paired bootstrap, Sentinel minus baseline (same scenario and seed):", "",
                "| Baseline | Mean diff | 95% CI | Sentinel wins | Significant | n |", "|---|---:|---:|---:|---:|---:|"]
        for base in AGENTS[1:]:
            c = s.comparisons.get((mode, base))
            if c:
                out.append(f"| {LABEL[base]} | {_fmt_cmp(c)} |")
        out.append("")
    scen = sorted({k[1] for k in s.by_scenario if k[0] == "arena"})
    out += ["## Arena mean PnL by scenario", "",
            "| Scenario | " + " | ".join(LABEL[a] for a in AGENTS) + " |",
            "|---|" + "---:|" * len(AGENTS)]
    for sc in scen:
        vals = [s.by_scenario.get(("arena", sc, a), float("nan")) for a in AGENTS]
        best = int(np.nanargmax(vals))
        cells = [f"**{v:,.0f}**" if i == best else f"{v:,.0f}" for i, v in enumerate(vals)]
        out.append(f"| {sc} | " + " | ".join(cells) + " |")
    out.append("")
    i = s.invariants
    out += ["## Invariants checked on every session", "",
            f"- Simulation runs: {i['sessions']} tasks ({i['runs']} exchange sessions)",
            f"- Cash and inventory conserved (zero-sum incl. fees): **{'PASS' if i['conservation_ok'] else 'FAIL'}**",
            f"- Steps with a crossed book: **{i['crossed_book_steps']}**",
            f"- Steps where any agent exceeded its position limit: **{i['position_limit_breaches']}**", ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------- html
def _tick(v: float) -> str:
    return f"{0.0 if abs(v) < 0.5 else v:,.0f}"


_COLORS = {"sentinel": "--series-1", "avellaneda": "--series-2", "naive": "--series-3", "penny": "--series-4"}


def _bars_svg(s: Summary) -> str:
    scen = sorted({k[1] for k in s.by_scenario if k[0] == "arena"})
    W, H, L, B, T = 880, 320, 64, 54, 16
    vals = [s.by_scenario.get(("arena", sc, a), 0.0) for sc in scen for a in AGENTS]
    lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
    span = (hi - lo) or 1.0
    y = lambda v: T + (hi - v) / span * (H - T - B)  # noqa: E731
    gw = (W - L - 10) / len(scen)
    bw = min(16.0, (gw - 18) / len(AGENTS) - 2)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Mean arena PnL by scenario and agent" class="chart">']
    for frac in np.linspace(0, 1, 5):
        v = lo + frac * span
        parts.append(f'<line x1="{L}" x2="{W - 10}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                     f'<text x="{L - 8}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{_tick(v)}</text>')
    parts.append(f'<line x1="{L}" x2="{W - 10}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="axis"/>')
    for gi, sc in enumerate(scen):
        gx = L + gi * gw + (gw - len(AGENTS) * (bw + 2)) / 2
        for ai, a in enumerate(AGENTS):
            v = s.by_scenario.get(("arena", sc, a), 0.0)
            x = gx + ai * (bw + 2)
            top, bot = (y(v), y(0)) if v >= 0 else (y(0), y(v))
            h = max(1.0, bot - top)
            tip = html.escape(f"{LABEL[a]} · {sc}: {v:,.0f}")
            parts.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="2" '
                         f'fill="var({_COLORS[a]})" data-tip="{tip}"/>')
        parts.append(f'<text x="{L + gi * gw + gw / 2:.1f}" y="{H - B + 18}" class="tick" text-anchor="middle">'
                     f'{html.escape(sc.replace("_", " "))}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _lines_svg(curve: dict, title: str) -> str:
    W, H, L, B, T, R = 420, 220, 56, 26, 12, 12
    ys = [v for a in AGENTS for v in curve.get(a, [])]
    if not ys:
        return ""
    lo, hi = min(0.0, min(ys)), max(0.0, max(ys))
    span = (hi - lo) or 1.0
    n = max(len(curve.get(a, [])) for a in AGENTS)
    X = lambda i: L + i / max(1, n - 1) * (W - L - R)  # noqa: E731
    Y = lambda v: T + (hi - v) / span * (H - T - B)  # noqa: E731
    parts = [f'<figure class="small"><figcaption>{html.escape(title)}</figcaption>'
             f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Mean arena equity curve, {html.escape(title)}" class="chart">']
    for frac in (0, 0.5, 1):
        v = lo + frac * span
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
                     f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" class="tick" text-anchor="end">{_tick(v)}</text>')
    for a in reversed(AGENTS):  # ours drawn last, on top
        pts = curve.get(a, [])
        if pts:
            d = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(pts))
            w = 2.5 if a == "sentinel" else 1.5
            parts.append(f'<polyline points="{d}" fill="none" stroke="var({_COLORS[a]})" stroke-width="{w}" '
                         f'stroke-linejoin="round" data-tip="{html.escape(LABEL[a])}: final {pts[-1]:,.0f}"/>')
    parts.append(f'<text x="{W - R}" y="{H - 6}" class="tick" text-anchor="end">session time →</text></svg></figure>')
    return "".join(parts)


def _md_table_to_html(md: str) -> str:
    """Tiny converter for the tables/headings/bullets this module itself emits."""
    out, in_table = [], False
    for line in md.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-:"):
                continue
            tag = "th" if not in_table else "td"
            if not in_table:
                out.append("<div class='tw'><table>")
                in_table = True
            row = "".join(f"<{tag}>{html.escape(c).replace('**', '')}</{tag}>" for c in cells)
            out.append(f"<tr>{row}</tr>")
            continue
        if in_table:
            out.append("</table></div>")
            in_table = False
        if line.startswith("## "):
            out.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            continue
        elif line.startswith("- "):
            out.append(f"<p class='li'>{html.escape(line[2:]).replace('**', '')}</p>")
        elif line.strip():
            out.append(f"<p>{html.escape(line)}</p>")
    if in_table:
        out.append("</table></div>")
    return "\n".join(out)


def to_html(s: Summary, md: str) -> str:
    arena = s.rows.get(("arena", "sentinel"), {})
    comp = s.comparisons.get(("arena", "avellaneda"))
    inv = s.invariants
    tiles = [
        ("Mean arena PnL", f"{arena.get('mean_pnl', 0):,.0f}", "ticks × lots per session"),
        ("Profitable sessions", f"{arena.get('profitable', 0):.0%}", "head-to-head, held-out seeds"),
        ("vs Avellaneda-Stoikov", f"{comp.mean_diff:+,.0f}" if comp else "n/a",
         f"95% CI [{comp.ci_low:+,.0f}, {comp.ci_high:+,.0f}]" if comp else ""),
        ("Invariant violations", f"{inv['crossed_book_steps'] + inv['position_limit_breaches'] + (0 if inv['conservation_ok'] else 1)}",
         f"across {inv['runs']} exchange sessions"),
    ]
    tiles_html = "".join(f"<div class='tile'><div class='tl'>{html.escape(a)}</div><div class='tv'>{html.escape(b)}</div>"
                         f"<div class='ts'>{html.escape(c)}</div></div>" for a, b, c in tiles)
    legend = "".join(f"<span class='lg'><i style='background:var({_COLORS[a]})'></i>{html.escape(LABEL[a])}</span>" for a in AGENTS)
    curves = "".join(_lines_svg(s.curves[sc], sc.replace("_", " ")) for sc in sorted(s.curves))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Sentinel market maker: benchmark report</title>
<style>
.viz-root{{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666666;
--grid:#e6e6e3;--axis:#bdbdb8;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600}}
@media (prefers-color-scheme:dark){{.viz-root{{color-scheme:dark;--surface-1:#191919;--surface-2:#222221;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#2e2e2c;--axis:#4a4a47;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05}}}}
body{{margin:0;background:var(--surface-1);color:var(--text-primary);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}}
main{{max-width:960px;margin:0 auto;padding:40px 24px 80px}}
h1{{font-size:28px;margin:0 0 6px;letter-spacing:-.01em}} h2{{font-size:18px;margin:36px 0 10px}}
.sub{{color:var(--text-secondary);margin:0 0 24px}}
.tiles{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}} @media(max-width:720px){{.tiles{{grid-template-columns:1fr 1fr}}}}
.tile{{background:var(--surface-2);border-radius:10px;padding:14px 16px}} .tl{{font-size:12px;color:var(--text-secondary)}}
.tv{{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums;margin:2px 0}} .ts{{font-size:12px;color:var(--text-secondary)}}
.legend{{display:flex;flex-wrap:wrap;gap:16px;margin:8px 0;font-size:13px;color:var(--text-secondary)}}
.lg i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}}
.chart{{width:100%;height:auto;display:block}} .grid{{stroke:var(--grid);stroke-width:1}} .axis{{stroke:var(--axis);stroke-width:1}}
.tick{{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}}
.smalls{{display:grid;grid-template-columns:1fr 1fr;gap:20px}} @media(max-width:720px){{.smalls{{grid-template-columns:1fr}}}}
figure.small{{margin:0}} figcaption{{font-size:13px;font-weight:600;margin-bottom:4px;text-transform:capitalize}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:6px 10px;border-bottom:1px solid var(--grid);white-space:nowrap}} th:first-child,td:first-child{{text-align:left}}
th{{color:var(--text-secondary);font-weight:500}} p.li{{margin:4px 0}}
#tip{{position:fixed;pointer-events:none;background:var(--text-primary);color:var(--surface-1);font-size:12px;padding:4px 8px;border-radius:6px;opacity:0;transition:opacity .1s}}
[data-tip]{{cursor:default}} rect[data-tip]:hover{{opacity:.8}}
</style></head><body class="viz-root"><main>
<h1>Sentinel: adversarially robust market maker</h1>
<p class="sub">Benchmark on held-out seeds and randomized out-of-sample markets. Yubi Engineering Campus Challenge, Problem 3.</p>
<div class="tiles">{tiles_html}</div>
<h2>Mean arena PnL by scenario</h2><div class="legend">{legend}</div>{_bars_svg(s)}
<h2>Mean equity curves, arena</h2><div class="legend">{legend}</div><div class="smalls">{curves}</div>
{_md_table_to_html(md)}
</main><div id="tip"></div>
<script>
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{{const t=e.target.closest('[data-tip]');
if(!t){{tip.style.opacity=0;return}}tip.textContent=t.dataset.tip;tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';tip.style.opacity=1}});
</script></body></html>"""


def write_reports(s: Summary, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = to_markdown(s)
    paths = {"markdown": out_dir / "summary.md", "html": out_dir / "report.html", "json": out_dir / "metrics.json"}
    paths["markdown"].write_text(md)
    paths["html"].write_text(to_html(s, md))
    paths["json"].write_text(json.dumps({
        "env": s.env,
        "invariants": s.invariants,
        "aggregate": {f"{m}/{a}": v for (m, a), v in s.rows.items()},
        "by_scenario": {f"{m}/{sc}/{a}": v for (m, sc, a), v in s.by_scenario.items()},
        "paired_bootstrap": {f"{m}/sentinel-vs-{b}": {"n": c.n, "mean_diff": c.mean_diff, "ci_low": c.ci_low,
                                                     "ci_high": c.ci_high, "win_rate": c.win_rate,
                                                     "significant": c.significant}
                             for (m, b), c in s.comparisons.items()},
    }, indent=2))
    return paths


def environment(seeds, steps, n_random, modes, workers, wall_s) -> dict:
    return {"seeds": f"{seeds[0]}..{seeds[-1]}" if seeds else "", "steps": steps, "n_random": n_random,
            "modes": list(modes), "workers": workers, "wall_s": wall_s,
            "python": platform.python_version(), "numpy": np.__version__,
            "machine": f"{platform.system()} {platform.machine()}"}
