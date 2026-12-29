"""Draw the README case studies' candidate charts: python docs/assets/case_charts.py

Each chart has two panels, sampled decode and prefill, with one point per Eval-measured candidate from the case
study's candidate table, in the style of case-qwen-speed.svg (a grey that reads on GitHub's light and dark themes,
crit's red for the engine). A hollow point is a candidate that missed a gate. A chart whose points are not Eval
results names what measured them (`measured`, `prefill_title`). A chart whose panels plot other things than one point
a candidate gives them their own titles and points (`decode_title`, `prefill_points`, `plotted`). Edit CHARTS and
rerun to redraw.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent

STYLE = (
    "svg{font-family:-apple-system,'Segoe UI',Inter,Helvetica,Arial,sans-serif}"
    ".s,.t,.n{fill:#7d8590;font-size:12px}.h{fill:#7d8590;font-size:13px;font-weight:600}"
    ".v{fill:#7d8590;font-size:12.5px;font-weight:600}.n{font-size:11px}"
    ".grid{stroke:#7d8590;stroke-opacity:.25}.axis{stroke:#7d8590;stroke-opacity:.6}"
    ".l-a{fill:none;stroke:#d0583f;stroke-width:2;stroke-linejoin:round}.d-a{fill:#d0583f}"
    ".g-a{fill:none;stroke:#d0583f;stroke-width:1.5;stroke-dasharray:2 2}"
)

# (label, sampled decode tok/s, prefill tok/s, passed every gate it ran)
CHARTS = {
    "case-inkling-loop.svg": {
        "title": "Inkling-2-Mini candidates",
        "note": ["Each point is one Eval-measured candidate, by its number (R: candidate 19 rebuilt from crit and",
                 "crit-eval main). Hollow: missed a gate. 200,000 tokens of context, sampled decode."],
        "points": [("12", 204.0, 9357, False), ("15", 199.1, 9154, False), ("19", 198.6, 8269, True),
                   ("R", 196.7, 8036, True)],
        "decode_step": 50, "prefill_step": 2500,
    },
    "case-qwen-flash-next.svg": {
        "title": "Qwen3.8-Flash-Next candidates",
        "note": ["Each point is one candidate measured by crit run ablate on Eval's six speed cases (short prompts,",
                 "so prefill here is short-prompt prefill; candidate 1 ran other cases). Sampled decode."],
        "measured": "each candidate measured by crit run ablate on Eval's speed cases",
        "prefill_title": "Prefill, short prompts",
        "points": [("2", 97.9, 224, True), ("3", 106.9, 235, True), ("4", 117.1, 248, True), ("5", 123.2, 278, True)],
        "decode_step": 25, "prefill_step": 100,
    },
    "case-nemotron-holdout.svg": {
        "title": "Nemotron 3.5 Super VL candidates",
        "note": ["Each point is one Eval-measured candidate, by its number (candidate 1 had no Eval).",
                 "200,000 tokens of context, sampled decode."],
        "points": [("2", 26.0, 1774, True), ("3", 29.4, 1770, True), ("4", 44.5, 1816, True), ("5", 43.0, 2109, True)],
        "decode_step": 10, "prefill_step": 500,
    },
    "case-qwen4-speed.svg": {
        "title": "Qwen4-35B-A3B candidates",
        "note": ["Each point is one Eval-measured candidate, by its number (candidate 3, the library's defaults,",
                 "had no Eval). 200,000 tokens of context, sampled decode."],
        "points": [("5", 400.0, 4754, True), ("10", 443.4, 9280, True), ("11", 425.6, 9288, True),
                   ("12", 442.1, 9824, True)],
        "decode_step": 100, "prefill_step": 2500,
    },
    "case-nemochonk-holdout.svg": {
        "title": "NemoChonk-Nano engine",
        "note": ["Decode: crit Eval's speed part over the served engine at 200K, temperature 1.0, 3 seeds a case (4 of",
                 "6 cases; mean: geometric). Prefill in process by prompt length (200K: serve --check's prompt)."],
        "measured": "the served engine, not certified by crit Eval",
        "plotted": "sampled decode by Eval speed case and prefill by prompt length",
        "decode_title": "Decode, sampled, by case",
        "prefill_title": "Prefill, by prompt length",
        "points": [("chat", 80.9, None, True), ("code", 81.2, None, True), ("long", 84.7, None, True),
                   ("math", 96.3, None, True), ("mean", 85.5, None, True)],
        "prefill_points": [("1K", 597), ("8K", 1493), ("200K", 1440)],
        "decode_step": 25, "prefill_step": 500,
    },
    "case-glimmer-relaxed.svg": {
        "title": "Muse Glimmer 1.5 30B candidates",
        "note": ["Each point is one Eval-measured candidate, by its number: 6 to 9 strict, 10 to 13 relaxed exactness",
                 "(11 failed its checks). Hollow: missed the lower-context gate. 200,000 tokens of context, sampled decode."],
        "points": [("6", 239.8, 3592, True), ("7", 280.7, 3659, True), ("8", 322.8, 5181, True), ("9", 281.4, 5611, True),
                   ("10", 375.8, 7847, False), ("12", 364.0, 7703, True), ("13", 376.1, 8113, True)],
        "decode_step": 100, "prefill_step": 2500,
    },
    "case-dory-loop.svg": {
        "title": "Nemotron-Labs Dory 2.0 4B candidates",
        "note": ["Each point is one measured candidate, by its number: 3 by crit run ablate, 5 and 6 by crit Eval",
                 "(1, 2 and 4 were not measured). 200,000 tokens of context, sampled decode."],
        "measured": "each measured candidate",
        "points": [("3", 121.0, 11400, True), ("5", 212.5, 15240, True), ("6", 211.9, 17435, True)],
        "decode_step": 50, "prefill_step": 5000,
    },
}

TOP, BOTTOM = 92.0, 262.0


def tick(value, step):
    if step >= 1000:
        k = value / 1000
        return f"{k:g}k"
    return f"{value:g}"


def panel(x0, heading, values, labels, solid, step, unit):
    x1 = x0 + 262
    top = step * (int(max(values) // step) + 1)
    y = lambda v: BOTTOM - (BOTTOM - TOP) * v / top
    xs = [x0 + 30 + i * (262 - 60) / (len(values) - 1) for i in range(len(values))]
    out = [f'<text x="{x0 - 44}" y="64" class="h">{heading}</text>',
           f'<line x1="{x0}" x2="{x1}" y1="{BOTTOM}" y2="{BOTTOM}" class="axis"/>',
           f'<text x="{x0 - 8}" y="{BOTTOM + 4}" class="t" text-anchor="end">0</text>']
    v = step
    while v <= top + 1e-9:
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>')
        out.append(f'<text x="{x0 - 8}" y="{y(v) + 4:.1f}" class="t" text-anchor="end">{tick(v, step)}</text>')
        v += step
    line = [(x, y(val)) for x, val, ok in zip(xs, values, solid) if ok]
    if len(line) > 1:
        out.append('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in line) + '" class="l-a"/>')
    for x, val, label, ok in zip(xs, values, labels, solid):
        out.append(f'<circle cx="{x:.1f}" cy="{y(val):.1f}" r="4.5" class="{"d-a" if ok else "g-a"}"/>')
        out.append(f'<text x="{x:.1f}" y="{y(val) - 10:.1f}" class="n" text-anchor="middle">{label}</text>')
    last = values[-1]
    shown = f"{last:,.1f}" if last < 1000 and not isinstance(last, int) else f"{last:,.0f}"
    out.append(f'<text x="{x1 - 6}" y="{BOTTOM + 18}" class="v" text-anchor="end">{shown} {unit}</text>')
    return out


def chart(spec):
    labels = [p[0] for p in spec["points"]]
    decode = [p[1] for p in spec["points"]]
    solid = [p[3] for p in spec["points"]]
    prefill_points = spec.get("prefill_points", [(p[0], p[2], p[3]) for p in spec["points"]])
    prefill_labels = [p[0] for p in prefill_points]
    prefill = [p[1] for p in prefill_points]
    prefill_solid = [p[2] if len(p) > 2 else True for p in prefill_points]
    measured = spec.get("measured", "each Eval-measured candidate")
    aria = (f'{spec["title"]}: {spec.get("plotted", "sampled decode and prefill")} of {measured}, ending at '
            f'{decode[-1]:,.1f} tok/s decode and {prefill[-1]:,} tok/s prefill')
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 290" role="img" aria-label="{aria}">',
             f"<title>{spec['title']}</title><style>{STYLE}</style>"]
    for i, line in enumerate(spec["note"]):
        parts.append(f'<text x="0" y="{20 + 16 * i}" class="s">{line}</text>')
    parts += panel(44, spec.get("decode_title", "Decode, sampled"), decode, labels, solid, spec["decode_step"], "tok/s")
    parts += panel(424, spec.get("prefill_title", "Prefill"), prefill, prefill_labels, prefill_solid, spec["prefill_step"],
                   "tok/s")
    parts.append("</svg>\n")
    return "\n".join(parts)


if __name__ == "__main__":
    for name, spec in CHARTS.items():
        (HERE / name).write_text(chart(spec), encoding="utf-8", newline="\n")
        print(name)
