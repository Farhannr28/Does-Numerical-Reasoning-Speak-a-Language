"""Plot all tested heads and paired language contrasts for Experiment 2B."""
import argparse
import csv
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .head_localization import DIRECTIONS, CONTRASTS
from .utils.plot_theme import save_figure
from .utils import plot_colors as palette


def selected_rows(rows, site):
    return sorted((r for r in rows if int(r["layer"]) == site["layer"]
                   and r["position"] == site["position"] and r["pair_type"] == site["pair_type"]
                   and r["cohort"] == "eligible" and r["stratum"] == "all"),
                  key=lambda r: int(r["head"]))


def add_effect_trace(fig, rows, name, color, row, symbols, mode):
    x = [int(r["head"]) for r in rows]
    y = [float(r["mean_raw_effect"]) for r in rows]
    # Show percentile endpoints directly, even if a skewed bootstrap places
    # its interval entirely on one side of the observed mean.
    interval_x, interval_y = [], []
    for h, r in zip(x, rows):
        if r["raw_effect_ci_low"] and r["raw_effect_ci_high"]:
            interval_x.extend([h, h, None])
            interval_y.extend([float(r["raw_effect_ci_low"]), float(r["raw_effect_ci_high"]), None])
    fig.add_trace(go.Scatter(x=interval_x, y=interval_y, mode="lines", line=dict(color=color, width=1.5),
                             showlegend=False, hoverinfo="skip", legendgroup=name), row=row, col=1)
    if mode == "direction":
        detail = [[r["n"], float(r["mean_desired_hit"]),
                   float(r["mean_recovery"]) if r["mean_recovery"] else None] for r in rows]
        hover = ("Head %{x}<br>Margin change %{y:.4f}<br>Pairs %{customdata[0]}"
                 "<br>Desired hits %{customdata[1]:.1%}<br>Recovery %{customdata[2]:.2%}")
    else:
        detail = [[r["n"]] for r in rows]
        hover = "Head %{x}<br>Paired gap %{y:.4f}<br>Pairs %{customdata[0]}"
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=name, line=dict(color=color, width=1.3),
                             marker=dict(size=9, symbol=[symbols.get(h, "circle") for h in x]),
                             legendgroup=name, customdata=detail, hovertemplate=hover),
                  row=row, col=1)


def plot_results(directory, *, show_html=None):
    manifest = json.loads((directory / "candidate_manifest.json").read_bytes())
    complete = [s for s in manifest["sites"] if s["status"] == "complete"]
    if not complete:
        return []
    with (directory / "head_directions.csv").open() as stream:
        directions = list(csv.DictReader(stream))
    with (directory / "head_contrasts.csv").open() as stream:
        contrasts = list(csv.DictReader(stream))
    paths = []
    for site in complete:
        d = selected_rows(directions, site)
        c = selected_rows(contrasts, site)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.14,
                            subplot_titles=["Donor → target · raw effect", "Paired language differences"])
        colors = (palette.synth_pink, palette.synth_orange, palette.synth_green, palette.synth_cyan)
        # Stars mark nominations for the corresponding target language in within-language comparisons.
        nominations = {"en": set(site["en_nominated"]), "id": set(site["id_nominated"])}
        for (source, target), color in zip(DIRECTIONS, colors):
            rows = [r for r in d if (r["source_language"], r["target_language"]) == (source, target)]
            symbols = {h: "star" for h in nominations[target]} if source == target else {}
            add_effect_trace(fig, rows, f"{source.upper()} → {target.upper()}", color, 1, symbols, "direction")
        labels = ("ID→ID − EN→EN", "ID→EN − EN→EN", "EN→ID − ID→ID")
        for (key, label, color) in zip(CONTRASTS, labels, (palette.synth_yellow, palette.synth_pink, palette.synth_cyan)):
            add_effect_trace(fig, [r for r in c if r["contrast"] == key], label, color, 2, {}, "contrast")
        heads = list(range(site["expected_heads"]))
        fig.update_xaxes(tickmode="array", tickvals=heads, ticktext=[f"H{h}" for h in heads])
        fig.update_xaxes(title_text="Query head (zero-based)", row=2, col=1)
        fig.update_yaxes(title_text="Margin change (logits)", row=1, col=1)
        fig.update_yaxes(title_text="Difference (logits)", row=2, col=1)
        fig.add_hline(y=0, line_dash="dot", line_color=palette.edge_color)
        fig.update_layout(
            title=f"{site['pair_type'].replace('_', ' ').title()} · L{site['layer']} / {site['position']}"
                  f"<br><sup>Eligible n = {site['eligible_pairs']} pairs per direction. "
                  f"Pooled attention branch effect = {site['attention_effect']:.4g} logits. "
                  "Stars denote within-language nominations.</sup>",
            height=1200, margin=dict(t=130, b=115), legend=dict(orientation="h", y=-.14),
            hovermode="closest")
        path = directory / f"{site['pair_type']}_heads_L{site['layer']:02}_{site['position']}.html"
        save_figure(fig, path, show_html=show_html)
        paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    for path in plot_results(parser.parse_args().directory):
        print(path)
