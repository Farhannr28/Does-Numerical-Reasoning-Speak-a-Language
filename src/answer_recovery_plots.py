"""Plot matched Experiment 3 discovery results using the repository's Plotly style."""
import argparse
import csv
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .utils.plot_theme import save_figure
from .utils import plot_colors as palette

METRICS = (("raw_effect", "Margin change (logits)"), ("recovery", "Recovery"),
           ("desired_hit", "Desired answer hit rate"))
MODES = (("within", "Within-language", palette.synth_pink),
         ("cross", "Cross-language", palette.synth_cyan),
         ("gap", "Cross − within", palette.synth_yellow))


def number(value):
    return float(value) if value else None


def metric_menu(fig, trace_counts):
    buttons = []
    axes = ["yaxis"] + [f"yaxis{j}" for j in range(2, len(list(fig.select_yaxes())) + 1)]
    for i, (_, label) in enumerate(METRICS):
        visible = [j == i for j, count in enumerate(trace_counts) for _ in range(count)]
        buttons.append(dict(label=label, method="update", args=[
            {"visible": visible}, {f"{axis}.title.text": label for axis in axes}]))
    fig.update_layout(updatemenus=[dict(buttons=buttons, x=0, y=1.08, xanchor="left")])
    fig.update_yaxes(title_text=METRICS[0][1])


def nomination_labels(directory, manifest_path):
    if manifest_path is None:
        return {}
    manifest = json.loads(manifest_path.read_bytes())
    config = json.loads((directory / "config.json").read_bytes())
    if any(manifest[k] != config[k] for k in ("parent_run_id", "baseline_sha256")):
        raise ValueError("Nominations use a different parent baseline")
    run_id = manifest["component_run_id"]
    with (directory / "inventory.csv").open() as stream:
        inputs = {Path(r["source_file"]).name: r["source_sha256"] for r in csv.DictReader(stream)
                  if r["intervention_run_id"] == run_id and r["status"] == "complete"}
    labels = {}
    for site in manifest["sites"]:
        if site["status"] != "complete":
            continue
        prefix = f"{site['position']}-{site['layer']:02}-query_head_out-"
        if any(f"{prefix}{r['head']:02}.jsonl" not in inputs for r in site["rankings"]):
            continue  # Incremental runs can still plot a partially imported site.
        for ranking in site["rankings"]:
            h = ranking["head"]
            shard = f"{site['position']}-{site['layer']:02}-query_head_out-{h:02}.jsonl"
            if inputs.get(shard) != manifest["input_sha256"][shard]:
                raise ValueError(f"Nominated site differs from the analyzed head shards: {shard}")
            languages = [lang.upper() for lang in ("en", "id") if ranking[f"{lang}_nominated"]]
            if languages:
                key = run_id, site["pair_type"], site["position"], str(site["layer"]), str(h)
                labels[key] = " ★ " + "/".join(languages)
    return labels


def plot_results(directory, *, candidate_manifest=None, show_html=None):
    nominations = nomination_labels(directory, candidate_manifest)
    with (directory / "summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    paths = []
    sites = ("final", "a", "b", "operation_last")
    languages = ("en", "id")
    for kind in ("operand_change", "operator_change"):
        rows = [r for r in summary if r["pair_type"] == kind and r["cohort"] == "eligible"
                and r["stratum"] == "all"]
        residual = [r for r in rows if r["component"] == "residual_post"]
        fig = make_subplots(rows=4, cols=2, shared_xaxes=True,
                            subplot_titles=[f"{site} · target {lang.upper()}" for site in sites for lang in languages])
        counts = []
        for mi, (metric, _) in enumerate(METRICS):
            before = len(fig.data)
            for i, site in enumerate(sites, 1):
                for j, lang in enumerate(languages, 1):
                    block = sorted((r for r in residual if r["position"] == site and r["target_language"] == lang),
                                   key=lambda r: int(r["layer"]))
                    x = [int(r["layer"]) for r in block]
                    for mode, title, color in MODES:
                        value = [number(r[f"mean_{mode}_{metric}"]) for r in block]
                        fig.add_trace(go.Scatter(x=x, y=value, mode="lines+markers", name=title,
                                                 line=dict(color=color), marker=dict(size=4),
                                                 legendgroup=mode, showlegend=i == j == 1,
                                                 visible=mi == 0, customdata=[int(r["n"]) for r in block],
                                                 hovertemplate="Layer %{x}<br>%{y:.3f}<br>Pairs %{customdata}"),
                                      row=i, col=j)
                    if metric in ("raw_effect", "recovery"):
                        for bound in ("ci_low", "ci_high"):
                            fig.add_trace(go.Scatter(x=x, y=[number(r[f"{metric}_{bound}"]) for r in block],
                                                     mode="lines", line=dict(width=0), showlegend=False,
                                                     fill="tonexty" if bound == "ci_high" else None,
                                                     fillcolor="rgba(245,211,0,0.15)", hoverinfo="skip",
                                                     visible=mi == 0), row=i, col=j)
            counts.append(len(fig.data) - before)
        for j in (1, 2):
            fig.update_xaxes(title_text="Decoder block (zero-based)", row=4, col=j)
        fig.update_layout(title=f"{kind.replace('_', ' ').title()} · matched eligible donor pairs"
                                "<br><sup>Last-block final position is an answer-copy positive control. "
                                "Shading shows descriptive group-resampling intervals.</sup>",
                          height=1350, margin=dict(t=160))
        metric_menu(fig, counts)
        path = directory / f"{kind}_residual.html"
        save_figure(fig, path, show_html=show_html)
        paths.append(path)
        component_rows = [r for r in rows if r["component"] != "residual_post"]
        for run_id in sorted({r["intervention_run_id"] for r in component_rows}):
            fig = make_subplots(rows=2, cols=1, subplot_titles=["Target EN", "Target ID"])
            counts = []
            for mi, (metric, _) in enumerate(METRICS):
                before = len(fig.data)
                for j, lang in enumerate(languages, 1):
                    block = sorted((r for r in component_rows if r["target_language"] == lang
                                    and r["intervention_run_id"] == run_id),
                                   key=lambda r: (r["position"], int(r["layer"]), r["component"], int(r["head"] or -1)))
                    labels = [f'{r["position"]} L{r["layer"]} {r["component"]}'
                              + (f' H{r["head"]}' if r["head"] else "") + nominations.get((run_id, kind, r["position"], r["layer"], r["head"]), "")
                              for r in block]
                    for mode, title, color in MODES:
                        fig.add_trace(go.Bar(x=labels, y=[number(r[f"mean_{mode}_{metric}"]) for r in block],
                                             name=title, marker_color=color, legendgroup=mode,
                                             showlegend=j == 1, visible=mi == 0), row=j, col=1)
                counts.append(len(fig.data) - before)
            fig.update_layout(title=f"{kind.replace('_', ' ').title()} · component run {run_id}"
                                    "<br><sup>Completed discovery shards; consult inventory for coverage.</sup>",
                              height=820, barmode="group", margin=dict(t=140))
            metric_menu(fig, counts)
            path = directory / f"{kind}_components_{run_id}.html"
            save_figure(fig, path, show_html=show_html)
            paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--candidate-manifest", type=Path)
    args = parser.parse_args()
    for path in plot_results(args.directory, candidate_manifest=args.candidate_manifest):
        print(path)
