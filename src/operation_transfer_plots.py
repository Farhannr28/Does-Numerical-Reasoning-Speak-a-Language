"""Plot discovery operation-transfer results from the published direction table."""
import csv

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .utils import plot_colors as palette
from .utils.plot_theme import save_figure


def plot_results(directory, manifest, show_html=None):
    with (directory / "directions.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["pair_type"] == "operation_transfer"
                and r["cohort"] == "eligible" and r["stratum"] == "all"]
    positions = ("operation_last", "final", "a", "b")
    profile = make_subplots(rows=2, cols=2, subplot_titles=positions, shared_yaxes=True)
    for index, position in enumerate(positions):
        for direction, color in zip(("enen", "enid", "iden", "idid"),
                                    ("#ff70ce", "#5af6ff", "#ffc65c", "#98ee91")):
            series = sorted((r for r in rows if r["component"] == "residual_post"
                             and r["position"] == position
                             and r["source_language"] + r["target_language"] == direction),
                            key=lambda r: int(r["layer"]))
            label = direction[:2].upper() + " → " + direction[2:].upper()
            profile.add_scatter(x=[int(r["layer"]) for r in series],
                                y=[float(r["mean_desired_hit"]) for r in series], name=label,
                                mode="lines", line_color=color, legendgroup=label,
                                showlegend=index == 0, row=index // 2 + 1, col=index % 2 + 1)
    profile.update_xaxes(title_text="Decoder layer")
    profile.update_yaxes(range=[-0.03, 1.03], tickformat=".0%")
    profile.update_layout(title="Desired-answer rate on eligible discovery pairs", height=650)
    save_figure(profile, directory / "residual_profiles.html", show_html=show_html)

    site = next(s for s in manifest["sites"] if s["pair_type"] == "operation_transfer")
    selected = [r for r in rows if
                (r["position"] == site["position"] and int(r["layer"]) == site["layer"] and
                 (r["component"] != "query_head_out" or int(r["head"]) in site["union"]))
                or (r["position"] == "final" and r["layer"] == "35" and r["component"] == "residual_post")]
    directions = ("EN→EN", "EN→ID", "ID→EN", "ID→ID")
    outcomes = make_subplots(rows=2, cols=2, subplot_titles=directions,
                             horizontal_spacing=0.17, vertical_spacing=0.16)
    fields = ("desired_hit", "source_copy", "target_retained", "other_digit", "non_digit")
    names = ("Desired", "Donor", "Target", "Other digit", "Non-digit")
    for i, direction in enumerate(directions):
        panel = [r for r in selected if arrow(r) == direction]
        panel.sort(key=lambda r: (r["position"] == "final",
                                  ("residual_post", "attention_out", "mlp_out", "query_head_out").index(r["component"]),
                                  int(r["head"] or 0)))
        labels = [("Final L35" if r["position"] == "final" else
                   {"residual_post": "Residual", "attention_out": "Attention", "mlp_out": "MLP",
                    "query_head_out": f"Head {r['head']}"}[r["component"]]) for r in panel]
        counts = [[round(float(r["mean_" + f]) * int(r["n"])) for f in fields] for r in panel]
        rates = [[float(r["mean_" + f]) for f in fields] for r in panel]
        outcomes.add_heatmap(x=names, y=labels, z=rates, text=counts, texttemplate="%{text}",
                             xgap=2, ygap=2, coloraxis="coloraxis", hovertemplate="%{y} · %{x}: %{text} (%{z:.1%})<extra></extra>",
                             row=i // 2 + 1, col=i % 2 + 1)
    outcomes.update_yaxes(autorange="reversed")
    outcomes.update_layout(title=f"Predicted answers by intervention · counts among {selected[0]['n']} eligible pairs",
                           height=670, coloraxis=dict(
                               colorscale=[palette.synth_dark, palette.synth_purple,
                                           palette.synth_pink, palette.synth_cyan],
                               cmin=0, cmax=1, showscale=False))
    save_figure(outcomes, directory / "outcomes.html", show_html=show_html)


def arrow(row):
    return row["source_language"].upper() + "→" + row["target_language"].upper()


def plot_followup(directory, manifest, section, show_html=None):
    site = next(s for s in manifest["sites"] if s["pair_type"] == "operation_transfer")

    def read(table, component):
        with (directory / f"{table}.csv").open() as stream:
            return [r for r in csv.DictReader(stream) if r["pair_type"] == "operation_transfer"
                    and int(r["layer"]) == site["layer"] and r["position"] == site["position"]
                    and r["component"] == component and r.get("stratum", "all") == "all"]

    if section == "matched":
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=.18,
                            subplot_titles=("Cross-language minus within-language", "Desired digit in both target orders"))
        for r in read("contrasts", "residual_post"):
            if r["cohort"] == "eligible" and r["contrast"].startswith("cross_minus_within"):
                label = r["first_direction"].replace("->", "→").upper() + " − " + r["second_direction"].replace("->", "→").upper()
                low, high = (float(r["raw_effect_ci_" + k]) for k in ("low", "high"))
                fig.add_scatter(x=[low, high], y=[label, label], mode="lines", line_color="#5af6ff",
                                showlegend=False, row=1, col=1)
                fig.add_scatter(x=[float(r["mean_raw_effect"])], y=[label], mode="markers",
                                marker=dict(color="#5af6ff", size=11), showlegend=False, row=1, col=1)
        for cohort in ("all", "eligible"):
            rows = [r for r in read("reversals", "residual_post") if r["cohort"] == cohort]
            fig.add_bar(x=[arrow(r) for r in rows], y=[int(r["both_desired_hits"])/int(r["n"]) for r in rows],
                        text=[f"{r['both_desired_hits']}/{r['n']}" for r in rows], textposition="outside",
                        name=cohort.title(), row=1, col=2)
        fig.update_xaxes(title_text="Paired margin difference (logits)", row=1, col=1)
        fig.update_yaxes(tickformat=".0%", range=[0, 1.16], row=1, col=2)
        fig.update_layout(title="Operator residual · descriptive 95% group intervals and reversal success", barmode="group")
    elif section == "heads":
        fig = go.Figure()
        rows = read("directions", "query_head_out")
        for lang in ("en", "id"):
            series = sorted((r for r in rows if r["cohort"] == "eligible" and
                             r["source_language"] == r["target_language"] == lang), key=lambda r: int(r["head"]))
            heads = [int(r["head"]) for r in series]
            fig.add_scatter(x=heads, y=[float(r["mean_raw_effect"]) for r in series], mode="markers",
                            marker=dict(size=11, symbol=["star" if h in site[lang + "_nominated"] else "circle"
                                                        for h in heads]), name=lang.upper()+"→"+lang.upper())
        fig.update_layout(title="Within-language head effects · stars mark Experiment 2B nominations",
                          xaxis_title="Query head", xaxis_dtick=1, yaxis_title="Mean raw effect (logits)")
    else:
        raise ValueError(f"Unknown section {section}")
    save_figure(fig, directory / f"{section}.html", show_html=show_html)
