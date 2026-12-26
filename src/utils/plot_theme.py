"""Plotly styling shared by inline figures and standalone result files."""
from plotly import graph_objects as go

from . import plot_colors as palette

DIVERGING = [palette.synth_pink, palette.axes_background_color, palette.synth_cyan]


def save_figure(fig, path):
    axis = dict(gridcolor=palette.grid_color, griddash="dot", linecolor=palette.edge_color,
                zerolinecolor=palette.edge_color)
    fig.update_layout(template="plotly_dark", paper_bgcolor=palette.background_color,
                      plot_bgcolor=palette.axes_background_color, colorway=palette.synth_colors,
                      font=dict(color=palette.text_color, family="DejaVu Sans, sans-serif", size=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    # Scope SVG glow to marks so labels, heatmap cells and hover targets stay sharp.
    style = """<style>
.synthwave .scatterlayer .js-line, .synthwave .barlayer .point path {
    filter: drop-shadow(0 0 3px currentColor);
}
</style>"""
    script = """
    const plot = document.getElementById('{plot_id}');
    function glow() {
        plot.querySelectorAll('.js-line, .barlayer .point path').forEach(mark => {
            const style = getComputedStyle(mark);
            mark.style.color = mark.matches('.js-line') ? style.stroke : style.fill;
        });
    }
    glow();
    plot.on('plotly_afterplot', glow);
    """
    html = style + '<div class="synthwave">' + fig.to_html(
        full_html=False, include_plotlyjs=True, post_script=script) + '</div>'
    path.write_text('<!doctype html><html><head><meta charset="utf-8"></head><body>' +
                    html + '</body></html>', encoding="utf-8")
    return html


def baseline_figure(accuracy, title):
    fig = go.Figure()
    for language, suffix, color in (("English", "english", palette.synth_pink),
                                    ("Indonesian", "indo", palette.synth_cyan)):
        fig.add_bar(name=language, x=["Source", "Target"], marker_color=color,
                    y=[accuracy[f"{role}_{suffix}"] for role in ("source", "target")])
    fig.update_layout(title=title, barmode="group", yaxis_title="Parsed answer accuracy")
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    return fig
