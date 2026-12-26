"""Shared synthwave palette and opt-in Matplotlib styling."""
# Grid Colors
background_color = '#241b2f'
axes_background_color = '#2b213a'
text_color = '#f8f8f2'
edge_color = '#e5e5e5'
grid_color = '#7a6fa4'

synth_pink = '#f92aad'
synth_cyan = '#08f7fe'
synth_yellow = '#f5d300'
synth_green = '#00ff9f'
synth_orange = '#ff5f1f'
synth_red = '#ff334f'
synth_magenta = '#c74ded'
synth_blue = '#4d4add'
synth_purple = '#7b2cf3'
synth_lime = '#b1fc52'
synth_dark = '#4A3665'

synth_colors = (synth_pink, synth_cyan, synth_yellow, synth_green, synth_orange,
                synth_red, synth_magenta, synth_blue, synth_purple, synth_lime, synth_dark)


def matplotlib_style():
    """Return an rc_context for use with a with statement."""
    from matplotlib import rc_context, cycler

    rcParams = {"axes.prop_cycle": cycler(color=synth_colors)}
    # Set figure and axes backgrounds
    rcParams['figure.facecolor'] = background_color
    rcParams['axes.facecolor'] = axes_background_color
    rcParams['figure.edgecolor'] = background_color

    # Set text, labels, and ticks colors
    rcParams['text.color'] = text_color
    rcParams['axes.labelcolor'] = text_color
    rcParams['xtick.color'] = text_color
    rcParams['ytick.color'] = text_color

    # Set axes edge color
    rcParams['axes.edgecolor'] = edge_color

    # Set grid properties for a retro feel
    rcParams['grid.color'] = grid_color
    rcParams['grid.linestyle'] = ':'
    rcParams['axes.grid'] = True

    # Fonts & aesthetics
    rcParams['font.family'] = 'DejaVu Sans'
    rcParams['font.size'] = 12
    rcParams['axes.titleweight'] = 'bold'
    rcParams['axes.labelweight'] = 'bold'
    rcParams['axes.titlepad'] = 12
    rcParams['axes.spines.top'] = False
    rcParams['axes.spines.right'] = False

    return rc_context(rcParams)


# Glow Aesthetic
def add_line_glow(ax, n_glow_lines=8, alpha_base=0.05, linewidth_growth=1.4):
    """Adds a neon glow effect to all lines in the given axes."""
    for line in ax.get_lines():
        x = line.get_xdata()
        y = line.get_ydata()
        color = line.get_color()
        lw = line.get_linewidth()

        # Draw progressively thicker, transparent lines underneath
        for i in range(1, n_glow_lines + 1):
            ax.plot(x, y,
                    color=color,
                    linewidth=lw + (i * linewidth_growth),
                    alpha=alpha_base * (0.9**i),
                    zorder=line.get_zorder() - (0.1 * i)) # Keep glow strictly behind the main line

def add_bar_glow(ax, n_glow_lines=10, alpha_base=0.05, linewidth_growth=1.6):
    """Adds a neon glow effect to bars by drawing underlying transparent rectangles."""

    from matplotlib import patches

    original_bars = list(ax.patches)

    for bar in original_bars:
        # Extract the geometry and properties of the original bar
        x = bar.get_x()
        y = bar.get_y()
        width = bar.get_width()
        height = bar.get_height()

        # Get the RGB color, ignoring original alpha
        color = bar.get_facecolor()[:3]
        lw = bar.get_linewidth()
        zorder = bar.get_zorder()

        # Draw progressively thicker, transparent outlines underneath
        for i in range(1, n_glow_lines + 1):
            glow_bar = patches.Rectangle(
                (x, y), width, height,
                linewidth=lw + (i * linewidth_growth),
                edgecolor=color,   # The glow comes from a thick, colored edge
                facecolor='none',  # The inside must be empty so alphas don't stack weirdly
                alpha=alpha_base * (0.9**i),
                zorder=zorder - (0.1 * i) # Keep glow strictly behind the main bar
            )
            ax.add_patch(glow_bar)

def add_boxplot_glow(bp_dict, n_glow_lines=10, alpha_base=0.03, linewidth_growth=1.3):
    """Adds a neon glow effect to all components of a boxplot dictionary."""

    from matplotlib import patheffects as path_effects

    elements_to_glow = ['boxes', 'whiskers', 'caps', 'medians']

    for element in elements_to_glow:
        for item in bp_dict[element]:
            # Get the color. Lines use get_color(), Patches use get_edgecolor()
            if hasattr(item, 'get_color'):
                color = item.get_color()
            else:
                color = item.get_edgecolor()

            base_lw = item.get_linewidth()

            # Build the path effects from widest/lightest to narrowest/darkest
            effects = []
            for i in range(n_glow_lines, 0, -1):
                lw = base_lw + (i * linewidth_growth)
                alpha = alpha_base * (0.9 ** i)

                effects.append(
                    path_effects.Stroke(linewidth=lw, foreground=color, alpha=alpha)
                )

            # Append the original normal item on top
            effects.append(path_effects.Normal())

            # Apply the combined effects
            item.set_path_effects(effects)
