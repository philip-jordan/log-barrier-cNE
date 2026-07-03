import numpy as np
import matplotlib.pyplot as plt


def create_plot(
    name,
    points,
    nash_gaps,
    r_values,
    c_values,
    logbs,
    xs,
    ys,
    vs,
    alpha,
    elev,
    azim,
    z_notation=False,
    ylim=None,
    z_offset=0.05,
    marker_size=3,
    show=False,
    xlabel=r"$x$",
    ylabel=r"$y$",
    zlabel=None,
    single_gap=False,
):
    x_points, y_points = zip(*points)
    z_points = [v + z_offset for v in r_values]

    gap_x = [gx for gx, _ in nash_gaps]
    gap_y = [gy for _, gy in nash_gaps]

    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "axes.labelsize": 20,
            "font.size": 18,
            "legend.fontsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
        }
    )

    fig1 = plt.figure(figsize=(8, 7))
    # computed_zorder=False disables mplot3d's automatic per-collection depth
    # sorting (which otherwise draws the whole opaque surface on top of the whole
    # scatter, hiding the trajectory at many angles) and honors manual zorder
    # instead, so the trajectory is drawn on top of the surface.
    ax1 = fig1.add_subplot(111, projection="3d", computed_zorder=False)

    LOGB_CLEAN = np.copy(logbs)
    nan_mask = np.isnan(LOGB_CLEAN)
    LOGB_CLEAN[nan_mask] = -15  # value for masked regions
    norm = plt.Normalize(vmin=-10, vmax=-0.5)
    colors = plt.cm.viridis(norm(LOGB_CLEAN))
    colors[nan_mask] = [0.8, 0.8, 0.8, 1.0]  # gray for NaN

    ax1.plot_surface(
        xs,
        ys,
        vs,
        facecolors=colors,
        shade=True,
        alpha=1.0,
        rstride=3,
        cstride=3,
        zorder=1,
    )
    ax1.scatter(
        x_points,
        y_points,
        z_points,
        color="red",
        s=marker_size,
        alpha=1.0,
        depthshade=False,
        zorder=10,
    )

    ax1.set_xlabel(xlabel, labelpad=12)
    ax1.set_ylabel(ylabel, labelpad=12)
    if zlabel is not None:
        ax1.set_zlabel(zlabel, labelpad=16, rotation=90)
    ax1.view_init(elev=elev, azim=azim)

    # tight_layout is incompatible with 3D axes and silently drops the z-axis
    # label, so when a zlabel is set we skip it and pad the saved figure instead.
    if zlabel is None:
        plt.tight_layout()
        pad_inches = 0.1
    else:
        pad_inches = 0.9
    fig1.savefig(
        name + "_3d_surface.pdf", bbox_inches="tight", pad_inches=pad_inches, dpi=300
    )
    # When show=True, keep the 3D figure open for interactive rotation (shown at
    # the end of the function) and print the viewing angle when it's closed, so a
    # good elev/azim can be copied back into the script.
    if show:

        def _on_close(_event, ax=ax1):
            print(f"elev={ax.elev:.0f}, azim={ax.azim:.0f}")

        fig1.canvas.mpl_connect("close_event", _on_close)
    else:
        plt.close(fig1)

    fig2 = plt.figure(figsize=(8, 4.5))
    ax2 = fig2.add_subplot(111)

    arg = r"z^{(t)}" if z_notation else r"x^{(t)}"
    if single_gap:
        # Both players' Nash gaps coincide (e.g. symmetric game + diagonal
        # trajectory), so plot a single unsubscripted curve.
        l1 = rf"Nash-Gap$({arg})$"
    else:
        l1 = rf"Nash-Gap$_1({arg})$"
    l2 = rf"Nash-Gap$_2({arg})$"
    c = rf"$c({arg})$"

    (p1,) = ax2.plot(range(len(nash_gaps)), gap_x, label=l1)
    plots = [p1]
    if not single_gap:
        (p2,) = ax2.plot(range(len(nash_gaps)), gap_y, label=l2)
        plots.append(p2)
    ax3 = ax2.twinx()
    (p3,) = ax3.plot(range(len(c_values)), c_values, label=c, color="green")
    (p4,) = ax3.plot(
        range(len(c_values)),
        [alpha] * len(c_values),
        color="red",
        linestyle="--",
        label=r"$\alpha$",
    )
    if ylim is not None:
        ax3.set_ylim(ylim)
    else:
        ax3.set_ylim(0, max(max(c_values), 1 - alpha) * 1.5)

    plots += [p3, p4]
    labels = [p.get_label() for p in plots]

    ax2.set_xlabel(r"$t$")
    gap_ylabel = rf"Nash-Gap$({arg})$" if single_gap else rf"Nash-Gap$_i({arg})$"
    ax2.set_ylabel(gap_ylabel, rotation=90)
    ax3.set_ylabel(rf"$c({arg})$", rotation=90)
    ax2.legend(
        plots,
        labels,
        loc="upper right",
        bbox_to_anchor=(1, 1),
        bbox_transform=ax2.transAxes,
    )

    ax2.grid(True)

    plt.tight_layout()
    fig2.savefig(name + "_nash_gap.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig2)

    if show:
        plt.show()


def create_plot_N(nash_gaps, r_values, c_values, alpha_1, alpha_2):
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "axes.labelsize": 20,
            "font.size": 18,
            "legend.fontsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
        }
    )

    fig2 = plt.figure(figsize=(8, 4.5))
    ax2 = fig2.add_subplot(111)

    l = r"Nash-Gap$(x^{(t)})$"
    c = r"$c(x^{(t)})$"

    (p1,) = ax2.plot(range(len(nash_gaps)), nash_gaps, label=l)
    ax3 = ax2.twinx()

    c_values = np.array(c_values)  # shape (T, 5)
    p_cs = []
    colors = ["limegreen", "darkgreen"]
    for k in range(c_values.shape[1]):
        (p_k,) = ax3.plot(
            range(len(c_values)),
            c_values[:, k],
            label=rf"$c_{k+1}(x^{{(t)}})$",
            color=colors[k % len(colors)],
        )
        p_cs.append(p_k)

    # alpha threshold
    (p_alpha,) = ax3.plot(
        range(len(c_values)),
        [alpha_1] * len(c_values),
        color="orangered",
        linestyle="--",
        label=r"$\alpha_1$",
    )
    (p_alpha_2,) = ax3.plot(
        range(len(c_values)),
        [alpha_2] * len(c_values),
        color="darkred",
        linestyle="--",
        label=r"$\alpha_2$",
    )

    # set ylim based on all values
    ax3.set_ylim(0, 7.5)

    # collect handles and labels
    plots = [p1] + p_cs + [p_alpha, p_alpha_2]
    labels = [p.get_label() for p in plots]

    ax2.set_xlabel(r"$t$")
    ax2.set_ylabel(r"Nash-Gap$(x^{(t)})$", rotation=90)
    ax3.set_ylabel(r"$c_i(x^{(t)})$", rotation=90)
    ax2.legend(
        plots,
        labels,
        loc="upper right",
        bbox_to_anchor=(1, 0.94),
        bbox_transform=ax2.transAxes,
    )

    ax2.grid(True)

    plt.tight_layout()
    fig2.savefig("routing_nash_gap.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig2)
