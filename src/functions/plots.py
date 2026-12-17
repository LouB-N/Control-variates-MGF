import matplotlib.pyplot as plt
import os
plt.set_loglevel("ERROR")


def plot_var_ratio(ratios, theory, u_lists, bounds, scenarios, N_dict, filename, asymp_limits, zoom_only=True):
    ylims = {"full range": {"equal": (0.35, None), "diff": (0.5, None)}, "zoom": {"equal": (0.45, 1.05), "diff": (0.55, 1.15)}}
    rows = [("log", "full range"), ("linear", "zoom")][int(zoom_only):]
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 4), dpi=300, sharex="col", squeeze=False)
    styles = [{"color": "blue", "sty1": (0,(2,1)), "sty2": (0,(4,2)), "marker": None}, {"color": "orange", "sty1": (0,(4,1,1,1)), "sty2": (0,(5,3,1,3)), "marker": None}]
    for row, (yscale, tag) in enumerate(rows):
        for ax, (name, (evi_t, evi_s)) in zip(axes[row], scenarios.items()):
            for (n, ratio), st in zip(ratios[name].items(), styles):
                ax.plot(u_lists[name], ratio, label=rf"$n={n}$, $n_{{tot}}={n + N_dict[n]}$", color=st["color"], linestyle=st["sty1"])
                ax.axvline(bounds[name][n], color=st["color"], linestyle=st["sty2"], label=rf"Condition (7) $=1$, $N={N_dict[n]}$")
            ax.plot(u_lists[name], theory[name], color="black", label=r"$\rho_u$")
            ax.axhline(asymp_limits[name], color="red", linestyle=(0,(5,3,1,3,1,3)), label=r"$\rho_\infty$")
            ax.axhline(1, color="gray", linestyle=":", alpha=0.5)
            ax.set_xscale("log")
            ax.set_yscale(yscale)
            ax.set_ylim(*ylims[tag][name])
            ax.set_xlim((u_lists[name][0], u_lists[name][-1]))
            if row == 0:
                ax.set_title(rf"$\gamma^T = \gamma^S = {evi_t}$" if name == "equal" else rf"$\gamma^T = {evi_t}, \gamma^S = {evi_s}$")
            if row == len(rows) - 1:
                ax.set_xlabel(r"$u$")
        axes[row, 0].set_ylabel(r"$\mathrm{Var}(\hat{M}_n^{ACV}) / \mathrm{Var}(\hat{M}_{n_{tot}})$" + (f"\n({tag})" if not zoom_only else ""))
    fig.tight_layout()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, handlelength=3)
    os.makedirs("results", exist_ok=True) # create folder results if necessary
    plt.savefig(os.path.join("results", f"{filename}.png"), bbox_inches="tight")
    plt.savefig(os.path.join("results", f"{filename}.eps"), bbox_inches="tight")