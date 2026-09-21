"""Generate the two required figures from results JSON (vector PDF, Agg backend)."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
FIGURES = os.path.join(HERE, "..", "figures")
os.makedirs(FIGURES, exist_ok=True)

COMP_LABEL = {"r_deg": r"$r_{deg}$", "r_a": r"$r_a$", "beta": r"$\beta$ (FP)",
              "lambda2": r"$\lambda_2$", "pc": r"$p_c$"}


def fig_sfp_profile(sfp):
    profiles = sfp["single_layer_profiles"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (tname, prof) in zip(axes, profiles.items()):
        comps, Ds, thrs = [], [], []
        for comp in ["r_deg", "r_a", "beta", "lambda2", "pc"]:
            if comp not in prof or "D_phi" not in prof[comp]:
                continue
            d = prof[comp]
            if not np.isfinite(d["D_phi"]):
                continue
            comps.append(COMP_LABEL[comp])
            Ds.append(d["D_phi"])
            thrs.append(d["threshold_95"])
        x = np.arange(len(comps))
        colors = ["#c0392b" if D > t else "#2980b9" for D, t in zip(Ds, thrs)]
        ax.bar(x, Ds, color=colors, alpha=0.85)
        # per-component null 95th-percentile threshold markers
        for xi, t in zip(x, thrs):
            if np.isfinite(t):
                ax.plot([xi - 0.4, xi + 0.4], [t, t], color="black", lw=1.6, ls="--")
        ax.axhline(2.0, color="gray", lw=1.0, ls=":", label=r"$D=2$ ref")
        ax.set_xticks(x)
        ax.set_xticklabels(comps)
        ax.set_ylabel(r"Standardized divergence $D_\phi$")
        ax.set_title(tname.replace("_vs_", "\nvs "), fontsize=9)
        ax.set_yscale("log")
    # legend proxy
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(facecolor="#c0392b", label="FAIL (>null 95%)"),
               Patch(facecolor="#2980b9", label="PASS"),
               Line2D([0], [0], color="black", ls="--", label="null 95th-pct threshold"),
               Line2D([0], [0], color="gray", ls=":", label=r"$D=2$ reference")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Structural-Fidelity Profile: per-component standardized divergence (log scale)",
                 y=0.93, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    out = os.path.join(FIGURES, "sfp_profile.pdf")
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def fig_degree_vs_structure(sfp, baseline):
    """Contrast: degree-distance baseline (KS D-stat) vs max structural divergence."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    targets = [
        ("karate", "karate_vs_gabm_friendship"),
        ("aarhus_facebook", "aarhus_facebook_vs_gabm_friendship"),
    ]
    labels, ks_d, struct_max, struct_comp = [], [], [], []
    for short, key in targets:
        prof = sfp["single_layer_profiles"][key]
        # structural = max D over non-degree-distribution components (beta,lambda2,pc,r_a,r_deg)
        best = (-1, None)
        for comp, d in prof.items():
            if "D_phi" in d and np.isfinite(d["D_phi"]) and d["D_phi"] > best[0]:
                best = (d["D_phi"], comp)
        bkey = key
        labels.append(short)
        ks_d.append(baseline[bkey]["ks_stat"])
        struct_max.append(best[0])
        struct_comp.append(best[1])
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, ks_d, w, label="degree-only baseline (KS D-stat)", color="#7f8c8d")
    ax.bar(x + w / 2, struct_max, w, label="SFP max structural divergence $D_\\phi$",
           color="#c0392b")
    for xi, (sm, sc) in enumerate(zip(struct_max, struct_comp)):
        ax.annotate(sc, (xi + w / 2, sm), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_ylabel("metric value (log scale)")
    ax.set_title("Degree-distribution distance vs. structural divergence\n"
                 "(GABM friendship layer vs. real targets)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIGURES, "degree_vs_structure.pdf")
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    sfp = json.load(open(os.path.join(RESULTS, "sfp_results.json")))
    baseline = json.load(open(os.path.join(RESULTS, "degree_baseline.json")))
    p1 = fig_sfp_profile(sfp)
    p2 = fig_degree_vs_structure(sfp, baseline)
    print("wrote", p1)
    print("wrote", p2)


if __name__ == "__main__":
    main()
