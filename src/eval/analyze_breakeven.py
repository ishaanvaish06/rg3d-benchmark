import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

METHODS = ["long_context", "vector_rag", "dsp_graphrag", "full_graphrag"]
METHOD_COLORS = {
    "long_context": "#3b82f6",
    "vector_rag": "#10b981",
    "dsp_graphrag": "#f59e0b",
    "full_graphrag": "#ef4444",
}


def analyze_breakeven(
    results_path: str | Path = "results/results.csv",
    diagram_path: str | Path = "results/breakeven_phase_diagram.png",
    cost_model_path: str | Path = "results/cost_model.json",
) -> dict:
    df = pd.read_csv(results_path)
    methods = [m for m in METHODS if m in set(df["method"])]
    if not methods:
        methods = sorted(df["method"].unique().tolist())

    grouped = df.groupby("method", as_index=False).agg(
        C_index=("index_tokens", "mean"),
        C_update=("update_tokens", "mean"),
        C_query=("query_tokens", "mean"),
        mean_accuracy=("correct", "mean"),
        mean_stale_rate=("stale_evidence", "mean"),
    )

    by_method = {}
    for _, row in grouped.iterrows():
        m = row["method"]
        by_method[m] = {
            "C_index": float(row["C_index"]),
            "C_update": float(row["C_update"]),
            "C_query": float(row["C_query"]),
            "mean_accuracy": float(row["mean_accuracy"]),
            "mean_stale_rate": float(row["mean_stale_rate"]),
        }

    by_q_type = {}
    if "q_type" in df.columns:
        for q_type, sub in df.groupby("q_type"):
            q_grouped = sub.groupby("method", as_index=False).agg(
                C_query=("query_tokens", "mean"),
                mean_accuracy=("correct", "mean"),
            )
            by_q_type[str(q_type)] = {
                r["method"]: {
                    "C_query": float(r["C_query"]),
                    "mean_accuracy": float(r["mean_accuracy"]),
                }
                for _, r in q_grouped.iterrows()
            }

    q_vals = np.geomspace(10, 10000, 200)
    delta_vals = np.linspace(0, 500, 200)
    q_grid, d_grid = np.meshgrid(q_vals, delta_vals)

    costs = np.stack(
        [
            by_method[m]["C_index"] + d_grid * by_method[m]["C_update"] + q_grid * by_method[m]["C_query"]
            for m in methods
        ],
        axis=0,
    )
    winner_idx = np.argmin(costs, axis=0)

    cmap = ListedColormap([METHOD_COLORS.get(m, "#6b7280") for m in methods])
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    ax.pcolormesh(q_vals, delta_vals, winner_idx, cmap=cmap, shading="auto", vmin=0, vmax=len(methods) - 1, alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlim(10, 10000)
    ax.set_ylim(0, 500)
    ax.set_xlabel("Query Volume (Q)")
    ax.set_ylabel("Document Churn Events (delta)")
    ax.set_title("RG3-D Lifecycle Cost Phase Diagram (Lowest-Cost Architecture)")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.4)

    legend_handles = [Patch(facecolor=METHOD_COLORS.get(m, "#6b7280"), label=m) for m in methods]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True)

    diagram_out = Path(diagram_path)
    diagram_out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(diagram_out)
    plt.close(fig)

    cost_model = {
        "methods": methods,
        "by_method": by_method,
        "by_q_type": by_q_type,
        "grid": {"q_min": 10, "q_max": 10000, "delta_min": 0, "delta_max": 500},
    }
    model_out = Path(cost_model_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    model_out.write_text(json.dumps(cost_model, indent=2), encoding="utf-8")
    return cost_model


if __name__ == "__main__":
    analyze_breakeven()
