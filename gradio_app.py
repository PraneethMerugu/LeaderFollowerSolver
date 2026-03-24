"""
Gradio UI for 1D & 2D Leader-Follower Cancer Invasion PDE Solvers.

Launch:  python gradio_app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import gradio as gr
import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import jax
import jax.numpy as jnp
import time

# ── Import solvers ────────────────────────────────────────────────────────────
from jax_solver import solver_1D, solver_2D

# =============================================================================
# 1D SOLVER WRAPPER
# =============================================================================

def run_1d_solver(a, delta, d, gamma, g, eta, M, L, t_end, save_every, progress=gr.Progress()):
    """Run the 1D solver and return a matplotlib figure + stats string."""
    progress(0, desc="Building physics & JIT-compiling…")

    params = solver_1D.PDEParameters(
        a=a, delta=delta, d=d, gamma=gamma, g=g, eta=eta
    )
    M = int(M)
    save_every = int(save_every)

    t_start = time.time()
    solution, x_nodes, physics = solver_1D.solve_adaptive(
        params, M, L, t_end, save_every=save_every
    )
    t_solve = time.time() - t_start

    progress(0.8, desc="Rendering plots…")

    # --- Build evolution figure (mirrors plot_evolution but returns fig) ---
    n_snapshots = min(6, save_every)
    n_states = len(solution.ts)
    indices = np.linspace(0, n_states - 1, n_snapshots, dtype=int)

    rows = (n_snapshots + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(15, 5 * rows))
    axes = axes.flatten()

    for idx, i in enumerate(indices):
        state_i = jax.tree_util.tree_map(lambda arr: arr[i], solution.ys)
        solver_1D.plot_snapshot(state_i, x_nodes, solution.ts[i], physics, ax=axes[idx])

    for idx in range(len(indices), len(axes)):
        axes[idx].axis("off")
    fig.suptitle("1D Leader-Follower Evolution", fontsize=16, fontweight="bold")
    plt.tight_layout()

    # --- Stats ---
    stats = (
        f"✅ Solve completed in {t_solve:.2f}s\n"
        f"Final time:     {float(solution.ts[-1]):.6f}\n"
        f"Steps taken:    {int(solution.stats['num_steps'])}\n"
        f"Accepted steps: {int(solution.stats['num_accepted_steps'])}\n"
        f"Result code:    {solution.result}"
    )

    return fig, stats


# =============================================================================
# 2D SOLVER WRAPPER
# =============================================================================

def run_2d_solver(a, delta, d, gamma, g, eta_y, Nx, Ny, Lx, Ly, t_end, save_every, progress=gr.Progress()):
    """Run the 2D solver and return a matplotlib figure + stats string."""
    progress(0, desc="Building 2D physics & JIT-compiling…")

    params = solver_2D.PDEParameters(
        a=a, delta=delta, d=d, gamma=gamma, g=g, eta_y=eta_y
    )
    Nx, Ny, save_every = int(Nx), int(Ny), int(save_every)

    t_start = time.time()
    solution, x_nodes, y_nodes, physics = solver_2D.solve_adaptive_2d(
        params, Nx, Ny, Lx, Ly, t_end, save_every=save_every
    )
    t_solve = time.time() - t_start

    progress(0.8, desc="Rendering 2D contour plots…")

    # --- Build evolution figure ---
    n_snapshots = min(6, save_every)
    n_states = len(solution.ts)
    indices = np.linspace(0, n_states - 1, n_snapshots, dtype=int)

    fig, axes = plt.subplots(n_snapshots, 2, figsize=(12, 5 * n_snapshots))
    if n_snapshots == 1:
        axes = np.array([axes])

    for idx, i in enumerate(indices):
        state_i = jax.tree_util.tree_map(lambda arr: arr[i], solution.ys)
        ax_leader = axes[idx, 0]
        ax_follower = axes[idx, 1]
        solver_2D.plot_snapshot_2d(state_i, x_nodes, y_nodes, solution.ts[i], physics, ax_leader=ax_leader, ax_follower=ax_follower)

    fig.suptitle("2D Leader and Follower Density Evolution", fontsize=16, fontweight="bold")
    plt.tight_layout()

    # --- Stats ---
    stats = (
        f"✅ 2D Solve completed in {t_solve:.2f}s\n"
        f"Final time:     {float(solution.ts[-1]):.6f}\n"
        f"Steps taken:    {int(solution.stats['num_steps'])}\n"
        f"Accepted steps: {int(solution.stats['num_accepted_steps'])}\n"
        f"Result code:    {solution.result}"
    )

    return fig, stats


# =============================================================================
# GRADIO INTERFACE
# =============================================================================

STYLES = """
.gr-button-primary {font-weight: 700 !important;}
"""

def build_pde_controls(is_2d=False):
    """Shared PDE parameter controls. Returns a list of Gradio components."""
    with gr.Group():
        gr.Markdown("### PDE Parameters")
        a     = gr.Slider(0.1, 2.0,  value=0.44,   step=0.01, label="a  (time-scale)")
        delta = gr.Slider(0.1, 5.0,  value=1.377,  step=0.01, label="δ  (leader diffusion)")
        d     = gr.Slider(0.1, 5.0,  value=1.377,  step=0.01, label="d  (follower diffusion)")
        gamma = gr.Slider(0.0, 3.0,  value=0.6048, step=0.01, label="γ  (leader self-aggregation)")
        g     = gr.Slider(0.0, 3.0,  value=1.1772, step=0.01, label="g  (follower self-aggregation)")
        eta_label = "η_y (chemotaxis, y-only)" if is_2d else "η  (chemotaxis)"
        eta   = gr.Slider(0.0, 30.0, value=10.0,   step=0.5,  label=eta_label)
    return [a, delta, d, gamma, g, eta]


def build_app():
    with gr.Blocks(
        title="SIMA Solver – Cancer Invasion PDE Explorer",
    ) as app:
        gr.Markdown(
            "# 🧬 SIMA Solver\n"
            "### Interactive Leader-Follower Cancer Invasion PDE Explorer\n"
            "Adjust parameters and run the Matrix-Free IMEX solver powered by JAX + Diffrax."
        )

        # ── 1D Tab ────────────────────────────────────────────────────────
        with gr.Tab("1D Solver"):
            with gr.Row():
                with gr.Column(scale=1):
                    pde_1d = build_pde_controls(is_2d=False)

                    with gr.Group():
                        gr.Markdown("### Grid & Time")
                        M_input     = gr.Slider(50, 500, value=200, step=10, label="M (grid points)")
                        L_input     = gr.Number(value=1.0, label="L (domain length)")
                        t_end_1d    = gr.Number(value=0.0122, label="t_end")
                        save_ev_1d  = gr.Slider(4, 40, value=20, step=1, label="save_every (# snapshots)")

                    run_btn_1d = gr.Button("🚀 Run 1D Solver", variant="primary", size="lg")

                with gr.Column(scale=2):
                    plot_1d  = gr.Plot(label="Evolution Plot")
                    stats_1d = gr.Textbox(label="Solver Stats", lines=5, interactive=False)

            run_btn_1d.click(
                fn=run_1d_solver,
                inputs=pde_1d + [M_input, L_input, t_end_1d, save_ev_1d],
                outputs=[plot_1d, stats_1d],
            )

        # ── 2D Tab ────────────────────────────────────────────────────────
        with gr.Tab("2D Solver"):
            with gr.Row():
                with gr.Column(scale=1):
                    pde_2d = build_pde_controls(is_2d=True)

                    with gr.Group():
                        gr.Markdown("### Grid & Time")
                        Nx_input    = gr.Slider(10, 128, value=40, step=2, label="Nx (x grid points)")
                        Ny_input    = gr.Slider(10, 128, value=40, step=2, label="Ny (y grid points)")
                        Lx_input    = gr.Number(value=1.0, label="Lx (x domain)")
                        Ly_input    = gr.Number(value=1.0, label="Ly (y domain)")
                        t_end_2d    = gr.Number(value=0.005, label="t_end")
                        save_ev_2d  = gr.Slider(4, 40, value=6, step=1, label="save_every (# snapshots)")

                    run_btn_2d = gr.Button("🚀 Run 2D Solver", variant="primary", size="lg")

                with gr.Column(scale=2):
                    plot_2d  = gr.Plot(label="2D Evolution Plot")
                    stats_2d = gr.Textbox(label="Solver Stats", lines=5, interactive=False)

            run_btn_2d.click(
                fn=run_2d_solver,
                inputs=pde_2d + [Nx_input, Ny_input, Lx_input, Ly_input, t_end_2d, save_ev_2d],
                outputs=[plot_2d, stats_2d],
            )

    return app


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    app = build_app()
    app.launch(
        share=False,
        inbrowser=True,
        css=STYLES,
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"),
    )
