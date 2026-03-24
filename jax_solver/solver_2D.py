"""
Robust 2D Leader-Follower PDE Solver 
Using Spectral-FFT Preconditioning inside Matrix-Free IMEX

Features:
- CancerInvasionState 2D PyTree architecture
- CancerInvasionPhysics 2D Equinox Module architecture
- FFT Block-Diagonal Physics Preconditioning (O(N log N) grid stiffness inversion)
- L-Stable KenCarp4 IMEX Timestepping
- PID Adaptive Step Controller
"""

import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax
import lineax as lx
from tridiax import stone_solve
import optimistix as optx
import time
from dataclasses import dataclass
import warnings
import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class PDEParameters:
    a: float = 0.44
    delta: float = 1.377
    d: float = 1.377
    gamma: float = 0.6048
    g: float = 1.1772
    eta_y: float = 10.0  # Chemotaxis only occurs along Y axis

class CancerInvasionState(eqx.Module):
    """The PyTree State vector passed to the Diffrax step engine representing 2D Fields."""
    rho: jnp.ndarray
    f: jnp.ndarray

class CancerInvasionPhysics(eqx.Module):
    """Configuration and 2D methods for physics solving."""
    Nx: int = eqx.field(static=True)
    Ny: int = eqx.field(static=True)
    Lx: float = eqx.field(static=True)
    Ly: float = eqx.field(static=True)
    dx: float = eqx.field(static=True)
    dy: float = eqx.field(static=True)
    
    a: jnp.ndarray
    delta: jnp.ndarray
    d: jnp.ndarray
    gamma: jnp.ndarray
    g: jnp.ndarray
    eta_y: jnp.ndarray

    def __init__(self, params: PDEParameters, Nx: int, Ny: int, Lx: float, Ly: float):
        self.Nx = Nx
        self.Ny = Ny + 2  # Mixed/Dirichlet boundaries on Y need ghost rows
        self.Lx = Lx
        self.Ly = Ly
        self.dx = Lx / Nx
        self.dy = Ly / Ny
        
        self.a = jnp.array(params.a)
        self.delta = jnp.array(params.delta)
        self.d = jnp.array(params.d)
        self.gamma = jnp.array(params.gamma)
        self.g = jnp.array(params.g)
        self.eta_y = jnp.array(params.eta_y)

    def evaluate_explicit(self, t, state: CancerInvasionState, args):
        rho = state.rho
        f = state.f
        
        # Chemotaxis occurs ONLY in Y-direction: -eta_y * d(rho)/dy
        # We only evaluate the interior rows: [:, 1:-1]
        rho_y_bot = rho[:, :-2]
        rho_y_top = rho[:, 2:]
        
        adv_y = -self.eta_y * (rho_y_top - rho_y_bot) / (2 * self.dy)
        
        rhs_rho = jnp.zeros_like(rho)
        rhs_rho = rhs_rho.at[:, 1:-1].set(adv_y / self.a)
        
        rhs_f = jnp.zeros_like(f)
        return CancerInvasionState(rho=rhs_rho, f=rhs_f)

    def evaluate_implicit(self, t, state: CancerInvasionState, args):
        rho = state.rho
        f = state.f
        
        # --- Y-Axis slices (Interior lines only: 1 to -1) ---
        rho_y_bot, rho_y_mid, rho_y_top = rho[:, :-2], rho[:, 1:-1], rho[:, 2:]
        f_y_bot, f_y_mid, f_y_top = f[:, :-2], f[:, 1:-1], f[:, 2:]
        
        rho_yy = (rho_y_top - 2*rho_y_mid + rho_y_bot) / self.dy**2
        f_yy = (f_y_top - 2*f_y_mid + f_y_bot) / self.dy**2
        
        rho_y = (rho_y_top - rho_y_bot) / (2 * self.dy)
        f_y = (f_y_top - f_y_bot) / (2 * self.dy)
        
        # --- X-Axis slices (Periodic full wrap across Nx) ---
        # Note: We extract the interior Y-band so shapes natively match the Y terms
        rho_mid = rho[:, 1:-1]
        f_mid = f[:, 1:-1]
        
        rho_x_left = jnp.roll(rho_mid, 1, axis=0)
        rho_x_right = jnp.roll(rho_mid, -1, axis=0)
        f_x_left = jnp.roll(f_mid, 1, axis=0)
        f_x_right = jnp.roll(f_mid, -1, axis=0)
        
        rho_xx = (rho_x_right - 2*rho_mid + rho_x_left) / self.dx**2
        f_xx = (f_x_right - 2*f_mid + f_x_left) / self.dx**2
        
        rho_x = (rho_x_right - rho_x_left) / (2 * self.dx)
        f_x = (f_x_right - f_x_left) / (2 * self.dx)
        
        # --- Combine Physics for all 2D Nodes ---
        lap_rho = rho_xx + rho_yy
        lap_f = f_xx + f_yy
        
        grad_rho_sq = rho_x**2 + rho_y**2
        grad_f_sq = f_x**2 + f_y**2
        grad_cross = rho_x * f_x + rho_y * f_y
        
        leader_diff = self.delta * lap_rho
        leader_self = -self.gamma * (rho_mid * lap_rho + grad_rho_sq)
        leader_cross = -(rho_mid * lap_f + grad_cross)
        
        rhs_rho = jnp.zeros_like(rho)
        rhs_rho = rhs_rho.at[:, 1:-1].set((leader_diff + leader_self + leader_cross) / self.a)
        
        follower_diff = self.d * lap_f
        follower_self = -self.g * (f_mid * lap_f + grad_f_sq)
        follower_cross = -(f_mid * lap_rho + grad_cross)
        
        rhs_f = jnp.zeros_like(f)
        rhs_f = rhs_f.at[:, 1:-1].set((follower_diff + follower_self + follower_cross) / self.a)
        
        # --- Boundaries (Applied strictly across the Y dimensional rows) ---
        # Bottom boundary (y=0): Mixed No-Flux algebraically
        target_rho_bot = rho[:, 2] - (2 * self.dy * self.eta_y * rho[:, 1]) / (self.delta - self.gamma * rho[:, 1])
        rhs_rho = rhs_rho.at[:, 0].set(-1e6 * (rho[:, 0] - target_rho_bot))
        rhs_f = rhs_f.at[:, 0].set(-1e6 * (f[:, 0] - f[:, 2]))
        
        # Top boundary (y=L): Dirichlet zeros
        rhs_rho = rhs_rho.at[:, -1].set(-1e6 * rho[:, -1])
        rhs_f = rhs_f.at[:, -1].set(-1e6 * f[:, -1])
        
        return CancerInvasionState(rho=rhs_rho, f=rhs_f)

# =============================================================================
# MATRIX-FREE SPECTRAL-PHYSICS PRECONDITIONER
# =============================================================================

def build_2d_fft_preconditioner(physics: CancerInvasionPhysics, dt_ref: float = 0.001):
    Nx = physics.Nx
    Ny = physics.Ny
    Nk = Nx // 2 + 1  # Unique rfft modes for real input
    
    def apply_P(state_vec: CancerInvasionState):
        m = jnp.arange(Nk)
        lambda_m = 2.0 * (jnp.cos(2.0 * jnp.pi * m / Nx) - 1.0) / physics.dx**2
        
        D_rho = physics.delta / physics.a
        diff_factor_rho = dt_ref * D_rho
        
        diag_rho = 1.0 - diff_factor_rho * lambda_m + 2.0 * diff_factor_rho / physics.dy**2
        off_rho_val = -diff_factor_rho / physics.dy**2
        
        D_f = physics.d / physics.a
        diff_factor_f = dt_ref * D_f
        
        diag_f = 1.0 - diff_factor_f * lambda_m + 2.0 * diff_factor_f / physics.dy**2
        off_f_val = -diff_factor_f / physics.dy**2
        
        diag_rho_mat = jnp.repeat(diag_rho[:, None], Ny, axis=1)
        off_rho_mat  = jnp.full((Nk, Ny - 1), off_rho_val)
        
        diag_f_mat = jnp.repeat(diag_f[:, None], Ny, axis=1)
        off_f_mat  = jnp.full((Nk, Ny - 1), off_f_val)
        
        diag_rho_mat = diag_rho_mat.at[:, 0].set(1.0).at[:, -1].set(1.0)
        off_upper_rho = off_rho_mat.at[:, 0].set(0.0)
        off_lower_rho = off_rho_mat.at[:, -1].set(0.0)
        
        diag_f_mat = diag_f_mat.at[:, 0].set(1.0).at[:, -1].set(1.0)
        off_upper_f = off_f_mat.at[:, 0].set(0.0)
        off_lower_f = off_f_mat.at[:, -1].set(0.0)
        
        def batched_solve(diag, lower, upper, vec_complex):
            re_solved = jax.vmap(stone_solve)(lower, diag, upper, vec_complex.real)
            im_solved = jax.vmap(stone_solve)(lower, diag, upper, vec_complex.imag)
            return re_solved + 1j * im_solved

        rho_hat = jnp.fft.rfft(state_vec.rho, axis=0)
        f_hat   = jnp.fft.rfft(state_vec.f, axis=0)
        
        rho_hat_solved = batched_solve(diag_rho_mat, off_lower_rho, off_upper_rho, rho_hat)
        f_hat_solved   = batched_solve(diag_f_mat, off_lower_f, off_upper_f, f_hat)
        
        rho_solved = jnp.fft.irfft(rho_hat_solved, n=Nx, axis=0)
        f_solved   = jnp.fft.irfft(f_hat_solved, n=Nx, axis=0)
        
        return CancerInvasionState(rho=rho_solved, f=f_solved)
    
    P_inv = lx.FunctionLinearOperator(
        apply_P, 
        jax.eval_shape(lambda: CancerInvasionState(rho=jnp.zeros((Nx, Ny)), f=jnp.zeros((Nx, Ny)))),
        tags=lx.positive_semidefinite_tag
    )
    return P_inv

class PreconditionedGMRES(lx.AbstractLinearSolver):
    solver: lx.AbstractLinearSolver
    P_inv: lx.AbstractLinearOperator
    
    def __init__(self, physics: CancerInvasionPhysics):
        self.solver = lx.GMRES(rtol=1e-3, atol=1e-3, restart=7)
        self.P_inv = build_2d_fft_preconditioner(physics)

    def init(self, operator, options):
        my_options = {"preconditioner": self.P_inv}
        if options is not None: my_options.update(options)
        return self.solver.init(operator, my_options)
        
    def compute(self, state, vector, options):
        my_options = {"preconditioner": self.P_inv}
        if options is not None: my_options.update(options)
        return self.solver.compute(state, vector, my_options)

    def allow_dependent_columns(self, operator): return self.solver.allow_dependent_columns(operator)
    def allow_dependent_rows(self, operator): return self.solver.allow_dependent_rows(operator)
    def conj(self, state, options): return self.solver.conj(state, {"preconditioner": self.P_inv, **(options or {})})
    def transpose(self, state, options): return self.solver.transpose(state, {"preconditioner": self.P_inv, **(options or {})})

# =============================================================================
# INITIAL CONDITIONS & EVENT HOOKS
# =============================================================================

def generate_2d_ic(Nx, Ny, Lx, Ly, h_rho=0.1, h_f=0.4, dtype=jnp.float32):
    """
    rho(x,y,0) = 0.1(1 - tanh((y-0.1)/0.05))
    f(x,y,0)   = 0.4(1 - tanh((y-0.1)/0.05))
    """
    h_rho_dyn = jnp.array(h_rho, dtype=dtype)
    h_f_dyn = jnp.array(h_f, dtype=dtype)
    
    x = jnp.linspace(0, Lx, Nx, endpoint=False, dtype=dtype)
    y = jnp.linspace(-Ly/Ny, Ly + Ly/Ny, Ny + 2, dtype=dtype)
    
    X, Y = jnp.meshgrid(x, y, indexing='ij') 
    
    ic_func = lambda Y_val, h: h * (1 - jnp.tanh((Y_val - 0.1) / 0.05))
    
    rho = ic_func(Y, h_rho_dyn)
    f = ic_func(Y, h_f_dyn)
    
    rho = rho.at[:, 0].set(rho[:, 2]).at[:, -1].set(0.0)
    f = f.at[:, 0].set(f[:, 2]).at[:, -1].set(0.0)
    
    return CancerInvasionState(rho=rho, f=f), x, y[1:-1]

def blowup_condition(t, y, args, **kwargs):
    physics = args
    
    D_eff_rho = physics.delta - physics.gamma * y.rho
    D_eff_f = physics.d - physics.g * y.f
    
    return jnp.any(D_eff_rho < 0) | jnp.any(D_eff_f < 0)

# =============================================================================
# MAIN SOLVER ENGINE
# =============================================================================

@eqx.filter_jit
def _solve_core_2d(physics: CancerInvasionPhysics, y0: CancerInvasionState,
                  t_end: float, save_ts: jnp.ndarray):
    """Pure JIT-compiled 2D solver core. No print/time side effects."""
    terms = diffrax.MultiTerm(
        diffrax.ODETerm(physics.evaluate_explicit),
        diffrax.ODETerm(physics.evaluate_implicit)
    )
    
    solver = diffrax.KenCarp4(
        root_finder=optx.Newton(
            rtol=1e-5, atol=1e-5,
            linear_solver=PreconditionedGMRES(physics)
        )
    )
    
    event = diffrax.Event(blowup_condition)
    stepsize_controller = diffrax.PIDController(rtol=1e-4, atol=1e-4)
    saveat = diffrax.SaveAt(ts=save_ts)
    
    return diffrax.diffeqsolve(
        terms=terms,
        solver=solver,
        t0=0.0,
        t1=t_end,
        dt0=1e-5,
        y0=y0,
        args=physics,
        saveat=saveat,
        stepsize_controller=stepsize_controller,
        event=event,
        max_steps=10_000
    )

def solve_adaptive_2d(params: PDEParameters, Nx: int, Ny: int, Lx: float, Ly: float, t_end: float, save_every: int = 10):
    """Thin wrapper: Python-level setup + timing. JIT-compiled core reuses trace for same grid."""
    physics = CancerInvasionPhysics(params, Nx, Ny, Lx, Ly)
    y0, x_nodes, y_nodes = generate_2d_ic(Nx, Ny, Lx, Ly)
    
    # Force dynamic JAX arrays to prevent baking float values into trace
    t_end_dyn = jnp.array(t_end)
    save_ts_dyn = jnp.array(jnp.linspace(0.0, t_end, save_every))
    
    print("🚀 Firing up 2D Matrix-Free Spectral-IMEX Solver...")
    t_start = time.time()
    
    solution = _solve_core_2d(physics, y0, t_end_dyn, save_ts_dyn)
    solution.ys.rho.block_until_ready()
    
    t_solve = time.time() - t_start
    print(f"✅ 2D Solve complete in {t_solve:.2f}s!")
    print(f"🎯 2D Simulation ended! Result Code: {solution.result}")
        
    return solution, x_nodes, y_nodes, physics

# =============================================================================
# 2D VISUALIZATION
# =============================================================================

def plot_snapshot_2d(y: CancerInvasionState, x_nodes, y_nodes, t, physics, ax=None, ax_leader=None, ax_follower=None):
    if not HAS_MATPLOTLIB: return None
    
    # Backwards compatibility
    if ax is not None and ax_leader is None:
        ax_leader = ax
        
    if ax_leader is None and ax_follower is None:
        fig, (ax_leader, ax_follower) = plt.subplots(1, 2, figsize=(12, 6))
    else:
        fig = ax_leader.figure if ax_leader is not None else ax_follower.figure
    
    # Render interior field strictly
    rho_int = y.rho[:, 1:-1]
    f_int = y.f[:, 1:-1]
    
    if ax_leader is not None:
        pc_rho = ax_leader.contourf(x_nodes, y_nodes, rho_int.T, levels=20, cmap='magma', vmin=0, vmax=0.2)
        cbar_rho = fig.colorbar(pc_rho, ax=ax_leader, fraction=0.046, pad=0.04)
        cbar_rho.set_label('Density ρ')
        ax_leader.set_xlabel('X Position')
        ax_leader.set_ylabel('Y Position')
        ax_leader.set_title(f'Leader Density ρ (t={float(t):.4f})')
        
    if ax_follower is not None:
        # Follower uses a different colormap to visually distinguish it
        pc_f = ax_follower.contourf(x_nodes, y_nodes, f_int.T, levels=20, cmap='viridis', vmin=0, vmax=0.6)
        cbar_f = fig.colorbar(pc_f, ax=ax_follower, fraction=0.046, pad=0.04)
        cbar_f.set_label('Density f')
        ax_follower.set_xlabel('X Position')
        ax_follower.set_ylabel('Y Position')
        ax_follower.set_title(f'Follower Density f (t={float(t):.4f})')
    
    return fig

def plot_evolution_2d(solution, x_nodes, y_nodes, physics, n_snapshots=6, save_path=None):
    if not HAS_MATPLOTLIB: return
    
    n_states = len(solution.ts)
    indices = np.linspace(0, n_states-1, n_snapshots, dtype=int)
    
    fig, axes = plt.subplots(n_snapshots, 2, figsize=(12, 5*n_snapshots))
    if n_snapshots == 1:
        axes = np.array([axes])
        
    for idx, i in enumerate(indices):
        state_i = jax.tree_util.tree_map(lambda arr: arr[i], solution.ys)
        ax_leader = axes[idx, 0]
        ax_follower = axes[idx, 1]
        plot_snapshot_2d(state_i, x_nodes, y_nodes, solution.ts[i], physics, ax_leader=ax_leader, ax_follower=ax_follower)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 2D Evolution plot saved to {save_path}")

# =============================================================================
# RUNNER
# =============================================================================

if __name__ == "__main__":
    params = PDEParameters()
    Nx, Ny = 40, 40 # Standard medium test resolution
    Lx, Ly = 1.0, 1.0
    t_end = 0.005 # Relatively short time for runtime integrity test
    
    solution, x_nodes, y_nodes, physics = solve_adaptive_2d(params, Nx, Ny, Lx, Ly, t_end, save_every=6)
    
    print(f"\\nStats:")
    print(f"  Final Time: {solution.ts[-1]:.5f}")
    print(f"  Steps Taken: {solution.stats['num_steps']}")
    print(f"  Accepted Steps: {solution.stats['num_accepted_steps']}")
    
    plot_evolution_2d(solution, x_nodes, y_nodes, physics, save_path='diffrax_evolution_2D.png')
