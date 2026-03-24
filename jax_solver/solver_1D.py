"""
Robust 1D Leader-Follower PDE Solver 
Refactored to Matrix-Free IMEX using Diffrax and Lineax + PyTrees

Features:
- CancerInvasionState PyTree architecture
- CancerInvasionPhysics Equinox Module architecture
- Block-Diagonal Physics Preconditioning (crushes grid stiffness)
- L-Stable KenCarp4 IMEX Timestepping
- PID Adaptive Step Controller
"""

import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax
import lineax as lx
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
    eta: float = 10.0

class CancerInvasionState(eqx.Module):
    """The PyTree State vector passed to the Diffrax step engine."""
    rho: jnp.ndarray
    f: jnp.ndarray

class CancerInvasionPhysics(eqx.Module):
    """Configuration and methods for physics solving."""
    M: int = eqx.field(static=True)
    L: float = eqx.field(static=True)
    dx: float = eqx.field(static=True)
    N: int = eqx.field(static=True)
    
    a: jnp.ndarray
    delta: jnp.ndarray
    d: jnp.ndarray
    gamma: jnp.ndarray
    g: jnp.ndarray
    eta: jnp.ndarray

    def __init__(self, params: PDEParameters, M: int, L: float):
        self.M = M
        self.L = L
        self.dx = L / M
        self.N = M + 2
        
        self.a = jnp.array(params.a)
        self.delta = jnp.array(params.delta)
        self.d = jnp.array(params.d)
        self.gamma = jnp.array(params.gamma)
        self.g = jnp.array(params.g)
        self.eta = jnp.array(params.eta)

    def evaluate_explicit(self, t, state: CancerInvasionState, args):
        rho = state.rho
        f = state.f
        
        rho_l = rho[:-2]
        rho_r = rho[2:]
        
        adv = -self.eta * (rho_r - rho_l) / (2 * self.dx)
        
        rhs_rho = jnp.zeros_like(rho)
        rhs_rho = rhs_rho.at[1:-1].set(adv / self.a)
        
        rhs_f = jnp.zeros_like(f)
        return CancerInvasionState(rho=rhs_rho, f=rhs_f)

    def evaluate_implicit(self, t, state: CancerInvasionState, args):
        rho = state.rho
        f = state.f
        
        rho_l, rho_c, rho_r = rho[:-2], rho[1:-1], rho[2:]
        f_l, f_c, f_r = f[:-2], f[1:-1], f[2:]
        
        rho_xx = (rho_r - 2*rho_c + rho_l) / self.dx**2
        f_xx = (f_r - 2*f_c + f_l) / self.dx**2
        
        rho_x = (rho_r - rho_l) / (2 * self.dx)
        f_x = (f_r - f_l) / (2 * self.dx)
        
        leader_diff = self.delta * rho_xx
        leader_self = -self.gamma * (rho_c * rho_xx + rho_x**2)
        leader_cross = -(rho_c * f_xx + rho_x * f_x)
        
        rhs_rho = jnp.zeros_like(rho)
        rhs_rho = rhs_rho.at[1:-1].set((leader_diff + leader_self + leader_cross) / self.a)
        
        follower_diff = self.d * f_xx
        follower_self = -self.g * (f_c * f_xx + f_x**2)
        follower_cross = -(f_c * rho_xx + f_x * rho_x)
        
        rhs_f = jnp.zeros_like(f)
        rhs_f = rhs_f.at[1:-1].set((follower_diff + follower_self + follower_cross) / self.a)
        
        # Left boundary (Mixed No-Flux for Leader, Neumann for Follower)
        target_rho_0 = rho[2] - (2 * self.dx * self.eta * rho[1]) / (self.delta - self.gamma * rho[1])
        rhs_rho = rhs_rho.at[0].set(-1e6 * (rho[0] - target_rho_0))
        rhs_f = rhs_f.at[0].set(-1e6 * (f[0] - f[2]))
        
        # Right boundary (Dirichlet: index -1 must equal 0)
        rhs_rho = rhs_rho.at[-1].set(-1e6 * rho[-1])
        rhs_f = rhs_f.at[-1].set(-1e6 * f[-1])
        
        return CancerInvasionState(rho=rhs_rho, f=rhs_f)

# =============================================================================
# MATRIX-FREE PHYSICS PRECONDITIONER
# =============================================================================

def build_preconditioner(physics: CancerInvasionPhysics, dt_ref: float = 0.001):
    N = physics.N
    
    def apply_P(state_vec: CancerInvasionState):
        # Build arrays here so they are part of the JAX trace 
        # and depend dynamically on physics properties
        diag_rho_val = 1.0 + 2.0 * dt_ref * (physics.delta / physics.a) / physics.dx**2
        off_rho_val  = -dt_ref * (physics.delta / physics.a) / physics.dx**2
        
        diag_f_val = 1.0 + 2.0 * dt_ref * (physics.d / physics.a) / physics.dx**2
        off_f_val  = -dt_ref * (physics.d / physics.a) / physics.dx**2
        
        diag_rho = jnp.full(N, diag_rho_val)
        off_rho  = jnp.full(N-1, off_rho_val)
        diag_f   = jnp.full(N, diag_f_val)
        off_f    = jnp.full(N-1, off_f_val)
        
        # Boundary padding (Identities mapping Ghost Nodes directly)
        diag_rho = diag_rho.at[0].set(1.0).at[-1].set(1.0)
        off_upper_rho = off_rho.at[0].set(0.0)
        off_lower_rho = off_rho.at[-1].set(0.0)
        
        diag_f = diag_f.at[0].set(1.0).at[-1].set(1.0)
        off_upper_f = off_f.at[0].set(0.0)
        off_lower_f = off_f.at[-1].set(0.0)

        P_rho_op = lx.TridiagonalLinearOperator(diag_rho, off_lower_rho, off_upper_rho)
        P_f_op = lx.TridiagonalLinearOperator(diag_f, off_lower_f, off_upper_f)
        
        p_solver = lx.Tridiagonal()
        
        rho_solved = lx.linear_solve(P_rho_op, state_vec.rho, solver=p_solver).value
        f_solved = lx.linear_solve(P_f_op, state_vec.f, solver=p_solver).value
        
        return CancerInvasionState(rho=rho_solved, f=f_solved)
    
    P_inv = lx.FunctionLinearOperator(
        apply_P, 
        jax.eval_shape(lambda: CancerInvasionState(rho=jnp.zeros(N), f=jnp.zeros(N))),
        tags=lx.positive_semidefinite_tag
    )
    return P_inv

class PreconditionedGMRES(lx.AbstractLinearSolver):
    solver: lx.AbstractLinearSolver
    physics: CancerInvasionPhysics
    
    def __init__(self, physics: CancerInvasionPhysics):
        self.solver = lx.GMRES(rtol=1e-3, atol=1e-3, restart=7)
        self.physics = physics

    def _get_P_inv(self):
        return build_preconditioner(self.physics)

    def init(self, operator, options):
        my_options = {"preconditioner": self._get_P_inv()}
        if options is not None: my_options.update(options)
        return self.solver.init(operator, my_options)
        
    def compute(self, state, vector, options):
        my_options = {"preconditioner": self._get_P_inv()}
        if options is not None: my_options.update(options)
        return self.solver.compute(state, vector, my_options)

    def allow_dependent_columns(self, operator):
        return self.solver.allow_dependent_columns(operator)

    def allow_dependent_rows(self, operator):
        return self.solver.allow_dependent_rows(operator)

    def conj(self, state, options):
        return self.solver.conj(state, {"preconditioner": self._get_P_inv(), **(options or {})})

    def transpose(self, state, options):
        return self.solver.transpose(state, {"preconditioner": self._get_P_inv(), **(options or {})})

# =============================================================================
# INITIAL CONDITIONS & EVENT HOOKS
# =============================================================================

def generate_ic(M, L, h_rho=0.1, h_f=0.4, center=0.1, width=0.01, dtype=jnp.float32):
    x = jnp.linspace(-L/M, L + L/M, M + 2, dtype=dtype)
    ic_func = lambda x_val, h: h * (1 - jnp.tanh((x_val - center) / width))
    
    rho = ic_func(x, h_rho)
    f = ic_func(x, h_f)
    
    rho = rho.at[0].set(rho[2]).at[-1].set(0.0)
    f = f.at[0].set(f[2]).at[-1].set(0.0)
    
    return CancerInvasionState(rho=rho, f=f), x[1:-1]

def blowup_condition(t, y, args, **kwargs):
    physics = args
    
    D_eff_rho = physics.delta - physics.gamma * y.rho
    D_eff_f = physics.d - physics.g * y.f
    
    return jnp.any(D_eff_rho < 0) | jnp.any(D_eff_f < 0)

# =============================================================================
# MAIN SOLVER ENGINE
# =============================================================================

@eqx.filter_jit
def _solve_core(physics: CancerInvasionPhysics, y0: CancerInvasionState,
                t_end: float, save_ts: jnp.ndarray):
    """Pure JIT-compiled solver core. No print/time side effects."""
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
    stepsize_controller = diffrax.PIDController(rtol=1e-5, atol=1e-5)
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
        max_steps=100_000
    )

def solve_adaptive(params: PDEParameters, M: int, L: float, t_end: float, save_every: int = 10):
    """Thin wrapper: Python-level setup + timing. JIT-compiled core reuses trace for same grid."""
    physics = CancerInvasionPhysics(params, M, L)
    y0, x_nodes = generate_ic(M, L)
    save_ts = jnp.linspace(0.0, t_end, save_every)
    
    print("🚀 Firing up the Diffrax Matrix-Free Preconditioned IMEX Solver (PyTree natively!)...")
    t_start = time.time()
    
    solution = _solve_core(physics, y0, t_end, save_ts)
    solution.ys.rho.block_until_ready()
    
    t_solve = time.time() - t_start
    print(f"✅ Solve complete in {t_solve:.2f}s!")
    print(f"🎯 Simulation reached end target! Solver Result Code: {solution.result}")
        
    return solution, x_nodes, physics

# =============================================================================
# VISUALIZATION UTILITIES
# =============================================================================

def plot_snapshot(y: CancerInvasionState, x_nodes, t, physics, ax=None, title=None):
    if not HAS_MATPLOTLIB: return None
    if ax is None: fig, ax = plt.subplots(figsize=(10, 6))
    else: fig = ax.figure
    
    rho = y.rho
    f = y.f

    ax.plot(x_nodes, rho[1:-1], 'r-', linewidth=2.5, label='ρ (Leader)', alpha=0.8)
    ax.plot(x_nodes, f[1:-1], 'b-', linewidth=2.5, label='f (Follower)', alpha=0.8)
    
    ax.set_xlabel('Position x', fontsize=12)
    ax.set_ylabel('Cell Density', fontsize=12)
    ax.set_xlim(0, physics.L)
    ax.set_ylim(-0.05, max(1.0, float(np.max(rho))*1.1))
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    if title: ax.set_title(title, fontsize=14)
    else: ax.set_title(f't = {float(t):.5f}', fontsize=14)
    
    return fig

def plot_evolution(solution, x_nodes, physics, n_snapshots=6, save_path=None):
    if not HAS_MATPLOTLIB: return
    
    n_states = len(solution.ts)
    indices = np.linspace(0, n_states-1, n_snapshots, dtype=int)
    
    rows = (n_snapshots + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(15, 5*rows))
    axes = axes.flatten()
    
    for idx, i in enumerate(indices):
        state_i = jax.tree_util.tree_map(lambda arr: arr[i], solution.ys)
        plot_snapshot(state_i, x_nodes, solution.ts[i], physics, ax=axes[idx])
    
    for idx in range(len(indices), len(axes)): axes[idx].axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Evolution plot saved to {save_path}")

# =============================================================================
# RUNNER
# =============================================================================

if __name__ == "__main__":
    params = PDEParameters()
    M = 200
    L = 1.0
    t_end = 0.0122

    solution, x_nodes, physics = solve_adaptive(params, M, L, t_end, save_every=20)
    
    print(f"\\nStats:")
    print(f"  Final Time: {solution.ts[-1]:.5f}")
    print(f"  Steps Taken: {solution.stats['num_steps']}")
    print(f"  Accepted Steps: {solution.stats['num_accepted_steps']}")
    
    plot_evolution(solution, x_nodes, physics, save_path='diffrax_evolution.png')