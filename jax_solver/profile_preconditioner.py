"""
Spectral Preconditioner Convergence Profiler
"""

import jax
import jax.numpy as jnp
import equinox as eqx
import lineax as lx
import time
from solver_2D import (
    PDEParameters, 
    CancerInvasionState, 
    CancerInvasionPhysics, 
    build_2d_fft_preconditioner
)

def make_forward_laplacian_op(physics: CancerInvasionPhysics, dt_ref: float):
    """
    Constructs the exact strict 2D Linear Diffusion implicit Jacobian:
    A = I - dt * D * Laplacian
    """
    def apply_A(state: CancerInvasionState):
        rho = state.rho
        f = state.f
        
        rho_y_bot, rho_y_mid, rho_y_top = rho[:, :-2], rho[:, 1:-1], rho[:, 2:]
        f_y_bot, f_y_mid, f_y_top = f[:, :-2], f[:, 1:-1], f[:, 2:]
        
        rho_yy = (rho_y_top - 2*rho_y_mid + rho_y_bot) / physics.dy**2
        f_yy = (f_y_top - 2*f_y_mid + f_y_bot) / physics.dy**2
        
        rho_mid = rho[:, 1:-1]
        f_mid = f[:, 1:-1]
        
        rho_x_left = jnp.roll(rho_mid, 1, axis=0)
        rho_x_right = jnp.roll(rho_mid, -1, axis=0)
        f_x_left = jnp.roll(f_mid, 1, axis=0)
        f_x_right = jnp.roll(f_mid, -1, axis=0)
        
        rho_xx = (rho_x_right - 2*rho_mid + rho_x_left) / physics.dx**2
        f_xx = (f_x_right - 2*f_mid + f_x_left) / physics.dx**2
        
        lap_rho = rho_xx + rho_yy
        lap_f = f_xx + f_yy
        
        D_rho = physics.delta / physics.a
        D_f = physics.d / physics.a
        
        out_rho = jnp.zeros_like(rho)
        out_rho = out_rho.at[:, 1:-1].set(rho_mid - dt_ref * D_rho * lap_rho)
        
        out_f = jnp.zeros_like(f)
        out_f = out_f.at[:, 1:-1].set(f_mid - dt_ref * D_f * lap_f)
        
        # Apply identity bounds natively identically tracking the Preconditioner structure
        out_rho = out_rho.at[:, 0].set(rho[:, 0])
        out_rho = out_rho.at[:, -1].set(rho[:, -1])
        
        out_f = out_f.at[:, 0].set(f[:, 0])
        out_f = out_f.at[:, -1].set(f[:, -1])
        
        return CancerInvasionState(rho=out_rho, f=out_f)

    return lx.FunctionLinearOperator(
        apply_A,
        jax.eval_shape(lambda: CancerInvasionState(rho=jnp.zeros((physics.Nx, physics.Ny)), f=jnp.zeros((physics.Nx, physics.Ny)))),
    )

def profile_case(Nx, dt_ref):
    Ny = Nx
    params = PDEParameters()
    physics = CancerInvasionPhysics(params, Nx, Ny, 1.0, 1.0)
    
    A = make_forward_laplacian_op(physics, dt_ref)
    P_inv = build_2d_fft_preconditioner(physics, dt_ref)
    
    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)
    b_rho = jax.random.normal(k1, (Nx, physics.Ny))
    b_f = jax.random.normal(k2, (Nx, physics.Ny))
    b = CancerInvasionState(rho=b_rho, f=b_f)
    
    # Reduced restart to prevent memory exhaustion on stiff grids
    gmres_standard = lx.GMRES(rtol=1e-5, atol=1e-5, restart=10)
    
    @eqx.filter_jit
    def solve_unpreconditioned(vec):
        return lx.linear_solve(A, vec, solver=gmres_standard, throw=False)
        
    @eqx.filter_jit
    def solve_preconditioned(vec):
        return lx.linear_solve(A, vec, solver=gmres_standard, options={"preconditioner": P_inv}, throw=False)
        
    sol_std = solve_unpreconditioned(b)
    sol_prec = solve_preconditioned(b)
    sol_std.value.rho.block_until_ready()
    sol_prec.value.rho.block_until_ready()
    
    # Format out failures natively
    std_out = f"{int(sol_std.stats['num_steps'])}" if sol_std.result == lx.RESULTS.successful else "FAILED"
    prec_out = f"{int(sol_prec.stats['num_steps'])}" if sol_prec.result == lx.RESULTS.successful else "FAILED"
    
    return std_out, prec_out

def run_grid():
    grid_sizes = [40, 80, 160]
    dt_vals = [0.001, 0.05, 0.5]
    
    print("🚀 Initializing 2D Spectral GMRES Parametric Trace...")
    print(f"{'Grid':<12} | {'dt':<8} | {'Std GMRES Iters':<17} | {'Spectral Iters':<14}")
    print("-" * 62)
    
    for Nx in grid_sizes:
        for dt in dt_vals:
            std_iters, prec_iters = profile_case(Nx, dt)
            print(f"{Nx}x{Nx:<9} | {dt:<8} | {std_iters:<17} | {prec_iters:<14}")

if __name__ == "__main__":
    run_grid()
