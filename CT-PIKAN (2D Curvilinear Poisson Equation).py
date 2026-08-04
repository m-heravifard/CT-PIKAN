#Authors: Mohammad E. Heravifard & Prof. Kazem Hejranfar


#!/usr/bin/env python3
"""
Coordinate-Transformed Physics-Informed Kolmogorov-Arnold Network (CT-PIKAN)
for the 2D POISSON EQUATION on a curvilinear (annular/circular) domain,
with AUTODIFF-BASED METRICS AND JACOBIAN (no manual derivatives!)


import math
import time
from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.autograd as autograd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Config
# ============================================================
@dataclass
class Config:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    n_int: int = 4096        # interior collocation points (xi, eta)
    n_bc_inner: int = 512    # inner boundary (xi=0) collocation points
    n_bc_outer: int = 512    # outer boundary (xi=1) collocation points
    n_epochs: int = 4000
    lr: float = 1e-3
    print_every: int = 500
    bc_inner_weight: float = 10.0
    bc_outer_weight: float = 10.0

    # geometry: annular domain
    r_inner: float = 0.5     # inner radius
    r_outer: float = 2.0     # outer radius

    # physics: Poisson equation -Laplace(u) = f
    # source term will be a Gaussian blob centered at (x0, y0)
    x_src: float = -1.0       # source center x
    y_src: float = 0.0       # source center y
    sigma_src: float = 1.0   # source Gaussian width
    amp_src: float = 2.0     # source amplitude

    in_dim: int = 2          # (xi, eta)
    out_dim: int = 1         # u(xi, eta)
    width: int = 64
    depth: int = 4
    n_basis: int = 16

    seed: int = 0


cfg = Config()


# ============================================================
# Annular/Circular Domain Transform
# ============================================================
class AnnularTransform(nn.Module):
    """
    Maps computational square (xi, eta) ∈ [0,1]^2 to an annular domain
    (ring between r_inner and r_outer).

    Coordinates:
        r(xi) = r_inner + xi*(r_outer - r_inner)
        theta(eta) = 2*pi*eta
        x = r*cos(theta)
        y = r*sin(theta)

    AUTOGRAD computes the metric tensor and Jacobian entries via autodiff,
    with no manual derivatives.
    """

    def __init__(self, r_inner, r_outer):
        super().__init__()
        self.r_inner = r_inner
        self.r_outer = r_outer

    def forward(self, xi_eta):
        """
        Args:
            xi_eta: (batch, 2) with xi, eta ∈ [0,1]

        Returns:
            x, y: physical Cartesian coordinates
        """
        xi = xi_eta[:, 0:1]
        eta = xi_eta[:, 1:2]

        # Radial and angular coordinates
        r = self.r_inner + xi * (self.r_outer - self.r_inner)
        theta = 2.0 * math.pi * eta

        # Cartesian coordinates
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)

        return x, y

    def metric_autograd(self, xi_eta, eps=1e-12):
        """
        Compute the metric tensor and Jacobian entries using autograd.

        For the annular map, the metric in computational (xi,eta) space is:
            g_ij = (∂x/∂xi_i) * (∂x/∂xi_j) + (∂y/∂xi_i) * (∂y/∂xi_j)

        i.e., g11, g12, g22 where 1 = xi, 2 = eta.
        """
        xi_eta = xi_eta.clone().requires_grad_(True)

        x, y = self.forward(xi_eta)

        # Compute Jacobian: ∂x/∂xi, ∂x/∂eta, ∂y/∂xi, ∂y/∂eta
        grads_x = autograd.grad(
            x, xi_eta, torch.ones_like(x), create_graph=True, allow_unused=False
        )[0]
        grads_y = autograd.grad(
            y, xi_eta, torch.ones_like(y), create_graph=True, allow_unused=False
        )[0]

        x_xi = grads_x[:, 0:1]
        x_eta = grads_x[:, 1:2]
        y_xi = grads_y[:, 0:1]
        y_eta = grads_y[:, 1:2]

        # Metric tensor components
        g11 = x_xi ** 2 + y_xi ** 2
        g12 = x_xi * x_eta + y_xi * y_eta
        g22 = x_eta ** 2 + y_eta ** 2

        # Determinant and sqrt
        detg = g11 * g22 - g12 ** 2 + eps
        sqrtg = torch.sqrt(torch.abs(detg))

        return x, y, g11, g12, g22, detg, sqrtg, x_xi, x_eta, y_xi, y_eta


# ============================================================
# PIKAN network (KAN front-end + MLP trunk)
# ============================================================
class KANBlock(nn.Module):
    def __init__(self, in_dim, width, n_basis):
        super().__init__()
        self.centers = nn.Parameter(
            torch.linspace(-1, 1, n_basis).view(1, 1, n_basis).repeat(1, in_dim, 1)
        )
        self.log_scales = nn.Parameter(torch.zeros(1, in_dim, n_basis))
        self.linear = nn.Linear(in_dim * n_basis, width)

    def forward(self, x):
        x_norm = 2.0 * (x - 0.5)
        x_expanded = x_norm.unsqueeze(-1)

        diff = x_expanded - self.centers
        scales = torch.exp(self.log_scales)
        basis = torch.exp(-scales * diff ** 2)

        return torch.tanh(self.linear(basis.reshape(x.size(0), -1)))


class PIKAN(nn.Module):
    def __init__(self, in_dim, out_dim, width, depth, n_basis):
        super().__init__()
        self.kan = KANBlock(in_dim, width, n_basis)

        layers = []
        last = width
        for _ in range(depth - 1):
            layers += [nn.Linear(last, width), nn.Tanh()]
        layers.append(nn.Linear(last, out_dim))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(self.kan(x))


# ============================================================
# Plain-MLP baseline (for KAN vs. MLP ablation)
# ============================================================
class PlainMLP(nn.Module):
    """
    A standard fully-connected PINN baseline with (approximately) the same
    parameter budget as PIKAN, used purely as an ablation baseline so the
    effect of the KAN front-end can be isolated. depth counts hidden
    Linear+Tanh blocks the same way as PIKAN's trunk, plus one extra input
    layer to replace the KANBlock.
    """

    def __init__(self, in_dim, out_dim, width, depth, n_basis=None):
        super().__init__()
        layers = [nn.Linear(in_dim, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================
# Laplace-Beltrami operator via autodiff Jacobian inversion
# ============================================================
def laplace_beltrami(u, xi_eta, transform, eps=1e-12):
    """
    Compute the Laplace-Beltrami operator on the curvilinear domain:
        ∇²u = (1/√g) * ∂_i(√g * g^ij * ∂_j u)

    This is done purely via autograd: no manual metric computations.

    Args:
        u: scalar field (batch, 1)
        xi_eta: computational coordinates (batch, 2) with requires_grad=True
        transform: coordinate transform object
        eps: regularization

    Returns:
        lap_u: Laplacian in physical space
        x, y: physical coordinates
    """
    xi_eta = xi_eta.requires_grad_(True)

    # Get metric tensor and Jacobian via autograd
    x, y, g11, g12, g22, detg, sqrtg, x_xi, x_eta, y_xi, y_eta = \
        transform.metric_autograd(xi_eta, eps=eps)

    # First derivatives in computational space
    grads_u = autograd.grad(
        u, xi_eta, torch.ones_like(u), create_graph=True, allow_unused=False
    )[0]
    u_xi = grads_u[:, 0:1]
    u_eta = grads_u[:, 1:2]

    # Inverse metric tensor: g^ij
    invdet = 1.0 / (detg + eps)
    g11i = g22 * invdet
    g22i = g11 * invdet
    g12i = -g12 * invdet

    # Contravariant components: a^i = g^ij * ∂_j u
    a1 = g11i * u_xi + g12i * u_eta
    a2 = g12i * u_xi + g22i * u_eta

    # Scale by √g
    a1_scaled = sqrtg * a1
    a2_scaled = sqrtg * a2

    # Divergence: ∂_i(√g * a^i)
    grads_a1 = autograd.grad(
        a1_scaled, xi_eta, torch.ones_like(a1_scaled), create_graph=True, allow_unused=False
    )[0]
    grads_a2 = autograd.grad(
        a2_scaled, xi_eta, torch.ones_like(a2_scaled), create_graph=True, allow_unused=False
    )[0]

    div = grads_a1[:, 0:1] + grads_a2[:, 1:2]

    # Laplacian: (1/√g) * ∇·(√g * ∇u)
    lap_u = div / (sqrtg + eps)

    return lap_u, x, y


# ============================================================
# Source term and boundary conditions
# ============================================================
def source_term(x, y, cfg):
    """
    Source term for Poisson equation: f(x,y) = Gaussian blob

    f(x,y) = amp_src * exp(-((x-x_src)^2 + (y-y_src)^2) / (2*sigma_src^2))
    """
    r_sq = (x - cfg.x_src) ** 2 + (y - cfg.y_src) ** 2
    f = cfg.amp_src * torch.exp(-r_sq / (2.0 * cfg.sigma_src ** 2))
    return f


def boundary_inner(x, y):
    """Dirichlet BC on inner boundary (r = r_inner): u = 0"""
    return torch.zeros_like(x)


def boundary_outer(x, y):
    """Dirichlet BC on outer boundary (r = r_outer): u = 0"""
    return torch.zeros_like(x)


# ============================================================
# Collocation points
# ============================================================
def make_collocation(cfg, device, generator=None):
    """Generate collocation points for interior, inner BC, outer BC."""

    def rand(*shape):
        if generator is not None:
            return torch.rand(*shape, device=device, generator=generator)
        return torch.rand(*shape, device=device)

    # --- Interior: (xi, eta) sampled uniformly in (0,1)^2 ---
    # Avoid exact boundaries to respect BC naturally
    xi_int = rand(cfg.n_int, 1) * 0.98 + 0.01
    eta_int = rand(cfg.n_int, 1)
    xi_eta_int = torch.cat([xi_int, eta_int], dim=1).requires_grad_(True)

    # --- Inner boundary: xi = 0, eta ∈ [0,1] periodic ---
    eta_bc_inner = rand(cfg.n_bc_inner, 1)
    xi_eta_bc_inner = torch.cat([torch.zeros(cfg.n_bc_inner, 1, device=device), eta_bc_inner], dim=1)

    # --- Outer boundary: xi = 1, eta ∈ [0,1] periodic ---
    eta_bc_outer = rand(cfg.n_bc_outer, 1)
    xi_eta_bc_outer = torch.cat([torch.ones(cfg.n_bc_outer, 1, device=device), eta_bc_outer], dim=1)

    return (xi_eta_int,), (xi_eta_bc_inner, xi_eta_bc_outer)


# ============================================================
# Loss function
# ============================================================
def compute_loss(model, transform, cfg, device, generator=None):
    """Compute PDE residual + boundary condition losses."""
    (xi_eta_int,), (xi_eta_bc_inner, xi_eta_bc_outer) = make_collocation(cfg, device, generator)

    loss_parts = {}

    # ---- PDE residual: -Laplace_g(u) = f ----
    u_int = model(xi_eta_int)
    lap_u_int, x_int, y_int = laplace_beltrami(u_int, xi_eta_int, transform)
    f_int = source_term(x_int, y_int, cfg)

    res_pde = -lap_u_int - f_int
    loss_pde = (res_pde ** 2).mean()
    loss_parts["pde"] = loss_pde.item()

    # ---- Boundary condition: inner boundary (xi = 0) ----
    u_bc_inner = model(xi_eta_bc_inner)
    x_bc_inner, y_bc_inner = transform(xi_eta_bc_inner)
    u_bc_inner_target = boundary_inner(x_bc_inner, y_bc_inner)
    loss_bc_inner = ((u_bc_inner - u_bc_inner_target) ** 2).mean()
    loss_parts["bc_inner"] = loss_bc_inner.item()

    # ---- Boundary condition: outer boundary (xi = 1) ----
    u_bc_outer = model(xi_eta_bc_outer)
    x_bc_outer, y_bc_outer = transform(xi_eta_bc_outer)
    u_bc_outer_target = boundary_outer(x_bc_outer, y_bc_outer)
    loss_bc_outer = ((u_bc_outer - u_bc_outer_target) ** 2).mean()
    loss_parts["bc_outer"] = loss_bc_outer.item()

    # ---- Total loss ----
    total_loss = (
        loss_pde +
        cfg.bc_inner_weight * loss_bc_inner +
        cfg.bc_outer_weight * loss_bc_outer
    )
    loss_parts["total"] = total_loss.item()

    return total_loss, loss_parts


# ============================================================
# Generic training loop (used for both PIKAN and MLP baseline)
# ============================================================
def train_model(model, transform, cfg, device, tag="model", verbose=True):
    """
    Train `model` against `transform` and return it along with a
    per-epoch loss history dict and wall-clock training time.
    """
    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.seed)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.5)

    history = {"epoch": [], "total": [], "pde": [], "bc_inner": [], "bc_outer": []}

    if verbose:
        print(f"\nTraining [{tag}]  (params: {count_params(model):,})")
        print("-" * 80)
        print(f"{'Epoch':>6} | {'Total Loss':>12} | {'PDE Loss':>12} | "
              f"{'BC_inner Loss':>12} | {'BC_outer Loss':>12}")
        print("-" * 80)

    t0 = time.time()
    for ep in range(1, cfg.n_epochs + 1):
        optimizer.zero_grad()
        loss, loss_parts = compute_loss(model, transform, cfg, device, generator)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # log every epoch (cheap: just python floats already computed)
        history["epoch"].append(ep)
        history["total"].append(loss_parts["total"])
        history["pde"].append(loss_parts["pde"])
        history["bc_inner"].append(loss_parts["bc_inner"])
        history["bc_outer"].append(loss_parts["bc_outer"])

        if verbose and ep % cfg.print_every == 0:
            print(
                f"{ep:6d} | {loss_parts['total']:12.4e} | {loss_parts['pde']:12.4e} | "
                f"{loss_parts['bc_inner']:12.4e} | {loss_parts['bc_outer']:12.4e}"
            )

    elapsed = time.time() - t0
    if verbose:
        print("-" * 80)
        print(f"[{tag}] training complete in {elapsed:.1f}s\n")

    return model, history, elapsed


def train():
    """Train the CT-PIKAN model for Poisson equation (original entry point)."""
    device = cfg.device
    print("=" * 80)
    print("CT-PIKAN: 2D Poisson Equation on Annular Domain")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"\nDomain Configuration:")
    print(f"  Annular domain: r_inner={cfg.r_inner}, r_outer={cfg.r_outer}")
    print(f"  Angular: theta ∈ [0, 2π] (periodic)")
    print(f"\nPDE:")
    print(f"  -∇²u = f   on the annular domain")
    print(f"  Source: Gaussian blob at ({cfg.x_src}, {cfg.y_src}) with σ={cfg.sigma_src}")
    print(f"  Amplitude: {cfg.amp_src}")
    print(f"\nBoundary Conditions:")
    print(f"  Inner (r={cfg.r_inner}): u = 0 (Dirichlet)")
    print(f"  Outer (r={cfg.r_outer}): u = 0 (Dirichlet)")
    print(f"  Angular: periodic")
    print(f"\nCollocation Points:")
    print(f"  Interior: {cfg.n_int}")
    print(f"  Inner BC: {cfg.n_bc_inner}")
    print(f"  Outer BC: {cfg.n_bc_outer}")
    print(f"\nNetwork:")
    print(f"  Width: {cfg.width}, Depth: {cfg.depth}, Basis: {cfg.n_basis}")
    print(f"  Learning rate: {cfg.lr}, Epochs: {cfg.n_epochs}")
    print("=" * 80)

    torch.manual_seed(cfg.seed)
    transform = AnnularTransform(cfg.r_inner, cfg.r_outer).to(device)
    model = PIKAN(cfg.in_dim, cfg.out_dim, cfg.width, cfg.depth, cfg.n_basis).to(device)

    model, history, elapsed = train_model(model, transform, cfg, device, tag="PIKAN (KAN)")

    return model, transform, history


# ============================================================
# Diagnostics / metric field
# ============================================================
def compute_metric_field(transform, Nxi=201, Neta=201, device="cpu"):
    xi = torch.linspace(0.0, 1.0, Nxi, device=device)
    eta = torch.linspace(0.0, 1.0, Neta, device=device)
    XI, ETA = torch.meshgrid(xi, eta, indexing="ij")
    xi_eta = torch.stack([XI.reshape(-1), ETA.reshape(-1)], 1)

    x, y, g11, g12, g22, detg, sqrtg, *_ = transform.metric_autograd(xi_eta)

    return (
        XI.detach().cpu().numpy(), ETA.detach().cpu().numpy(),
        x.reshape(Nxi, Neta).detach().cpu().numpy(),
        y.reshape(Nxi, Neta).detach().cpu().numpy(),
        sqrtg.reshape(Nxi, Neta).detach().cpu().numpy(),
    )


# ============================================================
# Visualization
# ============================================================
def visualize(model, transform):
    """Generate comprehensive plots of the solution."""
    device = cfg.device

    # Create a fine grid in computational space
    Nxi, Neta = 201, 201
    xi = torch.linspace(0.0, 1.0, Nxi, device=device)
    eta = torch.linspace(0.0, 1.0, Neta, device=device)
    XI, ETA = torch.meshgrid(xi, eta, indexing="ij")
    xi_eta = torch.stack([XI.reshape(-1), ETA.reshape(-1)], 1)

    # Evaluate solution on grid
    with torch.no_grad():
        u_vals = model(xi_eta).reshape(Nxi, Neta).cpu().numpy()
        x, y = transform(xi_eta)
        X = x.reshape(Nxi, Neta).cpu().numpy()
        Y = y.reshape(Nxi, Neta).cpu().numpy()

    # Evaluate source term on grid
    with torch.no_grad():
        x_flat, y_flat = transform(xi_eta)
        f_vals = source_term(x_flat, y_flat, cfg).reshape(Nxi, Neta).cpu().numpy()

    theta_plot = np.linspace(0, 2 * np.pi, 100)

    # ---- Figure 1: Solution u(x,y) on annular domain ----
    fig1, ax1 = plt.subplots(figsize=(10, 10))
    u_max = np.abs(u_vals).max()
    pc1 = ax1.pcolormesh(X, Y, u_vals, shading="auto", cmap="RdBu_r",
                          vmin=-u_max, vmax=u_max)
    ax1.plot(cfg.r_inner * np.cos(theta_plot), cfg.r_inner * np.sin(theta_plot),
             'k--', linewidth=2, label=f'Inner boundary (r={cfg.r_inner})')
    ax1.plot(cfg.r_outer * np.cos(theta_plot), cfg.r_outer * np.sin(theta_plot),
             'k-', linewidth=2, label=f'Outer boundary (r={cfg.r_outer})')
    ax1.set_aspect("equal")
    ax1.set_xlabel("x", fontsize=12)
    ax1.set_ylabel("y", fontsize=12)
    ax1.set_title("Solution u(x,y): Poisson Equation on Annular Domain",
                  fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    plt.colorbar(pc1, ax=ax1, label="u")
    plt.savefig("poisson_annular_solution.png", dpi=150, bbox_inches="tight")
    print("✓ Saved: poisson_annular_solution.png")
    plt.close(fig1)

    # ---- Figure 2: Source term f(x,y) ----
    fig2, ax2 = plt.subplots(figsize=(10, 10))
    pc2 = ax2.pcolormesh(X, Y, f_vals, shading="auto", cmap="viridis")
    ax2.plot(cfg.r_inner * np.cos(theta_plot), cfg.r_inner * np.sin(theta_plot),
             'w--', linewidth=2, label=f'Inner boundary (r={cfg.r_inner})')
    ax2.plot(cfg.r_outer * np.cos(theta_plot), cfg.r_outer * np.sin(theta_plot),
             'w-', linewidth=2, label=f'Outer boundary (r={cfg.r_outer})')
    if cfg.x_src ** 2 + cfg.y_src ** 2 < cfg.r_outer ** 2:
        ax2.plot(cfg.x_src, cfg.y_src, 'r*', markersize=20, label='Source center')
    ax2.set_aspect("equal")
    ax2.set_xlabel("x", fontsize=12)
    ax2.set_ylabel("y", fontsize=12)
    ax2.set_title("Source term f(x,y): Gaussian Blob", fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    plt.colorbar(pc2, ax=ax2, label="f")
    plt.savefig("poisson_annular_source.png", dpi=150, bbox_inches="tight")
    print("✓ Saved: poisson_annular_source.png")
    plt.close(fig2)

    # ---- Figure 3: Residual -Laplace(u) - f ----
    fig3, ax3 = plt.subplots(figsize=(10, 10))
    Nc = 51
    xi_coarse = torch.linspace(0.01, 0.99, Nc, device=device)
    eta_coarse = torch.linspace(0.0, 1.0, Nc, device=device)
    XI_c, ETA_c = torch.meshgrid(xi_coarse, eta_coarse, indexing="ij")
    xi_eta_coarse = torch.stack([XI_c.reshape(-1), ETA_c.reshape(-1)], 1).requires_grad_(True)

    # NOTE: do NOT wrap this in torch.no_grad() -- that would detach u_coarse
    # from the computation graph, so autograd could no longer differentiate
    # it w.r.t. xi_eta_coarse inside laplace_beltrami (latent bug fixed here).
    u_coarse = model(xi_eta_coarse)
    lap_u_coarse, x_coarse, y_coarse = laplace_beltrami(u_coarse, xi_eta_coarse, transform)
    f_coarse = source_term(x_coarse, y_coarse, cfg)
    residual = (-lap_u_coarse - f_coarse).reshape(Nc, Nc).detach().cpu().numpy()

    X_c = x_coarse.reshape(Nc, Nc).detach().cpu().numpy()
    Y_c = y_coarse.reshape(Nc, Nc).detach().cpu().numpy()

    res_max = np.abs(residual).max()
    pc3 = ax3.pcolormesh(X_c, Y_c, residual, shading="auto", cmap="RdBu_r",
                          vmin=-res_max, vmax=res_max)
    ax3.plot(cfg.r_inner * np.cos(theta_plot), cfg.r_inner * np.sin(theta_plot),
             'k--', linewidth=2, label='Inner boundary')
    ax3.plot(cfg.r_outer * np.cos(theta_plot), cfg.r_outer * np.sin(theta_plot),
             'k-', linewidth=2, label='Outer boundary')
    ax3.set_aspect("equal")
    ax3.set_xlabel("x", fontsize=12)
    ax3.set_ylabel("y", fontsize=12)
    ax3.set_title("PDE Residual: -∇²u - f (should be ≈ 0)",
                  fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10)
    plt.colorbar(pc3, ax=ax3, label="Residual")
    plt.savefig("poisson_annular_residual.png", dpi=150, bbox_inches="tight")
    print("✓ Saved: poisson_annular_residual.png")
    plt.close(fig3)

    # ---- Figure 4: 3D surface plot of solution ----
    fig4 = plt.figure(figsize=(12, 9))
    ax4 = fig4.add_subplot(111, projection='3d')
    surf = ax4.plot_surface(X, Y, u_vals, cmap="RdBu_r", edgecolor='none', alpha=0.9)
    ax4.set_xlabel("x", fontsize=11)
    ax4.set_ylabel("y", fontsize=11)
    ax4.set_zlabel("u(x,y)", fontsize=11)
    ax4.set_title("3D View: Solution to Poisson Equation on Annular Domain",
                  fontsize=13, fontweight='bold')
    fig4.colorbar(surf, ax=ax4, shrink=0.5, aspect=5, label="u")
    plt.savefig("poisson_annular_3d.png", dpi=150, bbox_inches="tight")
    print("✓ Saved: poisson_annular_3d.png")
    plt.close(fig4)

    # ---- Figure 5: Convergence history and statistics ----
    fig5, ax5 = plt.subplots(figsize=(10, 6))
    ax5.text(0.5, 0.9, "Solution Statistics", fontsize=14, fontweight='bold',
             ha='center', transform=ax5.transAxes)
    stats_text = (
        f"Solution Range:        [{u_vals.min():.6e}, {u_vals.max():.6e}]\n"
        f"Max Absolute Value:    {u_max:.6e}\n"
        f"Mean:                  {u_vals.mean():.6e}\n"
        f"Std Dev:               {u_vals.std():.6e}\n"
        f"\n"
        f"Residual Range:        [-{res_max:.6e}, {res_max:.6e}]\n"
        f"Domain:\n"
        f"  Inner radius:        {cfg.r_inner}\n"
        f"  Outer radius:        {cfg.r_outer}\n"
        f"  Angular range:       [0, 2π] (periodic)\n"
        f"\n"
        f"Source Term:\n"
        f"  Center:              ({cfg.x_src}, {cfg.y_src})\n"
        f"  Width (σ):           {cfg.sigma_src}\n"
        f"  Amplitude:           {cfg.amp_src}\n"
        f"\n"
        f"Boundary Conditions:\n"
        f"  Inner BC:            u = 0 (Dirichlet)\n"
        f"  Outer BC:            u = 0 (Dirichlet)\n"
        f"  Angular BC:          Periodic"
    )
    ax5.text(0.1, 0.75, stats_text, fontsize=11, verticalalignment='top',
             transform=ax5.transAxes, family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax5.axis('off')
    plt.savefig("poisson_annular_stats.png", dpi=150, bbox_inches="tight")
    print("✓ Saved: poisson_annular_stats.png")
    plt.close(fig5)

    print("\nVisualization (base set) complete!")


def plot_loss_history(history, tag="PIKAN", fname="loss_history.png"):
    """Log-scale convergence plot of all loss components, every epoch."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(history["epoch"], history["total"], label="Total", linewidth=2)
    ax.plot(history["epoch"], history["pde"], label="PDE residual", linewidth=1.5)
    ax.plot(history["epoch"], history["bc_inner"], label="BC (inner)", linewidth=1.5)
    ax.plot(history["epoch"], history["bc_outer"], label="BC (outer)", linewidth=1.5)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title(f"Training Convergence — {tag}", fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"✓ Saved: {fname}")
    plt.close(fig)


def plot_bc_periodicity_diagnostics(model, transform, device, fname="bc_periodicity_diagnostics.png"):
    """
    Two-panel diagnostic:
      (left)  u evaluated along xi=0 (inner) and xi=1 (outer) vs eta,
              to visually confirm the Dirichlet BC is satisfied.
      (right) u(eta=0) vs u(eta=1) profiles (as a function of xi) to
              check how well periodicity in theta is satisfied, since it
              is enforced only by sampling, not by an explicit loss term.
    """
    N = 400
    eta = torch.linspace(0.0, 1.0, N, device=device).view(-1, 1)
    xi0 = torch.zeros_like(eta)
    xi1 = torch.ones_like(eta)

    with torch.no_grad():
        u_inner = model(torch.cat([xi0, eta], dim=1)).cpu().numpy().flatten()
        u_outer = model(torch.cat([xi1, eta], dim=1)).cpu().numpy().flatten()

    xi_line = torch.linspace(0.0, 1.0, N, device=device).view(-1, 1)
    eta0 = torch.zeros_like(xi_line)
    eta1 = torch.ones_like(xi_line)
    with torch.no_grad():
        u_eta0 = model(torch.cat([xi_line, eta0], dim=1)).cpu().numpy().flatten()
        u_eta1 = model(torch.cat([xi_line, eta1], dim=1)).cpu().numpy().flatten()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    ax.plot(eta.cpu().numpy(), u_inner, label=f"u(ξ=0, η)  [inner, r={cfg.r_inner}]")
    ax.plot(eta.cpu().numpy(), u_outer, label=f"u(ξ=1, η)  [outer, r={cfg.r_outer}]")
    ax.axhline(0, color="k", linewidth=0.8, linestyle=":")
    ax.set_xlabel("η (angular coordinate)")
    ax.set_ylabel("u")
    ax.set_title("Dirichlet BC Satisfaction (target: u = 0)")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(xi_line.cpu().numpy(), u_eta0, label="u(ξ, η=0)")
    ax.plot(xi_line.cpu().numpy(), u_eta1, "--", label="u(ξ, η=1)")
    ax.set_xlabel("ξ (radial coordinate)")
    ax.set_ylabel("u")
    ax.set_title("Periodicity Check: η=0 vs η=1")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"✓ Saved: {fname}")
    plt.close(fig)

    max_bc_inner = np.abs(u_inner).max()
    max_bc_outer = np.abs(u_outer).max()
    max_periodicity_gap = np.abs(u_eta0 - u_eta1).max()
    print(f"  max|u| on inner boundary : {max_bc_inner:.4e}")
    print(f"  max|u| on outer boundary : {max_bc_outer:.4e}")
    print(f"  max periodicity gap      : {max_periodicity_gap:.4e}")

    return max_bc_inner, max_bc_outer, max_periodicity_gap


def plot_metric_field(transform, device, fname="metric_sqrtg_field.png"):
    """Plot sqrt(det g) over the domain — a methods figure showing the
    coordinate transform's Jacobian is smooth and well-conditioned."""
    XI, ETA, X, Y, sqrtg = compute_metric_field(transform, device=device)

    theta_plot = np.linspace(0, 2 * np.pi, 100)
    fig, ax = plt.subplots(figsize=(9, 9))
    pc = ax.pcolormesh(X, Y, sqrtg, shading="auto", cmap="magma")
    ax.plot(cfg.r_inner * np.cos(theta_plot), cfg.r_inner * np.sin(theta_plot), 'w--', linewidth=2)
    ax.plot(cfg.r_outer * np.cos(theta_plot), cfg.r_outer * np.sin(theta_plot), 'w-', linewidth=2)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(r"Metric Determinant $\sqrt{g}$ (Jacobian volume element)",
                 fontsize=13, fontweight='bold')
    plt.colorbar(pc, ax=ax, label=r"$\sqrt{g}$")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"✓ Saved: {fname}")
    plt.close(fig)


def compute_pde_residual_field(model, transform, device, Nc=101):
    xi_coarse = torch.linspace(0.01, 0.99, Nc, device=device)
    eta_coarse = torch.linspace(0.0, 1.0, Nc, device=device)
    XI_c, ETA_c = torch.meshgrid(xi_coarse, eta_coarse, indexing="ij")
    xi_eta_coarse = torch.stack([XI_c.reshape(-1), ETA_c.reshape(-1)], 1).requires_grad_(True)

    u_coarse = model(xi_eta_coarse)
    u_coarse.requires_grad_(True)
    lap_u_coarse, x_coarse, y_coarse = laplace_beltrami(u_coarse, xi_eta_coarse, transform)
    f_coarse = source_term(x_coarse, y_coarse, cfg)
    residual = (-lap_u_coarse - f_coarse).reshape(Nc, Nc).detach().cpu().numpy()
    X_c = x_coarse.reshape(Nc, Nc).detach().cpu().numpy()
    Y_c = y_coarse.reshape(Nc, Nc).detach().cpu().numpy()
    return X_c, Y_c, residual


# ============================================================
# KAN vs. MLP ablation study
# ============================================================
def run_ablation(cfg, device):
    """
    Train a KAN-based PIKAN and a matched-budget plain-MLP PINN on the
    IDENTICAL transform / collocation schedule / seed, and produce
    comparison plots + a summary table (printed + saved as .txt) for a
    paper-style ablation section.
    """
    print("\n" + "=" * 80)
    print("ABLATION: KAN-based PIKAN vs. Plain-MLP PINN baseline")
    print("=" * 80)

    torch.manual_seed(cfg.seed)
    transform = AnnularTransform(cfg.r_inner, cfg.r_outer).to(device)

    torch.manual_seed(cfg.seed)
    kan_model = PIKAN(cfg.in_dim, cfg.out_dim, cfg.width, cfg.depth, cfg.n_basis).to(device)

    torch.manual_seed(cfg.seed)
    mlp_model = PlainMLP(cfg.in_dim, cfg.out_dim, cfg.width, cfg.depth).to(device)

    kan_model, kan_history, kan_time = train_model(kan_model, transform, cfg, device, tag="PIKAN (KAN)")
    mlp_model, mlp_history, mlp_time = train_model(mlp_model, transform, cfg, device, tag="Plain MLP")

    # ---- Comparison convergence plot ----
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(kan_history["epoch"], kan_history["total"], label="KAN-PIKAN — Total", linewidth=2)
    ax.plot(mlp_history["epoch"], mlp_history["total"], label="Plain MLP — Total", linewidth=2, linestyle="--")
    ax.plot(kan_history["epoch"], kan_history["pde"], label="KAN-PIKAN — PDE", alpha=0.7)
    ax.plot(mlp_history["epoch"], mlp_history["pde"], label="Plain MLP — PDE", alpha=0.7, linestyle="--")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title("Ablation: KAN-based PIKAN vs. Plain-MLP Convergence", fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.savefig("ablation_kan_vs_mlp_convergence.png", dpi=150, bbox_inches="tight")
    print("✓ Saved: ablation_kan_vs_mlp_convergence.png")
    plt.close(fig)

    # ---- Side-by-side residual field comparison ----
    Xk, Yk, res_kan = compute_pde_residual_field(kan_model, transform, device)
    Xm, Ym, res_mlp = compute_pde_residual_field(mlp_model, transform, device)
    vmax = max(np.abs(res_kan).max(), np.abs(res_mlp).max())

    theta_plot = np.linspace(0, 2 * np.pi, 100)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    for ax, X, Y, res, title in [
        (axes[0], Xk, Yk, res_kan, "KAN-PIKAN Residual"),
        (axes[1], Xm, Ym, res_mlp, "Plain-MLP Residual"),
    ]:
        pc = ax.pcolormesh(X, Y, res, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.plot(cfg.r_inner * np.cos(theta_plot), cfg.r_inner * np.sin(theta_plot), 'k--', linewidth=1.5)
        ax.plot(cfg.r_outer * np.cos(theta_plot), cfg.r_outer * np.sin(theta_plot), 'k-', linewidth=1.5)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=12, fontweight='bold')
        plt.colorbar(pc, ax=ax, label="Residual", shrink=0.8)
    plt.tight_layout()
    plt.savefig("ablation_kan_vs_mlp_residual.png", dpi=150, bbox_inches="tight")
    print("✓ Saved: ablation_kan_vs_mlp_residual.png")
    plt.close(fig)

    # ---- Summary table ----
    summary = (
        "KAN-PIKAN vs. Plain-MLP — Ablation Summary\n"
        + "=" * 60 + "\n"
        f"{'Metric':<28}{'KAN-PIKAN':>15}{'Plain MLP':>15}\n"
        + "-" * 60 + "\n"
        f"{'Parameters':<28}{count_params(kan_model):>15,}{count_params(mlp_model):>15,}\n"
        f"{'Train time (s)':<28}{kan_time:>15.1f}{mlp_time:>15.1f}\n"
        f"{'Final total loss':<28}{kan_history['total'][-1]:>15.4e}{mlp_history['total'][-1]:>15.4e}\n"
        f"{'Final PDE loss':<28}{kan_history['pde'][-1]:>15.4e}{mlp_history['pde'][-1]:>15.4e}\n"
        f"{'Final BC_inner loss':<28}{kan_history['bc_inner'][-1]:>15.4e}{mlp_history['bc_inner'][-1]:>15.4e}\n"
        f"{'Final BC_outer loss':<28}{kan_history['bc_outer'][-1]:>15.4e}{mlp_history['bc_outer'][-1]:>15.4e}\n"
        f"{'Max |residual| (grid)':<28}{np.abs(res_kan).max():>15.4e}{np.abs(res_mlp).max():>15.4e}\n"
    )
    print("\n" + summary)
    with open("ablation_summary.txt", "w") as fh:
        fh.write(summary)
    print("✓ Saved: ablation_summary.txt")

    return {
        "kan_model": kan_model, "mlp_model": mlp_model, "transform": transform,
        "kan_history": kan_history, "mlp_history": mlp_history,
        "kan_time": kan_time, "mlp_time": mlp_time,
    }


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("\n")
    model, transform, history = train()

    print("\nGenerating base visualizations...")
    visualize(model, transform)

    print("\nGenerating loss-history convergence plot...")
    plot_loss_history(history, tag="PIKAN (KAN)", fname="loss_history_pikan.png")

    print("\nGenerating BC / periodicity diagnostics...")
    plot_bc_periodicity_diagnostics(model, transform, cfg.device)

    print("\nGenerating metric/Jacobian field plot...")
    plot_metric_field(transform, cfg.device)

    print("\nRunning KAN vs. MLP ablation study...")
    ablation_results = run_ablation(cfg, cfg.device)

    print("\n" + "=" * 80)
    print("All done! Generated figures:")
    print("  poisson_annular_solution.png")
    print("  poisson_annular_source.png")
    print("  poisson_annular_residual.png")
    print("  poisson_annular_3d.png")
    print("  poisson_annular_stats.png")
    print("  loss_history_pikan.png")
    print("  bc_periodicity_diagnostics.png")
    print("  metric_sqrtg_field.png")
    print("  ablation_kan_vs_mlp_convergence.png")
    print("  ablation_kan_vs_mlp_residual.png")
    print("  ablation_summary.txt")
    print("=" * 80)