#Authors: Mohammad E. Heravifard & Prof. Kazem Hejranfar

#!/usr/bin/env python3
"""
CT-PIKAN FOR THE TRANSIENT HEAT EQUATION ON A CURVILINEAR DOMAIN


import math
from dataclasses import dataclass

import numpy as np

import torch
import torch.nn as nn
import torch.autograd as autograd

import matplotlib.pyplot as plt


# ================================================================
# CONFIGURATION
# ================================================================

@dataclass
class Config:

    # ------------------------------------------------------------
    # Device
    # ------------------------------------------------------------

    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # ------------------------------------------------------------
    # Number of training collocation points
    # ------------------------------------------------------------

    n_int: int = 4096

    n_b: int = 1024

    n_ic: int = 1024

    # ------------------------------------------------------------
    # Training parameters
    # ------------------------------------------------------------

    n_epochs: int = 30000

    lr: float = 1e-3

    print_every: int = 100

    # ------------------------------------------------------------
    # Loss weights
    # ------------------------------------------------------------

    bc_weight: float = 10.0

    ic_weight: float = 10.0

    # ------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------

    A: float = 0.2

    phi: float = 0.5

    Lx: float = 1.0

    Ly: float = 1.0

    # ------------------------------------------------------------
    # Physics
    # ------------------------------------------------------------

    alpha: float = 0.05

    T: float = 1.0

    # ------------------------------------------------------------
    # PIKAN architecture
    # ------------------------------------------------------------

    in_dim: int = 3

    out_dim: int = 1

    width: int = 64

    depth: int = 3

    n_basis: int = 16

    # ------------------------------------------------------------
    # Evaluation points for visualization only
    # ------------------------------------------------------------

    Nx_plot: int = 101

    Ny_plot: int = 101

    n_time_plot: int = 200


cfg = Config()


# ================================================================
# RANDOM SEEDS
# ================================================================

torch.manual_seed(42)

np.random.seed(42)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(42)


# ================================================================
# CURVILINEAR COORDINATE TRANSFORMATION
# ================================================================

class WavyChannelTransform(nn.Module):

    """
    Mapping:

        (xi, eta) -> (x,y)

    with

        x = Lx * xi

        y_bottom(x)
            =
            A sin(2*pi*x)

        y_top(x)
            =
            Ly + A sin(2*pi*x + phi)

        y
            =
            (1-eta)*y_bottom
            +
            eta*y_top
    """

    def __init__(
        self,
        A,
        phi,
        Lx,
        Ly
    ):

        super().__init__()

        self.A = A

        self.phi = phi

        self.Lx = Lx

        self.Ly = Ly

    def forward(
        self,
        xi_eta
    ):

        xi = xi_eta[:, 0:1]

        eta = xi_eta[:, 1:2]

        x = self.Lx * xi

        y_bottom = (

            self.A

            *

            torch.sin(

                2.0
                *
                math.pi
                *
                x

            )

        )

        y_top = (

            self.Ly

            +

            self.A

            *

            torch.sin(

                2.0
                *
                math.pi
                *
                x
                +
                self.phi

            )

        )

        y = (

            (1.0 - eta)

            *

            y_bottom

            +

            eta

            *

            y_top

        )

        return x, y

    def metric_autograd(
        self,
        xi_eta
    ):

        """
        Compute the metric tensor:

            g = J^T J

        where

            J =
            [ x_xi    x_eta ]
            [ y_xi    y_eta ]

        """

        if not xi_eta.requires_grad:

            xi_eta = (

                xi_eta

                .clone()

                .detach()

                .requires_grad_(True)

            )

        x, y = self.forward(

            xi_eta

        )

        # --------------------------------------------------------
        # Derivatives of x
        # --------------------------------------------------------

        grads_x = autograd.grad(

            x,

            xi_eta,

            torch.ones_like(x),

            create_graph=True,

            retain_graph=True

        )[0]

        # --------------------------------------------------------
        # Derivatives of y
        # --------------------------------------------------------

        grads_y = autograd.grad(

            y,

            xi_eta,

            torch.ones_like(y),

            create_graph=True,

            retain_graph=True

        )[0]

        x_xi = grads_x[:, 0:1]

        x_eta = grads_x[:, 1:2]

        y_xi = grads_y[:, 0:1]

        y_eta = grads_y[:, 1:2]

        # --------------------------------------------------------
        # Metric tensor
        # --------------------------------------------------------

        g11 = (

            x_xi**2

            +

            y_xi**2

        )

        g12 = (

            x_xi * x_eta

            +

            y_xi * y_eta

        )

        g22 = (

            x_eta**2

            +

            y_eta**2

        )

        # --------------------------------------------------------
        # Metric determinant
        # --------------------------------------------------------

        detg = (

            g11 * g22

            -

            g12**2

        )

        detg = torch.clamp(

            detg,

            min=1e-12

        )

        sqrtg = torch.sqrt(

            detg

        )

        # --------------------------------------------------------
        # Jacobian determinant
        # --------------------------------------------------------

        detJ = (

            x_xi * y_eta

            -

            x_eta * y_xi

        )

        return (

            x,

            y,

            g11,

            g12,

            g22,

            detg,

            sqrtg,

            detJ

        )


# ================================================================
# KAN BLOCK
# ================================================================

class KANBlock(nn.Module):

    def __init__(

        self,

        in_dim,

        width,

        n_basis

    ):

        super().__init__()

        # --------------------------------------------------------
        # Learnable basis centers
        # --------------------------------------------------------

        self.centers = nn.Parameter(

            torch.linspace(

                -1.0,

                1.0,

                n_basis

            )

            .view(

                1,

                1,

                n_basis

            )

            .repeat(

                1,

                in_dim,

                1

            )

        )

        # --------------------------------------------------------
        # Learnable scales
        # --------------------------------------------------------

        self.log_scales = nn.Parameter(

            torch.zeros(

                1,

                in_dim,

                n_basis

            )

        )

        # --------------------------------------------------------
        # Projection
        # --------------------------------------------------------

        self.linear = nn.Linear(

            in_dim * n_basis,

            width

        )

    def forward(

        self,

        x

    ):

        # --------------------------------------------------------
        # Normalize input from [0,1] to [-1,1]
        # --------------------------------------------------------

        x_norm = (

            2.0

            *

            (

                x

                -

                0.5

            )

        )

        x_expanded = x_norm.unsqueeze(

            -1

        )

        # --------------------------------------------------------
        # Gaussian basis functions
        # --------------------------------------------------------

        diff = (

            x_expanded

            -

            self.centers

        )

        scales = torch.exp(

            self.log_scales

        )

        basis = torch.exp(

            -scales

            *

            diff**2

        )

        # --------------------------------------------------------
        # Flatten
        # --------------------------------------------------------

        basis = basis.reshape(

            x.shape[0],

            -1

        )

        # --------------------------------------------------------
        # Output
        # --------------------------------------------------------

        return torch.tanh(

            self.linear(

                basis

            )

        )


# ================================================================
# PIKAN NETWORK
# ================================================================

class PIKAN(nn.Module):

    def __init__(

        self,

        in_dim,

        out_dim,

        width,

        depth,

        n_basis

    ):

        super().__init__()

        self.kan = KANBlock(

            in_dim,

            width,

            n_basis

        )

        layers = []

        last_dim = width

        for _ in range(

            depth - 1

        ):

            layers.append(

                nn.Linear(

                    last_dim,

                    width

                )

            )

            layers.append(

                nn.Tanh()

            )

            last_dim = width

        layers.append(

            nn.Linear(

                last_dim,

                out_dim

            )

        )

        self.mlp = nn.Sequential(

            *layers

        )

    def forward(

        self,

        x

    ):

        features = self.kan(

            x

        )

        return self.mlp(

            features

        )


# ================================================================
# LAPLACE-BELTRAMI OPERATOR
# ================================================================

def laplace_physical_autograd(

    u,

    xi_eta,

    transform

):

    """
    Compute:

        Laplace_g(u)
        =
        1/sqrt(|g|)
        div(
            sqrt(|g|)
            g^{-1}
            grad(u)
        )
    """

    if not xi_eta.requires_grad:

        xi_eta = (

            xi_eta

            .clone()

            .detach()

            .requires_grad_(True)

        )

    (

        x,

        y,

        g11,

        g12,

        g22,

        detg,

        sqrtg,

        detJ

    ) = transform.metric_autograd(

        xi_eta

    )

    # ------------------------------------------------------------
    # Gradient of u
    # ------------------------------------------------------------

    grads_u = autograd.grad(

        u,

        xi_eta,

        torch.ones_like(u),

        create_graph=True,

        retain_graph=True

    )[0]

    u_xi = grads_u[:, 0:1]

    u_eta = grads_u[:, 1:2]

    # ------------------------------------------------------------
    # Inverse metric
    # ------------------------------------------------------------

    invdet = 1.0 / detg

    g11_inv = g22 * invdet

    g22_inv = g11 * invdet

    g12_inv = -g12 * invdet

    # ------------------------------------------------------------
    # Contravariant flux
    # ------------------------------------------------------------

    a1 = (

        sqrtg

        *

        (

            g11_inv * u_xi

            +

            g12_inv * u_eta

        )

    )

    a2 = (

        sqrtg

        *

        (

            g12_inv * u_xi

            +

            g22_inv * u_eta

        )

    )

    # ------------------------------------------------------------
    # Divergence
    # ------------------------------------------------------------

    grads_a1 = autograd.grad(

        a1,

        xi_eta,

        torch.ones_like(a1),

        create_graph=True,

        retain_graph=True

    )[0]

    grads_a2 = autograd.grad(

        a2,

        xi_eta,

        torch.ones_like(a2),

        create_graph=True,

        retain_graph=True

    )[0]

    divergence = (

        grads_a1[:, 0:1]

        +

        grads_a2[:, 1:2]

    )

    laplace = (

        divergence

        /

        sqrtg

    )

    return (

        laplace,

        x,

        y,

        detg,

        sqrtg,

        detJ

    )


# ================================================================
# PHYSICS
# ================================================================

def forcing(

    x,

    y,

    t

):

    """

    Heat source:

        f(x,y,t) = 0
    """

    return torch.zeros_like(

        x

    )


def boundary_u(

    x,

    y,

    t

):

    """

    Homogeneous Dirichlet condition:

        u = 0
    """

    return torch.zeros_like(

        x

    )


def initial_condition(

    xi_eta

):

    """

    Initial condition:

        u(xi,eta,0)
        =
        sin(pi*xi)
        sin(pi*eta)

    """

    xi = xi_eta[:, 0:1]

    eta = xi_eta[:, 1:2]

    return (

        torch.sin(

            math.pi * xi

        )

        *

        torch.sin(

            math.pi * eta

        )

    )


# ================================================================
# COLLOCATION POINT GENERATION
# ================================================================

def make_collocation(

    cfg,

    device

):

    """
    Generate the actual training collocation points.

    Returns:

        Interior:
            xi_eta_int
            t_int

        Boundary:
            xi_eta_b
            t_b

        Initial condition:
            xi_eta_ic
            t_ic
    """

    # ============================================================
    # INTERIOR COLLOCATION POINTS
    # ============================================================

    xi = torch.rand(

        cfg.n_int,

        1,

        device=device

    )

    eta = torch.rand(

        cfg.n_int,

        1,

        device=device

    )

    t_int = (

        torch.rand(

            cfg.n_int,

            1,

            device=device

        )

        *

        cfg.T

    )

    xi_eta_int = torch.cat(

        [

            xi,

            eta

        ],

        dim=1

    )

    xi_eta_int.requires_grad_(

        True

    )

    t_int.requires_grad_(

        True

    )

    # ============================================================
    # BOUNDARY COLLOCATION POINTS
    # ============================================================

    n_side = cfg.n_b // 4

    r = torch.rand(

        n_side,

        1,

        device=device

    )

    left = torch.cat(

        [

            torch.zeros_like(r),

            r

        ],

        dim=1

    )

    right = torch.cat(

        [

            torch.ones_like(r),

            r

        ],

        dim=1

    )

    bottom = torch.cat(

        [

            r,

            torch.zeros_like(r)

        ],

        dim=1

    )

    top = torch.cat(

        [

            r,

            torch.ones_like(r)

        ],

        dim=1

    )

    xi_eta_b = torch.cat(

        [

            left,

            right,

            bottom,

            top

        ],

        dim=0

    )

    t_b = (

        torch.rand(

            xi_eta_b.shape[0],

            1,

            device=device

        )

        *

        cfg.T

    )

    # ============================================================
    # INITIAL-CONDITION COLLOCATION POINTS
    # ============================================================

    xi_ic = torch.rand(

        cfg.n_ic,

        1,

        device=device

    )

    eta_ic = torch.rand(

        cfg.n_ic,

        1,

        device=device

    )

    xi_eta_ic = torch.cat(

        [

            xi_ic,

            eta_ic

        ],

        dim=1

    )

    t_ic = torch.zeros(

        cfg.n_ic,

        1,

        device=device

    )

    return (

        xi_eta_int,

        t_int

    ), (

        xi_eta_b,

        t_b

    ), (

        xi_eta_ic,

        t_ic

    )


# ================================================================
# LOSS FUNCTION
# ================================================================

def compute_loss(

    model,

    transform,

    cfg,

    device

):

    (

        xi_eta_int,

        t_int

    ), (

        xi_eta_b,

        t_b

    ), (

        xi_eta_ic,

        t_ic

    ) = make_collocation(

        cfg,

        device

    )

    # ============================================================
    # PDE RESIDUAL
    # ============================================================

    inp_int = torch.cat(

        [

            xi_eta_int,

            t_int

        ],

        dim=1

    )

    u = model(

        inp_int

    )

    (

        lap,

        x_int,

        y_int,

        detg,

        sqrtg,

        detJ

    ) = laplace_physical_autograd(

        u,

        xi_eta_int,

        transform

    )

    u_t = autograd.grad(

        u,

        t_int,

        torch.ones_like(u),

        create_graph=True,

        retain_graph=True

    )[0]

    f = forcing(

        x_int,

        y_int,

        t_int

    )

    residual = (

        u_t

        -

        cfg.alpha * lap

        -

        f

    )

    loss_pde = torch.mean(

        residual**2

    )

    # ============================================================
    # BOUNDARY CONDITION
    # ============================================================

    inp_b = torch.cat(

        [

            xi_eta_b,

            t_b

        ],

        dim=1

    )

    u_b_pred = model(

        inp_b

    )

    x_b, y_b = transform(

        xi_eta_b

    )

    u_b_exact = boundary_u(

        x_b,

        y_b,

        t_b

    )

    loss_bc = torch.mean(

        (

            u_b_pred

            -

            u_b_exact

        )**2

    )

    # ============================================================
    # INITIAL CONDITION
    # ============================================================

    inp_ic = torch.cat(

        [

            xi_eta_ic,

            t_ic

        ],

        dim=1

    )

    u_ic_pred = model(

        inp_ic

    )

    u_ic_exact = initial_condition(

        xi_eta_ic

    )

    loss_ic = torch.mean(

        (

            u_ic_pred

            -

            u_ic_exact

        )**2

    )

    # ============================================================
    # TOTAL LOSS
    # ============================================================

    total_loss = (

        loss_pde

        +

        cfg.bc_weight * loss_bc

        +

        cfg.ic_weight * loss_ic

    )

    return (

        total_loss,

        loss_pde,

        loss_bc,

        loss_ic

    )


# ================================================================
# TRAINING
# ================================================================

def train():

    device = cfg.device

    print("=" * 70)

    print(

        "CT-PIKAN TRANSIENT HEAT EQUATION SOLVER"

    )

    print("=" * 70)

    print(

        f"Device: {device}"

    )

    print(

        f"Interior collocation points: {cfg.n_int}"

    )

    print(

        f"Boundary collocation points: {cfg.n_b}"

    )

    print(

        f"Initial-condition points: {cfg.n_ic}"

    )

    print("=" * 70)

    # ------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------

    transform = WavyChannelTransform(

        cfg.A,

        cfg.phi,

        cfg.Lx,

        cfg.Ly

    ).to(

        device

    )

    # ------------------------------------------------------------
    # Model
    # ------------------------------------------------------------

    model = PIKAN(

        cfg.in_dim,

        cfg.out_dim,

        cfg.width,

        cfg.depth,

        cfg.n_basis

    ).to(

        device

    )

    # ------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=cfg.lr

    )

    # ------------------------------------------------------------
    # History
    # ------------------------------------------------------------

    history = {

        "total": [],

        "pde": [],

        "bc": [],

        "ic": []

    }

    # ============================================================
    # TRAINING LOOP
    # ============================================================

    for epoch in range(

        1,

        cfg.n_epochs + 1

    ):

        optimizer.zero_grad()

        (

            loss,

            loss_pde,

            loss_bc,

            loss_ic

        ) = compute_loss(

            model,

            transform,

            cfg,

            device

        )

        loss.backward()

        optimizer.step()

        # --------------------------------------------------------
        # Save loss history
        # --------------------------------------------------------

        history["total"].append(

            loss.item()

        )

        history["pde"].append(

            loss_pde.item()

        )

        history["bc"].append(

            loss_bc.item()

        )

        history["ic"].append(

            loss_ic.item()

        )

        # --------------------------------------------------------
        # Print
        # --------------------------------------------------------

        if (

            epoch == 1

            or

            epoch % cfg.print_every == 0

        ):

            print(

                f"Epoch {epoch:5d} | "

                f"Total = {loss.item():.5e} | "

                f"PDE = {loss_pde.item():.5e} | "

                f"BC = {loss_bc.item():.5e} | "

                f"IC = {loss_ic.item():.5e}"

            )

    return (

        model,

        transform,

        history

    )


# ================================================================
# VISUALIZATION 1:
# ACTUAL COLLOCATION POINTS
# ================================================================

def plot_collocation_points(

    transform

):

    """
    Visualize the actual training collocation points.

    This function generates a fresh set of collocation points.

    The points shown here are the same type of points used
    during training:

        Interior:
            random (xi,eta,t)

        Boundary:
            points on the four boundaries

        Initial condition:
            random spatial points at t=0
    """

    device = cfg.device

    # ------------------------------------------------------------
    # Generate actual collocation points
    # ------------------------------------------------------------

    (

        xi_eta_int,

        t_int

    ), (

        xi_eta_b,

        t_b

    ), (

        xi_eta_ic,

        t_ic

    ) = make_collocation(

        cfg,

        device

    )

    # ------------------------------------------------------------
    # Remove autograd requirements for plotting
    # ------------------------------------------------------------

    xi_eta_int_plot = (

        xi_eta_int

        .detach()

        .cpu()

    )

    t_int_plot = (

        t_int

        .detach()

        .cpu()

    )

    xi_eta_b_plot = (

        xi_eta_b

        .detach()

        .cpu()

    )

    t_b_plot = (

        t_b

        .detach()

        .cpu()

    )

    xi_eta_ic_plot = (

        xi_eta_ic

        .detach()

        .cpu()

    )

    # ============================================================
    # FIGURE 1:
    # COMPUTATIONAL DOMAIN
    # ============================================================

    fig, axes = plt.subplots(

        1,

        3,

        figsize=(18, 5)

    )

    # ------------------------------------------------------------
    # Interior points
    # ------------------------------------------------------------

    axes[0].scatter(

        xi_eta_int_plot[:, 0],

        xi_eta_int_plot[:, 1],

        c=t_int_plot[:, 0],

        s=5,

        alpha=0.6

    )

    axes[0].set_title(

        "Interior collocation points"

    )

    axes[0].set_xlabel(

        r"$\xi$"

    )

    axes[0].set_ylabel(

        r"$\eta$"

    )

    axes[0].set_xlim(

        0,

        1

    )

    axes[0].set_ylim(

        0,

        1

    )

    axes[0].set_aspect(

        "equal"

    )

    axes[0].grid(

        True,

        alpha=0.3

    )

    # ------------------------------------------------------------
    # Boundary points
    # ------------------------------------------------------------

    axes[1].scatter(

        xi_eta_b_plot[:, 0],

        xi_eta_b_plot[:, 1],

        c=t_b_plot[:, 0],

        s=8,

        alpha=0.8

    )

    axes[1].set_title(

        "Boundary collocation points"

    )

    axes[1].set_xlabel(

        r"$\xi$"

    )

    axes[1].set_ylabel(

        r"$\eta$"

    )

    axes[1].set_xlim(

        0,

        1

    )

    axes[1].set_ylim(

        0,

        1

    )

    axes[1].set_aspect(

        "equal"

    )

    axes[1].grid(

        True,

        alpha=0.3

    )

    # ------------------------------------------------------------
    # Initial-condition points
    # ------------------------------------------------------------

    axes[2].scatter(

        xi_eta_ic_plot[:, 0],

        xi_eta_ic_plot[:, 1],

        s=5,

        alpha=0.6

    )

    axes[2].set_title(

        "Initial-condition collocation points"

    )

    axes[2].set_xlabel(

        r"$\xi$"

    )

    axes[2].set_ylabel(

        r"$\eta$"

    )

    axes[2].set_xlim(

        0,

        1

    )

    axes[2].set_ylim(

        0,

        1

    )

    axes[2].set_aspect(

        "equal"

    )

    axes[2].grid(

        True,

        alpha=0.3

    )

    plt.suptitle(

        "Collocation points in the computational domain"

    )

    plt.tight_layout()

    plt.show()

    # ============================================================
    # FIGURE 2:
    # PHYSICAL CURVILINEAR DOMAIN
    # ============================================================

    with torch.no_grad():

        x_int, y_int = transform(

            xi_eta_int.detach()

        )

        x_b, y_b = transform(

            xi_eta_b.detach()

        )

        x_ic, y_ic = transform(

            xi_eta_ic.detach()

        )

    x_int = x_int.cpu()

    y_int = y_int.cpu()

    x_b = x_b.cpu()

    y_b = y_b.cpu()

    x_ic = x_ic.cpu()

    y_ic = y_ic.cpu()

    fig, axes = plt.subplots(

        1,

        3,

        figsize=(18, 5)

    )

    # ------------------------------------------------------------
    # Physical interior points
    # ------------------------------------------------------------

    axes[0].scatter(

        x_int,

        y_int,

        c=t_int_plot[:, 0],

        s=5,

        alpha=0.6

    )

    axes[0].set_title(

        "Interior collocation points"

    )

    axes[0].set_xlabel(

        "$x$"

    )

    axes[0].set_ylabel(

        "$y$"

    )

    axes[0].set_aspect(

        "equal"

    )

    axes[0].grid(

        True,

        alpha=0.3

    )

    # ------------------------------------------------------------
    # Physical boundary points
    # ------------------------------------------------------------

    axes[1].scatter(

        x_b,

        y_b,

        c=t_b_plot[:, 0],

        s=8,

        alpha=0.8

    )

    axes[1].set_title(

        "Boundary collocation points"

    )

    axes[1].set_xlabel(

        "$x$"

    )

    axes[1].set_ylabel(

        "$y$"

    )

    axes[1].set_aspect(

        "equal"

    )

    axes[1].grid(

        True,

        alpha=0.3

    )

    # ------------------------------------------------------------
    # Physical initial-condition points
    # ------------------------------------------------------------

    axes[2].scatter(

        x_ic,

        y_ic,

        s=5,

        alpha=0.6

    )

    axes[2].set_title(

        "Initial-condition collocation points"

    )

    axes[2].set_xlabel(

        "$x$"

    )

    axes[2].set_ylabel(

        "$y$"

    )

    axes[2].set_aspect(

        "equal"

    )

    axes[2].grid(

        True,

        alpha=0.3

    )

    plt.suptitle(

        "Collocation points in the physical curvilinear domain"

    )

    plt.tight_layout()

    plt.show()

    # ============================================================
    # FIGURE 3:
    # SPACE-TIME DISTRIBUTION
    # ============================================================

    fig = plt.figure(

        figsize=(9, 7)

    )

    ax = fig.add_subplot(

        111,

        projection="3d"

    )

    ax.scatter(

        xi_eta_int_plot[:, 0],

        xi_eta_int_plot[:, 1],

        t_int_plot[:, 0],

        s=4,

        alpha=0.5

    )

    ax.set_xlabel(

        r"$\xi$"

    )

    ax.set_ylabel(

        r"$\eta$"

    )

    ax.set_zlabel(

        "$t$"

    )

    ax.set_title(

        "Interior space-time collocation points"

    )

    plt.tight_layout()

    plt.show()


# ================================================================
# VISUALIZATION 2:
# EVALUATION POINTS FOR PLOTTING
# ================================================================

def create_evaluation_points():

    """
    IMPORTANT:

    These points are NOT training collocation points.

    They are regular points used only for visualization.

        xi = linspace(0,1,Nx_plot)

        eta = linspace(0,1,Ny_plot)
    """

    device = cfg.device

    xi = torch.linspace(

        0.0,

        1.0,

        cfg.Nx_plot,

        device=device

    )

    eta = torch.linspace(

        0.0,

        1.0,

        cfg.Ny_plot,

        device=device

    )

    XI, ETA = torch.meshgrid(

        xi,

        eta,

        indexing="ij"

    )

    evaluation_points = torch.stack(

        [

            XI.reshape(-1),

            ETA.reshape(-1)

        ],

        dim=1

    )

    return (

        XI,

        ETA,

        evaluation_points

    )


# ================================================================
# VISUALIZATION 3:
# COORDINATE TRANSFORMATION
# ================================================================

def plot_coordinate_mapping(

    transform

):

    device = cfg.device

    n = 21

    xi = torch.linspace(

        0,

        1,

        n,

        device=device

    )

    eta = torch.linspace(

        0,

        1,

        n,

        device=device

    )

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(12, 5)

    )

    # ------------------------------------------------------------
    # Computational domain
    # ------------------------------------------------------------

    for e in eta:

        axes[0].plot(

            xi.detach().cpu(),

            torch.full_like(

                xi,

                e

            ).detach().cpu()

        )

    for x in xi:

        axes[0].plot(

            torch.full_like(

                eta,

                x

            ).detach().cpu(),

            eta.detach().cpu()

        )

    axes[0].set_title(

        "Computational domain"

    )

    axes[0].set_xlabel(

        r"$\xi$"

    )

    axes[0].set_ylabel(

        r"$\eta$"

    )

    axes[0].set_aspect(

        "equal"

    )

    # ------------------------------------------------------------
    # Physical domain
    # ------------------------------------------------------------

    for e in eta:

        xi_eta_line = torch.stack(

            [

                xi,

                torch.full_like(

                    xi,

                    e

                )

            ],

            dim=1

        )

        x, y = transform(

            xi_eta_line

        )

        axes[1].plot(

            x.detach().cpu(),

            y.detach().cpu()

        )

    for x0 in xi:

        xi_eta_line = torch.stack(

            [

                torch.full_like(

                    eta,

                    x0

                ),

                eta

            ],

            dim=1

        )

        x, y = transform(

            xi_eta_line

        )

        axes[1].plot(

            x.detach().cpu(),

            y.detach().cpu()

        )

    axes[1].set_title(

        "Physical curvilinear domain"

    )

    axes[1].set_xlabel(

        "$x$"

    )

    axes[1].set_ylabel(

        "$y$"

    )

    axes[1].set_aspect(

        "equal"

    )

    plt.tight_layout()

    plt.show()


# ================================================================
# VISUALIZATION 4:
# TRAINING HISTORY
# ================================================================

def plot_training_history(

    history

):

    epochs = np.arange(

        1,

        len(

            history["total"]

        )

        +

        1

    )

    plt.figure(

        figsize=(8, 6)

    )

    plt.semilogy(

        epochs,

        history["total"],

        label="Total loss"

    )

    plt.semilogy(

        epochs,

        history["pde"],

        label="PDE loss"

    )

    plt.semilogy(

        epochs,

        history["bc"],

        label="BC loss"

    )

    plt.semilogy(

        epochs,

        history["ic"],

        label="IC loss"

    )

    plt.xlabel(

        "Epoch"

    )

    plt.ylabel(

        "Loss"

    )

    plt.title(

        "Training convergence"

    )

    plt.grid(

        True,

        which="both",

        alpha=0.3

    )

    plt.legend()

    plt.tight_layout()

    plt.show()


# ================================================================
# VISUALIZATION 5:
# GEOMETRIC METRICS
# ================================================================

def plot_geometry_metrics(

    transform

):

    (

        XI,

        ETA,

        evaluation_points

    ) = create_evaluation_points()

    evaluation_points = (

        evaluation_points

        .clone()

        .detach()

        .requires_grad_(True)

    )

    (

        x,

        y,

        g11,

        g12,

        g22,

        detg,

        sqrtg,

        detJ

    ) = transform.metric_autograd(

        evaluation_points

    )

    Nx = cfg.Nx_plot

    Ny = cfg.Ny_plot

    X = x.reshape(

        Nx,

        Ny

    ).detach().cpu().numpy()

    Y = y.reshape(

        Nx,

        Ny

    ).detach().cpu().numpy()

    quantities = [

        (

            r"$\sqrt{|g|}$",

            sqrtg

        ),

        (

            r"$|\det(J)|$",

            torch.abs(detJ)

        ),

        (

            r"$g_{11}$",

            g11

        ),

        (

            r"$g_{12}$",

            g12

        ),

        (

            r"$g_{22}$",

            g22

        )

    ]

    fig, axes = plt.subplots(

        1,

        len(quantities),

        figsize=(20, 4)

    )

    for ax, (

        title,

        quantity

    ) in zip(

        axes,

        quantities

    ):

        Q = quantity.reshape(

            Nx,

            Ny

        ).detach().cpu().numpy()

        pc = ax.pcolormesh(

            X,

            Y,

            Q,

            shading="auto"

        )

        ax.set_title(

            title

        )

        ax.set_xlabel(

            "$x$"

        )

        ax.set_ylabel(

            "$y$"

        )

        ax.set_aspect(

            "equal"

        )

        fig.colorbar(

            pc,

            ax=ax,

            shrink=0.8

        )

    fig.suptitle(

        "Geometric quantities"

    )

    plt.tight_layout()

    plt.show()


# ================================================================
# EVALUATE SOLUTION
# ================================================================

def evaluate_solution(

    model,

    transform,

    t_value

):

    (

        XI,

        ETA,

        evaluation_points

    ) = create_evaluation_points()

    device = cfg.device

    n_points = evaluation_points.shape[0]

    t = torch.full(

        (

            n_points,

            1

        ),

        t_value,

        device=device

    )

    inp = torch.cat(

        [

            evaluation_points,

            t

        ],

        dim=1

    )

    with torch.no_grad():

        u = model(

            inp

        )

        x, y = transform(

            evaluation_points

        )

    X = x.reshape(

        cfg.Nx_plot,

        cfg.Ny_plot

    ).cpu().numpy()

    Y = y.reshape(

        cfg.Nx_plot,

        cfg.Ny_plot

    ).cpu().numpy()

    U = u.reshape(

        cfg.Nx_plot,

        cfg.Ny_plot

    ).cpu().numpy()

    return (

        X,

        Y,

        U

    )


# ================================================================
# VISUALIZATION 6:
# TEMPERATURE SNAPSHOTS
# ================================================================

def plot_temperature_snapshots(

    model,

    transform

):

    times = [

        0.0,

        cfg.T / 3.0,

        2.0 * cfg.T / 3.0,

        cfg.T

    ]

    snapshots = []

    for t in times:

        X, Y, U = evaluate_solution(

            model,

            transform,

            t

        )

        snapshots.append(

            (

                X,

                Y,

                U

            )

        )

    vmin = min(

        np.min(U)

        for _, _, U in snapshots

    )

    vmax = max(

        np.max(U)

        for _, _, U in snapshots

    )

    fig, axes = plt.subplots(

        1,

        len(times),

        figsize=(16, 4),

        constrained_layout=True

    )

    pc = None

    for ax, t, (

        X,

        Y,

        U

    ) in zip(

        axes,

        times,

        snapshots

    ):

        pc = ax.pcolormesh(

            X,

            Y,

            U,

            shading="auto",

            vmin=vmin,

            vmax=vmax

        )

        ax.set_title(

            f"$t={t:.2f}$"

        )

        ax.set_xlabel(

            "$x$"

        )

        ax.set_ylabel(

            "$y$"

        )

        ax.set_aspect(

            "equal"

        )

    fig.colorbar(

        pc,

        ax=axes,

        shrink=0.8,

        label="Temperature $u$"

    )

    fig.suptitle(

        "Transient temperature evolution"

    )

    plt.show()


# ================================================================
# VISUALIZATION 7:
# 3D TEMPERATURE SURFACE
# ================================================================

def plot_3d_temperature(

    model,

    transform,

    t_value

):

    X, Y, U = evaluate_solution(

        model,

        transform,

        t_value

    )

    fig = plt.figure(

        figsize=(9, 7)

    )

    ax = fig.add_subplot(

        111,

        projection="3d"

    )

    surface = ax.plot_surface(

        X,

        Y,

        U,

        cmap="inferno",

        linewidth=0,

        antialiased=True

    )

    ax.set_xlabel(

        "$x$"

    )

    ax.set_ylabel(

        "$y$"

    )

    ax.set_zlabel(

        "$u$"

    )

    ax.set_title(

        f"Temperature field at t={t_value:.2f}"

    )

    fig.colorbar(

        surface,

        ax=ax,

        shrink=0.7,

        label="u"

    )

    plt.tight_layout()

    plt.show()


# ================================================================
# PDE RESIDUAL
# ================================================================

def evaluate_pde_residual(

    model,

    transform,

    t_value

):

    (

        XI,

        ETA,

        evaluation_points

    ) = create_evaluation_points()

    device = cfg.device

    evaluation_points = (

        evaluation_points

        .clone()

        .detach()

        .requires_grad_(True)

    )

    t = torch.full(

        (

            evaluation_points.shape[0],

            1

        ),

        t_value,

        device=device,

        requires_grad=True

    )

    inp = torch.cat(

        [

            evaluation_points,

            t

        ],

        dim=1

    )

    u = model(

        inp

    )

    (

        lap,

        x,

        y,

        detg,

        sqrtg,

        detJ

    ) = laplace_physical_autograd(

        u,

        evaluation_points,

        transform

    )

    u_t = autograd.grad(

        u,

        t,

        torch.ones_like(u),

        create_graph=False,

        retain_graph=True

    )[0]

    f = forcing(

        x,

        y,

        t

    )

    residual = (

        u_t

        -

        cfg.alpha * lap

        -

        f

    )

    X = x.reshape(

        cfg.Nx_plot,

        cfg.Ny_plot

    ).detach().cpu().numpy()

    Y = y.reshape(

        cfg.Nx_plot,

        cfg.Ny_plot

    ).detach().cpu().numpy()

    R = residual.reshape(

        cfg.Nx_plot,

        cfg.Ny_plot

    ).detach().cpu().numpy()

    return (

        X,

        Y,

        R

    )


# ================================================================
# VISUALIZATION 8:
# PDE RESIDUAL
# ================================================================

def plot_pde_residual(

    model,

    transform

):

    times = [

        0.0,

        cfg.T / 3.0,

        2.0 * cfg.T / 3.0,

        cfg.T

    ]

    fig, axes = plt.subplots(

        1,

        len(times),

        figsize=(16, 4),

        constrained_layout=True

    )

    residuals = []

    for t in times:

        X, Y, R = evaluate_pde_residual(

            model,

            transform,

            t

        )

        residuals.append(

            (

                X,

                Y,

                R

            )

        )

    max_abs = max(

        np.max(

            np.abs(R)

        )

        for _, _, R in residuals

    )

    pc = None

    for ax, t, (

        X,

        Y,

        R

    ) in zip(

        axes,

        times,

        residuals

    ):

        pc = ax.pcolormesh(

            X,

            Y,

            np.abs(R),

            shading="auto",

            vmin=0.0,

            vmax=max_abs

        )

        ax.set_title(

            f"$|R_{{PDE}}|$, t={t:.2f}"

        )

        ax.set_xlabel(

            "$x$"

        )

        ax.set_ylabel(

            "$y$"

        )

        ax.set_aspect(

            "equal"

        )

    fig.colorbar(

        pc,

        ax=axes,

        shrink=0.8,

        label=r"$|R_{\mathrm{PDE}}|$"

    )

    fig.suptitle(

        "PDE residual"

    )

    plt.show()


# ================================================================
# INITIAL CONDITION
# ================================================================

def evaluate_initial_condition(

    model,

    transform

):

    (

        XI,

        ETA,

        evaluation_points

    ) = create_evaluation_points()

    device = cfg.device

    t_zero = torch.zeros(

        (

            evaluation_points.shape[0],

            1

        ),

        device=device

    )

    inp = torch.cat(

        [

            evaluation_points,

            t_zero

        ],

        dim=1

    )

    with torch.no_grad():

        u_pred = model(

            inp

        )

        u_exact = initial_condition(

            evaluation_points

        )

        x, y = transform(

            evaluation_points

        )

    X = x.reshape(

        cfg.Nx_plot,

        cfg.Ny_plot

    ).cpu().numpy()

    Y = y.reshape(

        cfg.Nx_plot,

        cfg.Ny_plot

    ).cpu().numpy()

    U_pred = u_pred.reshape(

        cfg.Nx_plot,

        cfg.Ny_plot

    ).cpu().numpy()

    U_exact = u_exact.reshape(

        cfg.Nx_plot,

        cfg.Ny_plot

    ).cpu().numpy()

    error = np.abs(

        U_pred

        -

        U_exact

    )

    return (

        X,

        Y,

        U_pred,

        U_exact,

        error

    )


def plot_initial_condition(

    model,

    transform

):

    (

        X,

        Y,

        U_pred,

        U_exact,

        error

    ) = evaluate_initial_condition(

        model,

        transform

    )

    fig, axes = plt.subplots(

        1,

        3,

        figsize=(15, 4),

        constrained_layout=True

    )

    data = [

        (

            U_pred,

            "Predicted $u(x,y,0)$"

        ),

        (

            U_exact,

            "Prescribed $u_0(x,y)$"

        ),

        (

            error,

            "Absolute error"

        )

    ]

    for ax, (

        U,

        title

    ) in zip(

        axes,

        data

    ):

        pc = ax.pcolormesh(

            X,

            Y,

            U,

            shading="auto"

        )

        ax.set_title(

            title

        )

        ax.set_xlabel(

            "$x$"

        )

        ax.set_ylabel(

            "$y$"

        )

        ax.set_aspect(

            "equal"

        )

        fig.colorbar(

            pc,

            ax=ax,

            shrink=0.8

        )

    plt.show()


# ================================================================
# BOUNDARY ERROR
# ================================================================

def evaluate_boundary_error(

    model,

    transform,

    n_space=150,

    n_time=150

):

    device = cfg.device

    s = torch.linspace(

        0.0,

        1.0,

        n_space,

        device=device

    )

    t = torch.linspace(

        0.0,

        cfg.T,

        n_time,

        device=device

    )

    S, T_grid = torch.meshgrid(

        s,

        t,

        indexing="ij"

    )

    S_flat = S.reshape(

        -1,

        1

    )

    T_flat = T_grid.reshape(

        -1,

        1

    )

    boundaries = [

        torch.cat(

            [

                torch.zeros_like(S_flat),

                S_flat

            ],

            dim=1

        ),

        torch.cat(

            [

                torch.ones_like(S_flat),

                S_flat

            ],

            dim=1

        ),

        torch.cat(

            [

                S_flat,

                torch.zeros_like(S_flat)

            ],

            dim=1

        ),

        torch.cat(

            [

                S_flat,

                torch.ones_like(S_flat)

            ],

            dim=1

        )

    ]

    names = [

        "Left",

        "Right",

        "Bottom",

        "Top"

    ]

    errors = []

    with torch.no_grad():

        for boundary in boundaries:

            inp = torch.cat(

                [

                    boundary,

                    T_flat

                ],

                dim=1

            )

            u_pred = model(

                inp

            )

            x, y = transform(

                boundary

            )

            u_exact = boundary_u(

                x,

                y,

                T_flat

            )

            error = torch.abs(

                u_pred

                -

                u_exact

            )

            errors.append(

                error.reshape(

                    n_space,

                    n_time

                ).cpu().numpy()

            )

    return (

        s.cpu().numpy(),

        t.cpu().numpy(),

        errors,

        names

    )


def plot_boundary_error(

    model,

    transform

):

    (

        s,

        t,

        errors,

        names

    ) = evaluate_boundary_error(

        model,

        transform

    )

    fig, axes = plt.subplots(

        1,

        4,

        figsize=(18, 4),

        constrained_layout=True

    )

    max_error = max(

        np.max(E)

        for E in errors

    )

    for ax, E, name in zip(

        axes,

        errors,

        names

    ):

        pc = ax.pcolormesh(

            t,

            s,

            E,

            shading="auto",

            vmin=0.0,

            vmax=max_error

        )

        ax.set_title(

            f"{name} boundary"

        )

        ax.set_xlabel(

            "Time"

        )

        ax.set_ylabel(

            "Boundary coordinate"

        )

        fig.colorbar(

            pc,

            ax=ax,

            shrink=0.8

        )

    fig.suptitle(

        "Boundary-condition error"

    )

    plt.show()


# ================================================================
# THERMAL ENERGY
# ================================================================

def compute_thermal_energy(

    model,

    transform,

    t_value,

    n=150

):

    device = cfg.device

    xi = torch.linspace(

        0.0,

        1.0,

        n,

        device=device

    )

    eta = torch.linspace(

        0.0,

        1.0,

        n,

        device=device

    )

    XI, ETA = torch.meshgrid(

        xi,

        eta,

        indexing="ij"

    )

    evaluation_points = torch.stack(

        [

            XI.reshape(-1),

            ETA.reshape(-1)

        ],

        dim=1

    )

    evaluation_points.requires_grad_(

        True

    )

    t = torch.full(

        (

            evaluation_points.shape[0],

            1

        ),

        t_value,

        device=device

    )

    inp = torch.cat(

        [

            evaluation_points,

            t

        ],

        dim=1

    )

    with torch.no_grad():

        u = model(

            inp

        )

    (

        x,

        y,

        g11,

        g12,

        g22,

        detg,

        sqrtg,

        detJ

    ) = transform.metric_autograd(

        evaluation_points

    )

    integrand = (

        u**2

        *

        sqrtg.detach()

    )

    energy = torch.mean(

        integrand

    )

    return energy.item()


def plot_thermal_energy(

    model,

    transform

):

    times = np.linspace(

        0.0,

        cfg.T,

        cfg.n_time_plot

    )

    energies = []

    for t in times:

        energies.append(

            compute_thermal_energy(

                model,

                transform,

                float(t)

            )

        )

    plt.figure(

        figsize=(8, 5)

    )

    plt.plot(

        times,

        energies,

        linewidth=2

    )

    plt.xlabel(

        "Time"

    )

    plt.ylabel(

        r"$E(t)=\int_{\Omega}u^2\,d\Omega$"

    )

    plt.title(

        "Thermal energy decay"

    )

    plt.grid(

        True,

        alpha=0.3

    )

    plt.tight_layout()

    plt.show()


# ================================================================
# TEMPORAL EVOLUTION
# ================================================================

def plot_temporal_evolution(

    model,

    transform

):

    device = cfg.device

    points = torch.tensor(

        [

            [0.25, 0.25],

            [0.50, 0.50],

            [0.75, 0.75]

        ],

        dtype=torch.float32,

        device=device

    )

    times = torch.linspace(

        0.0,

        cfg.T,

        cfg.n_time_plot,

        device=device

    )

    plt.figure(

        figsize=(8, 5)

    )

    with torch.no_grad():

        for point in points:

            point_repeat = point.unsqueeze(

                0

            ).repeat(

                times.shape[0],

                1

            )

            t_column = times.reshape(

                -1,

                1

            )

            inp = torch.cat(

                [

                    point_repeat,

                    t_column

                ],

                dim=1

            )

            u = model(

                inp

            ).squeeze()

            label = (

                f"$\\xi={point[0].item():.2f}, "

                f"\\eta={point[1].item():.2f}$"

            )

            plt.plot(

                times.cpu(),

                u.cpu(),

                label=label

            )

    plt.xlabel(

        "Time"

    )

    plt.ylabel(

        "Temperature $u$"

    )

    plt.title(

        "Temporal evolution at selected points"

    )

    plt.grid(

        True,

        alpha=0.3

    )

    plt.legend()

    plt.tight_layout()

    plt.show()


# ================================================================
# MAIN
# ================================================================

if __name__ == "__main__":

    # ------------------------------------------------------------
    # TRAIN MODEL
    # ------------------------------------------------------------

    (

        model,

        transform,

        history

    ) = train()

    # ------------------------------------------------------------
    # MODEL SIZE
    # ------------------------------------------------------------

    n_parameters = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad

    )

    print()

    print(

        f"Trainable parameters: {n_parameters:,}"

    )

    # ------------------------------------------------------------
    # 1. COLLOCATION POINT VISUALIZATION
    # ------------------------------------------------------------

    plot_collocation_points(

        transform

    )

    # ------------------------------------------------------------
    # 2. COORDINATE MAPPING
    # ------------------------------------------------------------

    plot_coordinate_mapping(

        transform

    )

    # ------------------------------------------------------------
    # 3. TRAINING CONVERGENCE
    # ------------------------------------------------------------

    plot_training_history(

        history

    )

    # ------------------------------------------------------------
    # 4. GEOMETRIC METRICS
    # ------------------------------------------------------------

    plot_geometry_metrics(

        transform

    )

    # ------------------------------------------------------------
    # 5. TEMPERATURE SNAPSHOTS
    # ------------------------------------------------------------

    plot_temperature_snapshots(

        model,

        transform

    )

    # ------------------------------------------------------------
    # 6. 3D TEMPERATURE FIELD
    # ------------------------------------------------------------

    plot_3d_temperature(

        model,

        transform,

        t_value=cfg.T / 2.0

    )

    # ------------------------------------------------------------
    # 7. PDE RESIDUAL
    # ------------------------------------------------------------

    plot_pde_residual(

        model,

        transform

    )

    # ------------------------------------------------------------
    # 8. INITIAL CONDITION
    # ------------------------------------------------------------

    plot_initial_condition(

        model,

        transform

    )

    # ------------------------------------------------------------
    # 9. BOUNDARY ERROR
    # ------------------------------------------------------------

    plot_boundary_error(

        model,

        transform

    )

    # ------------------------------------------------------------
    # 10. THERMAL ENERGY
    # ------------------------------------------------------------

    plot_thermal_energy(

        model,

        transform

    )

    # ------------------------------------------------------------
    # 11. TEMPORAL EVOLUTION
    # ------------------------------------------------------------

    plot_temporal_evolution(

        model,

        transform

    )

    print()

    print(

        "All computations completed successfully."

    )