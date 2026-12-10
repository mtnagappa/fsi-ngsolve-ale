"""
Fluid-structure interaction of an elastic obstacle in a channel (ALE, NGSolve).

Incompressible Navier-Stokes (fluid) coupled with a St. Venant-Kirchhoff solid,
P3/P2 finite elements, Crank-Nicolson time stepping, Newton solver.
Monitors the x- and y-deformation at the obstacle tip (0.5, 0.25).

Author: Manjunatha T Nagappa
Course: Fluid-Structure Interactions, OvGU Magdeburg, Summer 2025
"""

import os
import matplotlib.pyplot as plt
from ngsolve import *
from netgen.occ import *

# ------------------------------------------------------------------------------
# Case selection: (fluid density, solid density)
#   1: rhof = 1000,  rhos = 1000   -> steady deflection
#   2: rhof = 100,   rhos = 10000  -> oscillation
#   3: rhof = 10000, rhos = 100    -> large deformation (diverges around t = 1.6)
# ------------------------------------------------------------------------------
CASES = {1: (1000, 1000), 2: (100, 10000), 3: (10000, 100)}
CASE = 1
rhof, rhos = CASES[CASE]

# ------------------------------------------------------------------------------
# Geometry and mesh
# ------------------------------------------------------------------------------
rect = Rectangle(2.5, 0.5).Face()
rect.faces.name = "fluid"
rect.edges.Min(X).name = "inlet"
rect.edges.Max(X).name = "outlet"
rect.edges.Min(Y).name = "wall"
rect.edges.Max(Y).name = "wall"

solid = MoveTo(0.49, 0).Rectangle(0.02, 0.25).Face()
solid.faces.name = "solid"
solid.edges.name = "interface"

fluiddomain = rect - solid
domain = Glue([fluiddomain, solid])

mesh = Mesh(OCCGeometry(domain, dim=2).GenerateMesh(maxh=0.04))
mesh.Curve(3)

# ------------------------------------------------------------------------------
# Physical parameters
# ------------------------------------------------------------------------------
nuf = 0.001                              # fluid kinematic viscosity
mus = 0.5e6                              # solid shear modulus
nus = 0.4                                # solid Poisson ratio
ls = 2 * mus * nus / (1 - 2 * nus)       # first Lame parameter

velmean = 0.2                            # v_max in the inflow profile
tau = 0.005                              # time step
tend = 5.0                               # end time

# ------------------------------------------------------------------------------
# Finite element spaces
# ------------------------------------------------------------------------------
kv, kp = 3, 2                                                    # velocity / pressure degree
V = VectorH1(mesh, order=kv, dirichlet="inlet|wall")             # velocity
Q = H1(mesh, order=kp, definedon="fluid")                        # pressure
W = VectorH1(mesh, order=kv, dirichlet="inlet|wall|outlet")      # deformation

X = V * Q * W
Y = V * Q
(u, p, d), (v, q, w) = X.TnT()

gfu = GridFunction(X)
gfu_old = GridFunction(X)
velocity, pressure, deformation = gfu.components
velocity_old, pressure_old, deformation_old = gfu_old.components

print("Case", CASE, "| rhof =", rhof, "| rhos =", rhos)
print("Number of unknowns N =", sum(len(c.vec) for c in gfu.components))

# ------------------------------------------------------------------------------
# Kinematics and material laws
# ------------------------------------------------------------------------------
I = Id(mesh.dim)

def CalcStrain(A):
    F = A + I
    C = F.trans * F
    E = 0.5 * (C - I)
    J = Det(F)
    Finv = Inv(F)
    return F, C, E, J, Finv

def StressSVK(E):        # St. Venant-Kirchhoff (2nd Piola-Kirchhoff stress)
    return mus * E + ls / 2.0 * Trace(E) * I

def NeoHookStress(C, mu=1, lam=1):   # energy density for the ALE mesh extension
    return 0.5 * mu * (Trace(C - I) + 2 * mu / lam * Det(C) ** (-lam / 2 / mu) - 1)

# ------------------------------------------------------------------------------
# Variational formulation (Crank-Nicolson in time)
# ------------------------------------------------------------------------------
a = BilinearForm(X, symmetric=False, check_unused=False, condense=True)
tc = False

F, C, E, J, Finv = CalcStrain(Grad(d))
F_old, C_old, E_old, J_old, Finv_old = CalcStrain(Grad(deformation_old))
gradu_old = Grad(velocity_old)

# Fluid: Navier-Stokes in ALE form
a += (rhof / tau * InnerProduct(0.5 * (J + J_old) * (u - velocity_old), v)).Compile(tc, wait=True) * dx("fluid")
a += (0.5 * rhof * nuf * InnerProduct(2.0 * J * Sym(Grad(u) * Finv) * Finv.trans, Grad(v))).Compile(tc, wait=True) * dx("fluid")
a += (0.5 * rhof * nuf * InnerProduct(2.0 * J_old * Sym(gradu_old * Finv_old) * Finv_old.trans, Grad(v))).Compile(tc, wait=True) * dx("fluid")
a += (0.5 * rhof * InnerProduct(J * (Grad(u) * Finv) * u, v)).Compile(tc, wait=True) * dx("fluid")
a += (0.5 * rhof * InnerProduct(J_old * (gradu_old * Finv_old) * velocity_old, v)).Compile(tc, wait=True) * dx("fluid")
a += (-0.5 * rhof * InnerProduct(J * (Grad(u) * Finv) * (d - deformation_old) / tau, v)).Compile(tc, wait=True) * dx("fluid")
a += (-0.5 * rhof * InnerProduct(J_old * (gradu_old * Finv_old) * (d - deformation_old) / tau, v)).Compile(tc, wait=True) * dx("fluid")
a += (-J * p * Trace(Grad(v) * Finv)).Compile(tc, wait=True) * dx("fluid")
a += (J * Trace(Grad(u) * Finv) * q).Compile(tc, wait=True) * dx("fluid")

# Solid: St. Venant-Kirchhoff, Lagrangian form
a += (rhos / tau * InnerProduct(u - velocity_old, v)).Compile(tc, wait=True) * dx("solid")
a += (0.5 * InnerProduct(F * StressSVK(E), Grad(v))).Compile(tc, wait=True) * dx("solid")
a += (0.5 * InnerProduct(F_old * StressSVK(E_old), Grad(v))).Compile(tc, wait=True) * dx("solid")
a += (InnerProduct(0.5 * (u + velocity_old) - 1.0 / tau * (d - deformation_old), w)).Compile(tc, wait=True) * dx("solid")

# ALE extension: stiffened near the obstacle corners
def minCF(a_, b_):
    return IfPos(a_ - b_, b_, a_)

gf_dist = GridFunction(H1(mesh, order=kv))
gf_dist.Set(minCF((x - 0.49) ** 2 + (y - 0.25) ** 2,
                  (x - 0.51) ** 2 + (y - 0.25) ** 2))
a += Variation((1e-20 * mus * (1 / sqrt(gf_dist * gf_dist + 1e-12)) * NeoHookStress(C)).Compile(tc, wait=True) * dx("fluid"))

# ------------------------------------------------------------------------------
# Stokes problem for the initial solution
# ------------------------------------------------------------------------------
stokes = BilinearForm(Y, symmetric=True, check_unused=False)
stokes += (nuf * rhof * 2 * InnerProduct(Sym(Grad(u)), Sym(Grad(v)))
           - div(u) * q - div(v) * p - 1e-8 * p * q) * dx("fluid")
stokes.Assemble()

bt_stokes = Y.FreeDofs() & ~Y.GetDofs(mesh.Materials("solid"))
bt_stokes &= ~Y.GetDofs(mesh.Boundaries("wall|inlet|interface"))
bt_stokes[V.ndof:] = True

gf_stokes = GridFunction(Y)
res_stokes = gf_stokes.vec.CreateVector()
inv_stokes = stokes.mat.Inverse(bt_stokes, inverse="sparsecholesky")

uin = CoefficientFunction((1.5 * velmean * y * (0.5 - y) / (0.25 * 0.25), 0))
gf_stokes.components[0].Set(uin, definedon=mesh.Boundaries("inlet"))
res_stokes.data = stokes.mat * gf_stokes.vec
gf_stokes.vec.data -= inv_stokes * res_stokes

velocity.vec.data = gf_stokes.components[0].vec
pressure.vec.data = gf_stokes.components[1].vec
deformation.Set((0, 0))
gfu_old.vec.data = gfu.vec

# ------------------------------------------------------------------------------
# Time loop
# ------------------------------------------------------------------------------
os.makedirs("vtk", exist_ok=True)
vtk = VTKOutput(ma=mesh, coefs=[velocity, pressure, deformation],
                names=["velocity", "pressure", "deformation"],
                filename=f"vtk/solution_case{CASE}", subdivision=3, legacy=False)

times, def_x, def_y = [], [], []
nsteps = int(1e-10 + tend / tau)

for i in range(nsteps):
    t = tau * (i + 1)
    solvers.Newton(a, gfu, maxit=10, maxerr=1e-4, printing=False)

    tip = deformation(mesh(0.5, 0.25))
    times.append(t)
    def_x.append(tip[0])
    def_y.append(tip[1])

    if i % 4 == 3:                       # write output every 0.02 s
        print(f"step {i + 1}/{nsteps}, t = {t:.3f}", end="\r")
        vtk.Do(t)

    gfu_old.vec.data = gfu.vec

# ------------------------------------------------------------------------------
# Post-processing
# ------------------------------------------------------------------------------
plt.figure(figsize=(10, 5))
plt.plot(times, def_x, label="x-deformation", color="blue")
plt.plot(times, def_y, label="y-deformation", color="red")
plt.xlabel("Time [s]")
plt.ylabel("Deformation")
plt.title(f"Deformation at (0.5, 0.25), case {CASE}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"deformation_case{CASE}.png", dpi=150)
plt.show()

print("\nTime\tx-deformation\ty-deformation")
for t_val, xd, yd in zip(times, def_x, def_y):
    if round(t_val / tau) % 4 == 0:
        print(f"{t_val:.2f}\t{xd:.6e}\t{yd:.6e}")
