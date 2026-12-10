# fsi-ngsolve-ale
ALE fluid–structure interaction solver in NGSolve
# Fluid–Structure Interaction of an Elastic Obstacle in a Channel (NGSolve)

ALE finite element simulation of laminar channel flow around a thin elastic obstacle, coupling incompressible Navier–Stokes with a St. Venant–Kirchhoff solid in NGSolve. The study looks at how the fluid–solid density ratio changes the coupled dynamics.

Course project for *Fluid-Structure Interactions*, M.Sc. Computational Methods in Engineering, Otto von Guericke University Magdeburg (Summer 2025).

![Domain and mesh](images/geometry_mesh.png)

## Problem
- Channel 2.5 × 0.5 with an elastic obstacle (0.02 × 0.25) clamped at x = 0.49
- Parabolic inflow, v_in = 1.5·v_max·y(0.5 − y)/0.25², v_max = 0.2
- No-slip walls, stress-free outlet, t ∈ [0, 5]
- Monitor point: obstacle tip (0.5, 0.25)

## Method
| Item | Choice |
|---|---|
| Fluid | Incompressible Navier–Stokes in ALE form, ν_f = 0.001 |
| Solid | St. Venant–Kirchhoff, μ_s = 0.5·10⁶, ν_s = 0.4 |
| Elements | P3 velocity/deformation, P2 pressure, curved elements (order 3) |
| Mesh | Unstructured triangular, max. element size 0.04 |
| Time stepping | Crank–Nicolson, Δt = 0.005 |
| Nonlinear solver | Newton, tolerance 1e-4, static condensation |
| Mesh motion | Neo-Hookean extension, stiffened near obstacle corners |
| Initial state | Steady Stokes solution |

## Mesh study (Case 1)
| Unknowns | Tip deformation | Change |
|---|---|---|
| 25 392 | 0.096489 | – |
| 30 263 | 0.096525 | +0.04 % |
| 37 174 | 0.096683 | +0.16 % |

The tip deformation changes by less than 0.2 %, so the solution is mesh-independent.

## Results
| Case | ρ_f | ρ_s | Behaviour | Max. tip displacement |
|---|---|---|---|---|
| 1 | 1000 | 1000 | Steady deflection | ≈ 0.11 |

https://github.com/user-attachments/assets/2e5734c5-7e4c-44ac-bfb0-8ba357d18f46


| 2 | 100 | 10 000 | Oscillation | ≈ 0.029 (t ≈ 1.3) |


https://github.com/user-attachments/assets/0cc38fe3-4703-4bc2-b1bc-7722dd2785cb


| 3 | 10 000 | 100 | Large deformation, diverges at t ≈ 1.6 | ≈ 0.19 |

![Case 1 velocity]


A heavy solid in a light fluid oscillates. A light solid in a dense fluid deforms strongly and is the hardest case numerically (added-mass effect).

## How to run
```bash
pip install ngsolve matplotlib
python fsi_elastic_obstacle.py
```
Set `CASE = 1`, `2` or `3` at the top of the script to choose the density ratio.

Output:
- `deformation_caseN.png`: x/y tip deformation over time
- `vtk/solution_caseN*.vtu`: fields for ParaView

## Files
- `fsi_elastic_obstacle.py`: simulation script
- `FSI_Report_Nagappa.pdf`: short report with results and discussion

## Author
Manjunatha T Nagappa
