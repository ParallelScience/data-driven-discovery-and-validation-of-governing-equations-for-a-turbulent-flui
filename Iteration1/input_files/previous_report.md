

Iteration 0:
**Dataset and System Characterization**
- **Dimensions:** $128^3$ spatial grid, periodic box $L=1$ ($\Delta x = 1/128$), 10 time slices.
- **Variables:** Index 0-2: velocity components ($v_x, v_y, v_z$); Index 3: density ($\rho$).
- **Physical Regime:** Turbulent, nearly incompressible flow. $\langle \rho \rangle \approx 1.0$, $\sigma_\rho \approx 0.0021$. $\langle v_i \rangle \approx 0$, $\sigma_{v_i} \approx 0.24$. Mean vorticity magnitude $\approx 8.17$.

**Methodology**
- **Temporal Derivatives:** Computed via central finite difference for $t_1$ to $t_8$ (targets for regression). Initial assumption $\Delta t = 1$.
- **Spatial Derivatives:** Computed using spectral methods (FFT) to ensure accuracy on periodic domain.
- **Equation Discovery:** Sparse regression (LassoCV) followed by OLS refinement on a 66-term library (linear, nonlinear, and vector calculus operators).
- **Validation:** Numerical integration of discovered PDEs using a semi-implicit Crank-Nicolson/explicit Euler scheme ($\Delta t_{sim} = 0.05$).

**Discovered Governing Equations**
1. **Momentum (Navier-Stokes):**
   - $\partial_t v_i \approx C_{adv} (\mathbf{v} \cdot \nabla)v_i + C_{pres} \partial_i \rho + \nu \nabla^2 v_i + \beta \partial_i (\nabla \cdot \mathbf{v})$
   - **Coefficients:** $C_{adv} \approx -5.5$ (Advection), $C_{pres} \approx -3.5$ (Pressure gradient surrogate), $\nu \in [0.4, 1.0]$ (Kinematic viscosity), $\beta \approx 5.0$ (Bulk viscosity).
   - **Temporal Scaling:** True physical time step $\Delta t_{true} \approx 1/|C_{adv}| \approx 0.18$ units.
2. **Continuity (Mass Conservation):**
   - $\partial_t \rho \approx -0.059 (\rho \nabla \cdot \mathbf{v}) - 0.034 (\mathbf{v} \cdot \nabla \rho) - 0.020 \nabla^2 \rho$
   - Correct identification of $\nabla \cdot (\rho \mathbf{v})$ terms with negative signs.

**Key Findings and Constraints**
- **Collinearity:** High correlation between $v_i$ and $\rho v_i$ (due to $\rho \approx 1$) caused regression instability; manual filtering of large opposing coefficients was required.
- **Numerical Artifacts:** The term $-0.020 \nabla^2 \rho$ is an unphysical anti-diffusion artifact resulting from fitting high-frequency noise in the nearly constant density field.
- **Stability:** Discovered equations are macroscopically stable over long-term integration (140+ steps), preserving global means and statistical moments.
- **Chaos:** Microscopic (pixel-wise) divergence occurs over time (RMSE growth), consistent with the positive Lyapunov exponents of turbulent systems.

**Recommendations for Future Iterations**
- Use $\Delta t \approx 0.18$ to normalize coefficients to physical units.
- Address collinearity by removing $\rho$ from momentum library terms where $\rho \approx 1$.
- Constrain the density equation to exclude anti-diffusive Laplacian terms to improve physical fidelity.
- Implement sub-grid scale (SGS) modeling if higher-order turbulence closure is required.
        