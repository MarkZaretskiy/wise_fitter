from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import erfc

from .models import (
    ETGDMLookup,
    EPSILON_0_F_M,
    ELEMENTARY_CHARGE_C,
    BOLTZMANN_J_K,
    cgdm_enhancement,
    egdm_enhancement,
    et_gdm_enhancement,
    thermal_energy_ev,
)


@dataclass(slots=True)
class DriftDiffusionParams:
    dx_m: float = 1.0e-9
    min_iterations: int = 5
    max_iterations: int = 200
    contact_region_m: float = 10.0e-9
    q_excess: float = 10.0
    mixing: float = 0.10
    max_change: float = 1.0e-4
    use_image_potential: bool = False


@dataclass(slots=True)
class TrapParams:
    trap_model: str = "none"
    nt_m3: float = 5.0e22
    et_ev: float = 0.10
    sigma_t_ev: float = 0.1
    tt_k: float = 900.0


@dataclass(slots=True)
class DriftDiffusionInput:
    eps_r: float
    phi0_ev: tuple[float, float]
    sigma_ev: float
    nu0_hz: float
    a_nn_m: float
    temperature_k: float
    thickness_m: float
    bias_v: np.ndarray
    mobility_model: str
    params: DriftDiffusionParams
    alpha_m: float | None = None
    lookup: ETGDMLookup | None = None
    trap: TrapParams = field(default_factory=TrapParams)
    doping_m3: float = 0.0


@dataclass(slots=True)
class DriftDiffusionResult:
    current_density_a_m2: np.ndarray
    voltage_profile_v: np.ndarray
    free_density_m3: np.ndarray
    trapped_density_m3: np.ndarray
    fermi_energy_ev: np.ndarray
    mesh_m: np.ndarray
    converged: np.ndarray
    relative_change_history: np.ndarray
    q_factor_history: np.ndarray
    mu0_m2_v_s: float
    j_sclc_a_m2: np.ndarray


def _solve_tridiagonal(
    lower_diag: np.ndarray,
    main_diag: np.ndarray,
    upper_diag: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    ab = np.zeros((3, main_diag.size), dtype=float)
    ab[0, 1:] = upper_diag
    ab[1, :] = main_diag
    ab[2, :-1] = lower_diag
    return solve_banded((1, 1), ab, rhs, overwrite_ab=False, overwrite_b=False, check_finite=False)


def _x_over_tanh_x(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    small = np.abs(values) < 1.0e-6
    out[small] = 1.0 + np.square(values[small]) / 3.0
    out[~small] = values[~small] / np.tanh(values[~small])
    return out


def solve_oddd(inp: DriftDiffusionInput) -> DriftDiffusionResult:
    params = inp.params
    trap = inp.trap
    bias_v = np.asarray(inp.bias_v, dtype=float)

    e_th = float(thermal_energy_ev(inp.temperature_k))
    areal_capacitance = EPSILON_0_F_M * inp.eps_r / inp.thickness_m
    v_bi = inp.phi0_ev[0] - inp.phi0_ev[1]

    n0_m3 = inp.a_nn_m**-3
    sigma_hat = inp.sigma_ev / e_th
    mu_star = inp.nu0_hz * inp.a_nn_m**2 / inp.sigma_ev

    gamma_teff = 0.67
    if inp.mobility_model == "egdm":
        c1 = 0.87
        c2 = 0.44
        delta = 2.0 * (np.log(sigma_hat**2 - sigma_hat) - np.log(np.log(4.0))) / sigma_hat**2
        mu0 = c1 * mu_star * np.exp(-c2 * sigma_hat**2)
        q_parameter = None
        r_parameter = None
    elif inp.mobility_model == "cgdm":
        c1 = 0.49
        chi = 0.29
        q_parameter = 2.4 / (1.0 - sigma_hat)
        delta = 2.3 * (np.log(0.5 * sigma_hat**2 + 1.4 * sigma_hat) - 0.327) / sigma_hat**2
        r_parameter = 0.7 * sigma_hat**-0.7
        mu0 = c1 * mu_star * np.exp(-chi * sigma_hat**2)
    elif inp.mobility_model == "et_gdm_lattice":
        e_crit = -0.491 * sigma_hat
        lambda_lattice = 0.875
        mu0 = 0.47 * mu_star * sigma_hat ** (1.0 - lambda_lattice) * np.exp(-0.5 * sigma_hat**2 - e_crit)
        q_parameter = None
        r_parameter = None
    elif inp.mobility_model == "et_gdm_random":
        e_crit = -0.491 * sigma_hat
        mu0 = (inp.a_nn_m**2 * inp.nu0_hz / e_th) * np.exp(-(e_crit - inp.sigma_ev**2 / e_th))
        q_parameter = None
        r_parameter = None
    else:
        raise ValueError(f"Unsupported mobility model: {inp.mobility_model}")

    diffusion0 = mu0 * e_th
    n_x = int(round(inp.thickness_m / params.dx_m + 1.0))
    n_x = max(n_x, 3)
    n_v = bias_v.size
    n_x_contact = int(round(params.contact_region_m / params.dx_m))
    mesh_m = np.arange(n_x, dtype=float) * params.dx_m

    q_factor_history = np.zeros(params.max_iterations, dtype=float)
    rel_change_history = np.zeros(params.max_iterations, dtype=float)
    converged = np.zeros(n_v, dtype=bool)
    current_density = np.zeros(n_v, dtype=float)

    j_sclc = (9.0 / 8.0) * EPSILON_0_F_M * inp.eps_r * mu0 * np.square(np.abs(bias_v - v_bi)) * inp.thickness_m**-3

    phi0_reduced = np.asarray(inp.phi0_ev, dtype=float) / e_th
    vbi_reduced = phi0_reduced[0] - phi0_reduced[1]
    bias_reduced = bias_v / e_th
    et_reduced = trap.et_ev / e_th
    nt_scale = trap.nt_m3 / n0_m3
    doping_reduced = inp.doping_m3 / n0_m3

    pre_j = ELEMENTARY_CHARGE_C / params.dx_m * n0_m3
    q_par = params.dx_m * ELEMENTARY_CHARGE_C * n0_m3
    if inp.mobility_model in {"egdm", "cgdm"}:
        pre_f = e_th / params.dx_m * inp.a_nn_m / inp.sigma_ev
    else:
        if inp.alpha_m is None:
            raise ValueError("alpha_m is required for ET-GDM models")
        pre_f = e_th / params.dx_m * inp.alpha_m * ELEMENTARY_CHARGE_C / BOLTZMANN_J_K

    if params.use_image_potential:
        pre_im = (1.0 / e_th / params.dx_m) * (ELEMENTARY_CHARGE_C / (4.0 * np.pi * EPSILON_0_F_M * inp.eps_r))
    else:
        pre_im = 0.0

    if trap.trap_model == "none":
        pre_trap = 0.0
        exp_trap = 0.0
        sigma_t_hat = 0.0
        sigma_t_hat_sq = 0.0
        h_t = 0.0
        k_t = 0.0
    elif trap.trap_model == "single":
        pre_trap = np.exp(et_reduced)
        exp_trap = 1.0
        sigma_t_hat = 0.0
        sigma_t_hat_sq = 0.0
        h_t = 0.0
        k_t = 0.0
    elif trap.trap_model == "gaussian":
        pre_trap = 1.0
        exp_trap = 0.0
        sigma_t_hat = trap.sigma_t_ev / e_th
        sigma_t_hat_sq = sigma_t_hat**2
        h_t = 1.02964 - 0.50216 / sigma_t_hat - 0.12889 / sigma_t_hat_sq
        k_t = -0.08566 + 1.65879 / sigma_t_hat - 0.74604 / sigma_t_hat_sq
    elif trap.trap_model == "exponential":
        pre_trap = 1.0
        exp_trap = inp.temperature_k / trap.tt_k
        sigma_t_hat = 0.0
        sigma_t_hat_sq = 0.0
        h_t = 0.0
        k_t = 0.0
    else:
        raise ValueError(f"Unsupported trap model: {trap.trap_model}")

    poisson_scale = (e_th / params.dx_m**2) * (EPSILON_0_F_M * inp.eps_r / ELEMENTARY_CHARGE_C / n0_m3)
    poisson_lower = np.zeros(n_x - 1, dtype=float)
    poisson_lower[:-1] = poisson_scale
    poisson_main = np.full(n_x, -2.0 * poisson_scale, dtype=float)
    poisson_main[0] = 1.0
    poisson_main[-1] = 1.0
    poisson_upper = np.zeros(n_x - 1, dtype=float)
    poisson_upper[1:] = poisson_scale

    rho = np.zeros(n_x, dtype=float)
    free_density_reduced = np.full(n_x, doping_reduced, dtype=float)
    trapped_density_reduced = np.zeros(n_x, dtype=float)
    voltage_profile = np.zeros(n_x, dtype=float)
    fermi_energy = np.zeros(n_x, dtype=float)

    def invalid_result() -> DriftDiffusionResult:
        nan_curve = np.full(n_v, np.nan, dtype=float)
        nan_profile = np.full(n_x, np.nan, dtype=float)
        return DriftDiffusionResult(
            current_density_a_m2=nan_curve,
            voltage_profile_v=nan_profile,
            free_density_m3=nan_profile,
            trapped_density_m3=nan_profile,
            fermi_energy_ev=nan_profile,
            mesh_m=mesh_m,
            converged=converged.copy(),
            relative_change_history=rel_change_history.copy(),
            q_factor_history=q_factor_history.copy(),
            mu0_m2_v_s=mu0,
            j_sclc_a_m2=j_sclc,
        )

    if n_x_contact < n_x // 2:
        inner_slice = slice(n_x_contact, n_x - n_x_contact)
    else:
        inner_slice = slice(1, n_x - 1)

    for bias_index in range(n_v):
        q_factor_history[:] = 0.0
        rel_change_history[:] = 0.0
        q_typ = areal_capacitance * max(1.0, abs(bias_v[bias_index]))
        rho[1:-1] = 0.0
        rho[0] = -(bias_reduced[bias_index] - vbi_reduced)
        rho[-1] = 0.0
        voltage_old = _solve_tridiagonal(poisson_lower, poisson_main, poisson_upper, rho)
        field = np.diff(voltage_old)

        for iteration in range(params.max_iterations):
            phi = phi0_reduced - np.sqrt(np.maximum(0.0, pre_im * np.array([-field[0], field[-1]], dtype=float)))
            n_boundary = np.minimum(1.0, np.exp(-phi))
            generation = np.zeros(n_x, dtype=float)
            generation[0] = n_boundary[0]
            generation[-1] = n_boundary[1]

            b1 = -0.5 * np.diff(voltage_old)
            b2 = _x_over_tanh_x(b1)
            edge_concentration = 0.5 * (free_density_reduced[:-1] + free_density_reduced[1:])

            if inp.mobility_model == "egdm":
                diffusion = diffusion0 * egdm_enhancement(
                    sigma_hat=sigma_hat,
                    delta=delta,
                    concentration=edge_concentration,
                    reduced_field=pre_f * field,
                )
            elif inp.mobility_model == "cgdm":
                diffusion = diffusion0 * cgdm_enhancement(
                    sigma_hat=sigma_hat,
                    mu_star_m2_v_s=mu_star,
                    mu0_m2_v_s=mu0,
                    q_parameter=q_parameter,
                    delta=delta,
                    r_parameter=r_parameter,
                    concentration=edge_concentration,
                    reduced_field=np.abs(pre_f * field),
                )
            else:
                if inp.lookup is None:
                    raise ValueError("ET-GDM models require a precomputed lookup table")
                diffusion = diffusion0 * et_gdm_enhancement(
                    lookup=inp.lookup,
                    mu0_m2_v_s=mu0,
                    temperature_k=inp.temperature_k,
                    gamma_teff=gamma_teff,
                    concentration=edge_concentration,
                    field_norm=np.abs(pre_f * field),
                )
            if not np.all(np.isfinite(diffusion)) or np.any(diffusion <= 0.0):
                return invalid_result()
            diffusion = np.clip(diffusion, 1.0e-300, 1.0e250)

            bp = diffusion * (b1 - b2)
            bm = diffusion * (-b1 - b2)
            if not np.all(np.isfinite(bp)) or not np.all(np.isfinite(bm)):
                return invalid_result()
            bp = np.clip(bp, -1.0e280, 1.0e280)
            bm = np.clip(bm, -1.0e280, 1.0e280)
            lower = np.zeros(n_x - 1, dtype=float)
            lower[:-1] = -bm[:-1] / params.dx_m**2
            main = np.ones(n_x, dtype=float)
            main[1:-1] = (bp[:-1] + bm[1:]) / params.dx_m**2
            upper = np.zeros(n_x - 1, dtype=float)
            upper[1:] = -bp[1:] / params.dx_m**2
            if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(main)) or not np.all(np.isfinite(upper)):
                return invalid_result()
            free_density_reduced = np.abs(_solve_tridiagonal(lower, main, upper, generation))
            if not np.all(np.isfinite(free_density_reduced)):
                return invalid_result()

            if trap.trap_model == "gaussian":
                fermi_reduced = np.log(np.maximum(free_density_reduced, 1e-300))
                zeta = fermi_reduced + et_reduced
                degenerate = zeta > -sigma_t_hat_sq
                g_nondeg = np.exp(0.5 * sigma_t_hat_sq + zeta) / (np.exp(k_t * (zeta + sigma_t_hat_sq)) + 1.0)
                g_deg = 0.5 * erfc(-h_t * zeta / (np.sqrt(2.0) * sigma_t_hat))
                trapped_density_reduced = pre_trap * np.where(degenerate, g_deg, g_nondeg)
            else:
                trapped_density_reduced = pre_trap * np.power(np.maximum(free_density_reduced, 0.0), exp_trap)
            trapped_density_reduced = np.minimum(trapped_density_reduced, 1.0)

            rho[1:-1] = -(free_density_reduced[1:-1] + nt_scale * trapped_density_reduced[1:-1] - doping_reduced)
            q_tot = q_par * float(np.sum(np.abs(rho[inner_slice])))
            q_factor = max(params.q_excess, q_tot / q_typ) / params.q_excess
            q_factor_history[iteration] = q_factor
            rho[1:-1] /= q_factor

            voltage_new = _solve_tridiagonal(poisson_lower, poisson_main, poisson_upper, rho)
            if not np.all(np.isfinite(voltage_new)):
                return invalid_result()
            rel_change = float(np.sum(np.abs(voltage_new - voltage_old)) / max(1.0, float(np.sum(np.abs(voltage_old)))))
            rel_change_history[iteration] = rel_change
            voltage_old = (1.0 - params.mixing) * voltage_old + params.mixing * voltage_new
            field = np.diff(voltage_old)

            start = max(0, iteration - params.min_iterations + 1)
            mean_rel_change = float(np.mean(rel_change_history[start : iteration + 1]))
            mean_q_factor = float(np.mean(q_factor_history[start : iteration + 1]))
            if mean_rel_change < params.max_change and mean_q_factor == 1.0 and iteration + 1 >= params.min_iterations:
                converged[bias_index] = True
                break

        current_segments = pre_j * (bm * free_density_reduced[:-1] - bp * free_density_reduced[1:])
        current_density[bias_index] = float(np.mean(current_segments))
        voltage_profile = voltage_old
        fermi_energy = e_th * voltage_profile + e_th * np.log(np.maximum(free_density_reduced, 1e-300))

    return DriftDiffusionResult(
        current_density_a_m2=current_density,
        voltage_profile_v=e_th * voltage_profile,
        free_density_m3=n0_m3 * free_density_reduced,
        trapped_density_m3=trap.nt_m3 * trapped_density_reduced,
        fermi_energy_ev=fermi_energy,
        mesh_m=mesh_m,
        converged=converged,
        relative_change_history=rel_change_history.copy(),
        q_factor_history=q_factor_history.copy(),
        mu0_m2_v_s=mu0,
        j_sclc_a_m2=j_sclc,
    )
