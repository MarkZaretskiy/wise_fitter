from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize
from scipy.special import erf, erfc


ELEMENTARY_CHARGE_C = 1.602176487e-19
BOLTZMANN_J_K = 1.380650324e-23
EPSILON_0_F_M = 8.854187816e-12


def thermal_energy_ev(temperature_k: float | np.ndarray) -> np.ndarray:
    temperature_k = np.asarray(temperature_k, dtype=float)
    return BOLTZMANN_J_K * temperature_k / ELEMENTARY_CHARGE_C


def sclc_current(
    mu0_m2_v_s: float | np.ndarray,
    gamma_m_sqrt_v: float | np.ndarray,
    thickness_m: float,
    eps_r: float,
    bias_v: float | np.ndarray,
) -> np.ndarray:
    bias_v = np.asarray(bias_v, dtype=float)
    mu0_m2_v_s = np.asarray(mu0_m2_v_s, dtype=float)
    gamma_m_sqrt_v = np.asarray(gamma_m_sqrt_v, dtype=float)
    return (
        (9.0 / 8.0)
        * EPSILON_0_F_M
        * eps_r
        * mu0_m2_v_s
        * thickness_m**-3
        * np.square(bias_v)
        * np.exp(0.891 * gamma_m_sqrt_v * np.sqrt(np.abs(bias_v / thickness_m)))
    )


def gill_gamma(
    gamma_b: float,
    gamma_t0_k: float,
    temperature_k: float | np.ndarray,
    lowest: float,
) -> np.ndarray:
    k_t = thermal_energy_ev(temperature_k)
    return np.maximum(lowest, gamma_b / k_t * (1.0 - np.asarray(temperature_k) / gamma_t0_k))


def mu0_vs_temperature(
    mu_star_m2_v_s: float,
    c_prefactor: float,
    c_exponent: float,
    activation_scale_ev: float,
    temperature_k: float | np.ndarray,
) -> np.ndarray:
    k_t = thermal_energy_ev(temperature_k)
    return mu_star_m2_v_s * np.exp(-np.power((c_prefactor * activation_scale_ev) / k_t, c_exponent))


def egdm_enhancement(
    sigma_hat: float,
    delta: float,
    concentration: np.ndarray,
    reduced_field: np.ndarray,
) -> np.ndarray:
    concentration = np.maximum(np.asarray(concentration, dtype=float), 1e-300)
    reduced_field = np.asarray(reduced_field, dtype=float)
    c_exponent = 0.5 * (sigma_hat**2 - sigma_hat) * np.power(2.0 * concentration, delta)
    f_exponent = 0.44 * (sigma_hat**1.5 - 2.2) * (np.sqrt(1.0 + 0.8 * reduced_field**2) - 1.0)
    return np.exp(np.clip(c_exponent + f_exponent, -700.0, 700.0))


def cgdm_enhancement(
    sigma_hat: float,
    mu_star_m2_v_s: float,
    mu0_m2_v_s: float,
    q_parameter: float,
    delta: float,
    r_parameter: float,
    concentration: np.ndarray,
    reduced_field: np.ndarray,
) -> np.ndarray:
    concentration = np.clip(np.asarray(concentration, dtype=float), 0.0, 1.0)
    reduced_field = np.asarray(reduced_field, dtype=float)

    mu_hi = np.zeros_like(reduced_field)
    finite_field = reduced_field > 1e-30
    mu_hi[finite_field] = (1.0 / reduced_field[finite_field]) * mu_star_m2_v_s * (1.0 - concentration[finite_field])

    h = np.ones_like(reduced_field)
    low = reduced_field <= 0.08
    h[low] = (4.0 / 3.0) * reduced_field[low] / 0.16
    mid = (reduced_field > 0.08) & (reduced_field <= 0.16)
    h[mid] = 1.0 - (4.0 / 3.0) * np.square(reduced_field[mid] / 0.16 - 1.0)

    f_term = np.exp(
        np.clip(
            h
            * (1.05 - 1.2 * np.power(np.maximum(concentration, 1e-300), r_parameter))
            * (sigma_hat**1.5 - 2.0)
            * (np.sqrt(1.0 + 2.0 * reduced_field) - 1.0),
            -700.0,
            700.0,
        )
    )
    c_min = np.minimum(0.025, concentration)
    g_term = np.exp(
        np.clip(
            (0.25 * sigma_hat**2 + 0.7 * sigma_hat) * np.power(2.0 * np.maximum(c_min, 1e-300), delta),
            -700.0,
            700.0,
        )
    )
    mu_lo = mu0_m2_v_s * g_term * f_term
    mu_tot = np.power(np.power(mu_lo, q_parameter) + np.power(mu_hi, q_parameter), 1.0 / q_parameter)
    return mu_tot / mu0_m2_v_s


@dataclass(slots=True)
class ETGDMParameters:
    mu_model: str
    sigma_ev: float
    nu0_hz: float
    a_nn_m: float
    alpha_m: float


@dataclass(slots=True)
class ETGDMLookup:
    min_temperature_k: float
    max_temperature_k: float
    pre_temperature: float
    min_log_concentration: float
    max_log_concentration: float
    pre_concentration: float
    temperatures_k: np.ndarray
    log_concentrations: np.ndarray
    mu_table_log10: np.ndarray
    fermi_table: np.ndarray
    dmu_dc: np.ndarray
    dmu_dt: np.ndarray
    ddmu_dc: np.ndarray
    ddmu_dt: np.ndarray


def _calc_concentration_from_fermi(
    sigma_hat: float,
    sigma_hat_sq: float,
    h_value: float,
    k_value: float,
    e_fermi: float,
) -> float:
    zeta = e_fermi
    if zeta <= -sigma_hat_sq:
        return float(np.exp(0.5 * sigma_hat_sq + zeta) / (np.exp(k_value * (zeta + sigma_hat_sq)) + 1.0))
    return float(0.5 * erfc(-h_value * zeta / (np.sqrt(2.0) * sigma_hat)))


def _solve_fermi_level(
    sigma_hat: float,
    sigma_hat_sq: float,
    h_value: float,
    k_value: float,
    target_log10_concentration: float,
) -> float:
    def residue(e_fermi: float) -> float:
        concentration = _calc_concentration_from_fermi(
            sigma_hat=sigma_hat,
            sigma_hat_sq=sigma_hat_sq,
            h_value=h_value,
            k_value=k_value,
            e_fermi=e_fermi,
        )
        return np.log10(max(concentration, 1e-300)) - target_log10_concentration

    lower = -max(100.0, 10.0 * sigma_hat_sq + 25.0)
    upper = max(25.0, 10.0 * sigma_hat_sq + 10.0)
    f_lower = residue(lower)
    f_upper = residue(upper)
    if f_lower == 0.0:
        return lower
    if f_upper == 0.0:
        return upper
    if f_lower * f_upper > 0.0:
        guess = -sigma_hat_sq
        return float(optimize.newton(residue, guess, maxiter=200))
    return float(optimize.brentq(residue, lower, upper, maxiter=200))


def mu_dens_random_lattice(
    params: ETGDMParameters,
    lookup_temperatures_k: np.ndarray,
    lookup_log_concentrations: np.ndarray,
    fermi_table: np.ndarray,
) -> np.ndarray:
    n_rough = 51
    mu = np.zeros((lookup_log_concentrations.size, lookup_temperatures_k.size), dtype=float)
    n0_m3 = params.a_nn_m**-3
    for c_idx, log_concentration in enumerate(lookup_log_concentrations):
        concentration = 10.0**log_concentration
        for t_idx, temperature_k in enumerate(lookup_temperatures_k):
            e_th = float(thermal_energy_ev(temperature_k))
            mu0 = (
                3.0
                * params.a_nn_m**2
                * params.nu0_hz
                / e_th
                * (params.alpha_m / params.a_nn_m) ** 0.5
            )
            e_fermi = fermi_table[c_idx, t_idx] * e_th
            e_final = np.linspace(e_fermi, 2.0 * params.sigma_ev, n_rough)
            n_de0 = erf(e_fermi / (params.sigma_ev * np.sqrt(2.0)))
            n_de = n0_m3 * 0.5 * (erf(e_final / (params.sigma_ev * np.sqrt(2.0))) - n_de0)
            radius = np.power(2.7 / (((4.0 / 3.0) * np.pi) * np.maximum(n_de, 1e-300)), 1.0 / 3.0)
            radius[np.isinf(radius)] = 1.0
            probability = np.exp(-2.0 * radius / params.alpha_m) * np.exp(-(e_final - e_fermi) / e_th)
            derivative = np.gradient(probability, e_final)
            rough_index = int(np.argmax(probability))
            if rough_index == n_rough - 1:
                e_star = e_final[-1]
            else:
                left = max(0, rough_index - 1)
                right = min(n_rough - 1, rough_index + 1)
                try:
                    e_star = float(
                        optimize.brentq(
                            lambda value: np.interp(value, e_final, derivative),
                            e_final[left],
                            e_final[right],
                        )
                    )
                except ValueError:
                    e_star = float(e_final[rough_index])
            p_star = float(np.interp(e_star, e_final, probability))
            mu[c_idx, t_idx] = mu0 * p_star / concentration
    return np.exp(2.0 * params.a_nn_m / params.alpha_m) * mu


def make_etgdm_lookup(
    params: ETGDMParameters,
    data_temperatures_k: np.ndarray,
    max_voltage_v: float,
    thickness_m: float,
) -> ETGDMLookup:
    data_temperatures_k = np.asarray(data_temperatures_k, dtype=float)
    t_ref = float(np.min(data_temperatures_k))
    e_th_ref = float(thermal_energy_ev(t_ref))
    sigma_hat_ref = params.sigma_ev / e_th_ref
    mu_star = params.nu0_hz * params.a_nn_m**2 / params.sigma_ev
    gamma_teff = 0.67
    lambda_lattice = 0.875
    e_crit = -0.491 * sigma_hat_ref

    field_norm = 1.5 * (max_voltage_v / thickness_m) * params.alpha_m * ELEMENTARY_CHARGE_C / BOLTZMANN_J_K
    teff_max = float(np.sqrt(np.max(data_temperatures_k) ** 2 + (gamma_teff * field_norm) ** 2))
    min_t = float(np.min(data_temperatures_k))
    max_t = teff_max if teff_max > min_t else min_t + 1.0
    n_t = max(1, int(np.ceil((max_t - min_t) / 10.0)) + 1)
    pre_t = (n_t - 1) / (max_t - min_t) if max_t > min_t else 1.0
    d_t = 1.0 / pre_t if pre_t > 0.0 else 1.0
    temperatures = np.linspace(min_t - d_t, max_t + d_t, n_t + 2)

    min_c = -8.0
    max_c = -1.0
    n_c = 10 * int(round(max_c - min_c)) + 1
    pre_c = (n_c - 1) / (max_c - min_c)
    d_c = 1.0 / pre_c
    log_concentrations = np.linspace(min_c - d_c, max_c + d_c, n_c + 2)

    relative_t = t_ref / temperatures
    sigma_hat = sigma_hat_ref * relative_t
    sigma_hat_sq = np.square(sigma_hat)
    h_values = 1.02964 - 0.50216 / sigma_hat - 0.12889 / sigma_hat_sq
    k_values = -0.08566 + 1.65879 / sigma_hat - 0.74604 / sigma_hat_sq
    fermi_table = np.zeros((log_concentrations.size, temperatures.size), dtype=float)
    for t_idx, _ in enumerate(temperatures):
        for c_idx, log_concentration in enumerate(log_concentrations):
            fermi_table[c_idx, t_idx] = _solve_fermi_level(
                sigma_hat=float(sigma_hat[t_idx]),
                sigma_hat_sq=float(sigma_hat_sq[t_idx]),
                h_value=float(h_values[t_idx]),
                k_value=float(k_values[t_idx]),
                target_log10_concentration=float(log_concentration),
            )

    if params.mu_model == "et_gdm_lattice":
        mu_table = np.zeros_like(fermi_table)
        for t_idx, _ in enumerate(temperatures):
            mu0_t = (
                0.47
                * mu_star
                * sigma_hat[t_idx] ** (1.0 - lambda_lattice)
                * np.exp(-0.5 * sigma_hat_sq[t_idx] - e_crit)
            )
            for c_idx, log_concentration in enumerate(log_concentrations):
                mu_table[c_idx, t_idx] = np.log10(
                    mu0_t
                    * 10.0 ** (-log_concentration)
                    * np.exp(fermi_table[c_idx, t_idx] + 0.5 * sigma_hat_sq[t_idx])
                )
    else:
        mu_table = np.log10(
            mu_dens_random_lattice(
                params=params,
                lookup_temperatures_k=temperatures,
                lookup_log_concentrations=log_concentrations,
                fermi_table=fermi_table,
            )
        )

    up = np.roll(mu_table, -1, axis=0)
    down = np.roll(mu_table, 1, axis=0)
    left = np.roll(mu_table, -1, axis=1)
    right = np.roll(mu_table, 1, axis=1)
    dmu_dc = 0.5 * (up - down) * pre_c
    dmu_dt = 0.5 * (left - right) * pre_t
    ddmu_dc = 0.5 * (up - 2.0 * mu_table + down) * pre_c**2
    ddmu_dt = 0.5 * (left - 2.0 * mu_table + right) * pre_t**2

    return ETGDMLookup(
        min_temperature_k=min_t,
        max_temperature_k=max_t,
        pre_temperature=pre_t,
        min_log_concentration=min_c,
        max_log_concentration=max_c,
        pre_concentration=pre_c,
        temperatures_k=temperatures[1:-1],
        log_concentrations=log_concentrations[1:-1],
        mu_table_log10=mu_table[1:-1, 1:-1],
        fermi_table=fermi_table[1:-1, 1:-1],
        dmu_dc=dmu_dc[1:-1, 1:-1],
        dmu_dt=dmu_dt[1:-1, 1:-1],
        ddmu_dc=ddmu_dc[1:-1, 1:-1],
        ddmu_dt=ddmu_dt[1:-1, 1:-1],
    )


def et_gdm_enhancement(
    lookup: ETGDMLookup,
    mu0_m2_v_s: float,
    temperature_k: float,
    gamma_teff: float,
    concentration: np.ndarray,
    field_norm: np.ndarray,
) -> np.ndarray:
    concentration = np.maximum(np.asarray(concentration, dtype=float), 1e-300)
    field_norm = np.asarray(field_norm, dtype=float)
    teff = np.sqrt(temperature_k**2 + np.square(gamma_teff * field_norm))
    log_concentration = np.clip(np.log10(concentration), lookup.min_log_concentration, lookup.max_log_concentration)

    i_c = np.asarray(
        lookup.pre_concentration * (np.minimum(lookup.max_log_concentration, log_concentration) - lookup.min_log_concentration) + 1.0,
        dtype=int,
    )
    i_t = np.asarray(
        lookup.pre_temperature * (np.minimum(lookup.max_temperature_k, teff) - lookup.min_temperature_k) + 1.0,
        dtype=int,
    )
    i_c = np.clip(i_c, 0, lookup.log_concentrations.size - 1)
    i_t = np.clip(i_t, 0, lookup.temperatures_k.size - 1)

    dc = log_concentration - lookup.log_concentrations[i_c]
    d_t = teff - lookup.temperatures_k[i_t]
    mu_log10 = (
        lookup.mu_table_log10[i_c, i_t]
        + lookup.dmu_dc[i_c, i_t] * dc
        + lookup.ddmu_dc[i_c, i_t] * np.square(dc)
        + lookup.dmu_dt[i_c, i_t] * d_t
        + lookup.ddmu_dt[i_c, i_t] * np.square(d_t)
    )
    return np.power(10.0, np.clip(mu_log10, -300.0, 300.0)) / mu0_m2_v_s
