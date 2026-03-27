from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import io, optimize
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess

from .models import (
    ELEMENTARY_CHARGE_C,
    BOLTZMANN_J_K,
    ETGDMParameters,
    et_gdm_enhancement,
    gill_gamma,
    make_etgdm_lookup,
    mu0_vs_temperature,
    sclc_current,
)
from .solver import DriftDiffusionInput, DriftDiffusionParams, DriftDiffusionResult, TrapParams, solve_oddd


FILENAME_PATTERN = re.compile(r"_(?P<thickness>\d+)nm_(?P<temperature>\d+)K(?:\.txt)?$", re.IGNORECASE)


@dataclass(slots=True)
class ParameterSpec:
    guess: float
    lower: float
    upper: float


@dataclass(slots=True)
class OutputGrid:
    min_voltage_v: float = 0.1
    max_voltage_v: float = 10.0
    points_per_decade: int = 10

    def bias_axis(self) -> np.ndarray:
        point_count = int(math.ceil(self.points_per_decade * math.log10(self.max_voltage_v / self.min_voltage_v) + 1.0))
        return np.logspace(np.log10(self.min_voltage_v), np.log10(self.max_voltage_v), point_count)


@dataclass(slots=True)
class RangeConfig:
    method: str = "auto"
    current_density_range_a_m2: tuple[float, float] = (1.0e1, 1.0e3)
    voltage_range_v: tuple[float, float] = (1.0, 10.0)
    auto_min_points: int = 10
    auto_min_voltage_v: float = 0.2
    auto_min_low_slope: float = 1.7
    auto_preferred_low_slope: float = 2.0
    auto_min_curvature: float = 0.0


@dataclass(slots=True)
class SmoothConfig:
    points: int = 13
    polyorder: int = 7
    slope_span: float = 0.1


@dataclass(slots=True)
class FitConfig:
    project: str = "default"
    current_input_unit: str = "mA_cm2"
    range_config: RangeConfig = field(default_factory=RangeConfig)
    smooth: SmoothConfig = field(default_factory=SmoothConfig)
    output: OutputGrid = field(default_factory=OutputGrid)
    fit_model: str = "murgatroyd"
    mobility_model: str = "gdm"
    positive_gamma: bool = True
    constrained: bool = False
    speed_mode: bool = True
    eps_r: float = 3.6
    phi1: ParameterSpec = field(default_factory=lambda: ParameterSpec(0.1, 0.0, 0.2))
    phi2: ParameterSpec = field(default_factory=lambda: ParameterSpec(0.1, 0.0, 0.2))
    gill_b: ParameterSpec = field(default_factory=lambda: ParameterSpec(2.8e-5, 2.8e-8, 2.8e-2))
    gill_t0: ParameterSpec = field(default_factory=lambda: ParameterSpec(600.0, 1.0, 2000.0))
    gdm_mu_star: ParameterSpec = field(default_factory=lambda: ParameterSpec(1.0e-7, 1.0e-10, 1.0e-4))
    gdm_sigma: ParameterSpec = field(default_factory=lambda: ParameterSpec(0.075, 0.025, 0.200))
    arrhenius_mu_star: ParameterSpec = field(default_factory=lambda: ParameterSpec(1.0e-7, 1.0e-10, 1.0e-4))
    arrhenius_e_act: ParameterSpec = field(default_factory=lambda: ParameterSpec(0.250, 0.01, 0.500))
    egdm_sigma: ParameterSpec = field(default_factory=lambda: ParameterSpec(0.075, 0.025, 0.120))
    egdm_nu0: ParameterSpec = field(default_factory=lambda: ParameterSpec(1.0e11, 1.0e9, 1.0e13))
    egdm_a_nn: ParameterSpec = field(default_factory=lambda: ParameterSpec(1.8e-9, 1.0e-9, 3.0e-9))
    et_gdm_alpha: ParameterSpec = field(default_factory=lambda: ParameterSpec(0.2e-9, 0.1e-9, 2.0e-9))
    dd: DriftDiffusionParams = field(default_factory=DriftDiffusionParams)
    trap: TrapParams = field(default_factory=TrapParams)

    @property
    def min_gamma(self) -> float:
        return 0.0 if self.positive_gamma else -math.inf

    @property
    def fit_label(self) -> str:
        if self.fit_model == "murgatroyd":
            return "GDM" if self.mobility_model == "gdm" else "Arrhenius"
        return "eGDM"

    @classmethod
    def from_json(cls, path: str | Path) -> "FitConfig":
        raw = json.loads(Path(path).read_text())
        return _fit_config_from_dict(raw)


@dataclass(slots=True)
class Measurement:
    name: str
    path: Path
    temperature_k: float
    thickness_m: float
    bias_v: np.ndarray
    current_density_a_m2: np.ndarray
    slope: np.ndarray
    smooth_slope: np.ndarray
    fit_mask: np.ndarray


@dataclass(slots=True)
class Dataset:
    measurements: list[Measurement]

    @property
    def temperatures_k(self) -> np.ndarray:
        return np.asarray([measurement.temperature_k for measurement in self.measurements], dtype=float)

    @property
    def thicknesses_m(self) -> np.ndarray:
        return np.asarray([measurement.thickness_m for measurement in self.measurements], dtype=float)

    @property
    def selected_points(self) -> int:
        return int(sum(int(np.sum(measurement.fit_mask)) for measurement in self.measurements))


@dataclass(slots=True)
class ParameterRecord:
    parameter: str
    guess: float
    fit: float


@dataclass(slots=True)
class FitResult:
    config: FitConfig
    dataset: Dataset
    bias_axis_v: np.ndarray
    fitted_current_density_a_m2: np.ndarray
    fitted_slopes: np.ndarray
    mu0_m2_v_s: np.ndarray
    gamma_m_sqrt_v: np.ndarray | None
    objective_value: float
    parameter_records: list[ParameterRecord]
    model_parameters: dict[str, float]


def _fit_config_from_dict(raw: dict[str, Any]) -> FitConfig:
    config = FitConfig()
    for key, value in raw.items():
        current = getattr(config, key)
        if isinstance(current, ParameterSpec):
            setattr(config, key, ParameterSpec(**value))
        elif isinstance(current, (RangeConfig, SmoothConfig, OutputGrid, DriftDiffusionParams, TrapParams)):
            setattr(config, key, type(current)(**value))
        else:
            setattr(config, key, value)
    return config


def _recursive_plain(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _recursive_plain(val) for key, val in asdict(value).items()}
    if isinstance(value, dict):
        return {key: _recursive_plain(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_recursive_plain(val) for val in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _extract_metadata(path: Path) -> tuple[float, float]:
    match = FILENAME_PATTERN.search(path.name)
    if match is None:
        raise ValueError(f"Could not parse thickness and temperature from file name: {path.name}")
    thickness_m = 1.0e-9 * float(match.group("thickness"))
    temperature_k = float(match.group("temperature"))
    return temperature_k, thickness_m


def _log_slope(bias_v: np.ndarray, current_density_a_m2: np.ndarray) -> np.ndarray:
    return np.diff(np.log10(np.abs(current_density_a_m2)), axis=0) / np.diff(np.log10(np.abs(bias_v)), axis=0)


def load_dataset(paths: list[str | Path], config: FitConfig) -> Dataset:
    measurements: list[Measurement] = []
    for raw_path in paths:
        path = Path(raw_path)
        data = np.loadtxt(path, dtype=float)
        data = np.abs(np.atleast_2d(data))
        if data.shape[1] != 2:
            raise ValueError(f"Expected two columns in {path}")
        temperature_k, thickness_m = _extract_metadata(path)
        bias_v = data[:, 0]
        current_density = data[:, 1]
        if config.current_input_unit == "mA_cm2":
            current_density = 10.0 * current_density
        slope = _log_slope(bias_v, current_density)
        measurements.append(
            Measurement(
                name=path.name,
                path=path,
                temperature_k=temperature_k,
                thickness_m=thickness_m,
                bias_v=bias_v,
                current_density_a_m2=current_density,
                slope=slope.copy(),
                smooth_slope=slope.copy(),
                fit_mask=np.zeros_like(bias_v, dtype=bool),
            )
        )
    measurements.sort(key=lambda measurement: measurement.temperature_k)
    return Dataset(measurements=measurements)


def smooth_dataset(dataset: Dataset, config: FitConfig) -> Dataset:
    point_count = max(config.smooth.points, config.smooth.polyorder + 1)
    if point_count % 2 == 0:
        point_count += 1
    for measurement in dataset.measurements:
        if measurement.bias_v.size <= config.smooth.polyorder + 2:
            continue
        usable_point_count = min(point_count, measurement.bias_v.size if measurement.bias_v.size % 2 == 1 else measurement.bias_v.size - 1)
        usable_point_count = max(usable_point_count, config.smooth.polyorder + 2)
        if usable_point_count % 2 == 0:
            usable_point_count -= 1
        smoothed_current = savgol_filter(
            measurement.current_density_a_m2,
            window_length=usable_point_count,
            polyorder=min(config.smooth.polyorder, usable_point_count - 1),
            mode="interp",
        )
        measurement.slope = _log_slope(measurement.bias_v, smoothed_current)
        frac = min(1.0, max(config.smooth.slope_span, 3.0 / max(3, measurement.slope.size)))
        measurement.smooth_slope = lowess(
            endog=measurement.slope,
            exog=measurement.bias_v[1:],
            frac=frac,
            it=2,
            return_sorted=False,
        )
        measurement.fit_mask[:] = False
    return dataset


def select_fit_ranges(dataset: Dataset, config: FitConfig) -> Dataset:
    range_config = config.range_config
    for measurement in dataset.measurements:
        bias = measurement.bias_v
        current = measurement.current_density_a_m2
        if range_config.method == "voltage":
            fit_mask = (bias >= range_config.voltage_range_v[0]) & (bias <= range_config.voltage_range_v[1])
        elif range_config.method == "current":
            fit_mask = (current >= range_config.current_density_range_a_m2[0]) & (
                current <= range_config.current_density_range_a_m2[1]
            )
        else:
            slope = measurement.slope
            slope_s = measurement.smooth_slope
            fit_mask = bias >= range_config.auto_min_voltage_v
            slope_mask = np.concatenate(([False], slope >= range_config.auto_preferred_low_slope))
            curvature = np.diff(slope_s) / np.diff(np.log10(bias[1:]))
            curvature_mask = np.concatenate(([False], curvature >= range_config.auto_min_curvature, [False]))
            fit_mask = fit_mask & slope_mask & curvature_mask
            if int(np.sum(fit_mask)) < range_config.auto_min_points:
                if int(np.sum(slope_mask)) < range_config.auto_min_points:
                    slope_mask = np.concatenate(([False], slope >= range_config.auto_min_low_slope))
                if int(np.sum(curvature_mask)) < range_config.auto_min_points:
                    curvature_mask = np.ones_like(bias, dtype=bool)
                fit_mask = (bias >= range_config.auto_min_voltage_v) & slope_mask & curvature_mask
        measurement.fit_mask = fit_mask.astype(bool)
    return dataset


def generate_guess_curves(dataset: Dataset, config: FitConfig) -> FitResult:
    output_bias = config.output.bias_axis()
    fitted = np.full((output_bias.size, len(dataset.measurements)), np.nan, dtype=float)
    slopes = np.full((output_bias.size - 1, len(dataset.measurements)), np.nan, dtype=float)
    mu0_values = np.zeros(len(dataset.measurements), dtype=float)
    gamma_values = np.zeros(len(dataset.measurements), dtype=float) if config.fit_model == "murgatroyd" else None

    lookup = None
    dd_parameters = None
    if config.fit_model == "drift_diffusion":
        dd_parameters = _current_dd_parameters(config)
        if config.mobility_model in {"et_gdm_lattice", "et_gdm_random"}:
            lookup = make_etgdm_lookup(
                params=ETGDMParameters(
                    mu_model=config.mobility_model,
                    sigma_ev=dd_parameters["sigma_ev"],
                    nu0_hz=dd_parameters["nu0_hz"],
                    a_nn_m=dd_parameters["a_nn_m"],
                    alpha_m=dd_parameters["alpha_m"],
                ),
                data_temperatures_k=dataset.temperatures_k,
                max_voltage_v=config.output.max_voltage_v,
                thickness_m=float(np.min(dataset.thicknesses_m)),
            )

    for index, measurement in enumerate(dataset.measurements):
        if config.fit_model == "murgatroyd":
            c_prefactor, c_exponent = _mobility_temperature_exponents(config.mobility_model)
            gamma_values[index] = float(
                gill_gamma(
                    gamma_b=config.gill_b.guess,
                    gamma_t0_k=config.gill_t0.guess,
                    temperature_k=measurement.temperature_k,
                    lowest=config.min_gamma,
                )
            )
            if config.mobility_model == "gdm":
                mu0_values[index] = float(
                    mu0_vs_temperature(
                        mu_star_m2_v_s=config.gdm_mu_star.guess,
                        c_prefactor=c_prefactor,
                        c_exponent=c_exponent,
                        activation_scale_ev=config.gdm_sigma.guess,
                        temperature_k=measurement.temperature_k,
                    )
                )
            else:
                mu0_values[index] = float(
                    mu0_vs_temperature(
                        mu_star_m2_v_s=config.arrhenius_mu_star.guess,
                        c_prefactor=c_prefactor,
                        c_exponent=c_exponent,
                        activation_scale_ev=config.arrhenius_e_act.guess,
                        temperature_k=measurement.temperature_k,
                    )
                )
            _store_curve(
                output_bias,
                fitted,
                slopes,
                index,
                sclc_current(
                    mu0_m2_v_s=mu0_values[index],
                    gamma_m_sqrt_v=gamma_values[index],
                    thickness_m=measurement.thickness_m,
                    eps_r=config.eps_r,
                    bias_v=output_bias - (_current_vbi_guess(config)),
                ),
            )
        else:
            solver_result = solve_oddd(
                DriftDiffusionInput(
                    eps_r=config.eps_r,
                    phi0_ev=(config.phi1.guess, config.phi2.guess),
                    sigma_ev=dd_parameters["sigma_ev"],
                    nu0_hz=dd_parameters["nu0_hz"],
                    a_nn_m=dd_parameters["a_nn_m"],
                    alpha_m=dd_parameters["alpha_m"],
                    temperature_k=measurement.temperature_k,
                    thickness_m=measurement.thickness_m,
                    bias_v=output_bias,
                    mobility_model=config.mobility_model,
                    params=config.dd,
                    lookup=lookup,
                    trap=config.trap,
                )
            )
            mu0_values[index] = solver_result.mu0_m2_v_s
            if config.mobility_model in {"et_gdm_lattice", "et_gdm_random"} and lookup is not None:
                mu0_values[index] *= float(
                    et_gdm_enhancement(
                        lookup=lookup,
                        mu0_m2_v_s=solver_result.mu0_m2_v_s,
                        temperature_k=measurement.temperature_k,
                        gamma_teff=0.67,
                        concentration=np.asarray([0.0]),
                        field_norm=np.asarray([0.0]),
                    )[0]
                )
            _store_curve(output_bias, fitted, slopes, index, solver_result.current_density_a_m2)

    return FitResult(
        config=config,
        dataset=dataset,
        bias_axis_v=output_bias,
        fitted_current_density_a_m2=fitted,
        fitted_slopes=slopes,
        mu0_m2_v_s=mu0_values,
        gamma_m_sqrt_v=gamma_values,
        objective_value=float("nan"),
        parameter_records=[],
        model_parameters={},
    )


def fit_dataset(dataset: Dataset, config: FitConfig) -> FitResult:
    if dataset.selected_points <= 0:
        raise ValueError("No data points selected for fitting. Run range selection first.")
    if config.fit_model == "murgatroyd":
        if config.constrained:
            return _fit_murgatroyd_constrained(dataset, config)
        return _fit_murgatroyd_free(dataset, config)
    return _fit_drift_diffusion(dataset, config)


def save_fit_result(result: FitResult, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    temperatures = result.dataset.temperatures_k

    jv_table = np.column_stack([result.bias_axis_v, result.fitted_current_density_a_m2])
    jv_header = np.concatenate(([np.nan], temperatures))
    np.savetxt(output_path / f"{result.config.project} jV fit.txt", np.vstack([jv_header, jv_table]), delimiter="\t")

    slope_table = np.column_stack([result.bias_axis_v[1:], result.fitted_slopes])
    slope_header = np.concatenate(([np.nan], temperatures))
    np.savetxt(output_path / f"{result.config.project} slope fit.txt", np.vstack([slope_header, slope_table]), delimiter="\t")

    parameter_frame = pd.DataFrame([asdict(record) for record in result.parameter_records])
    parameter_frame.to_csv(output_path / f"{result.config.project} par.txt", sep="\t", index=False)

    mu_gamma = {"T": temperatures, "mu0": result.mu0_m2_v_s}
    if result.gamma_m_sqrt_v is not None:
        mu_gamma["gamma"] = result.gamma_m_sqrt_v
    pd.DataFrame(mu_gamma).to_csv(output_path / f"{result.config.project} mu_gamma.txt", sep="\t", index=False)

    measurements_plain = []
    for measurement in result.dataset.measurements:
        measurements_plain.append(
            {
                "name": measurement.name,
                "path": str(measurement.path),
                "temperature_k": measurement.temperature_k,
                "thickness_m": measurement.thickness_m,
                "bias_v": measurement.bias_v,
                "current_density_a_m2": measurement.current_density_a_m2,
                "slope": measurement.slope,
                "smooth_slope": measurement.smooth_slope,
                "fit_mask": measurement.fit_mask.astype(np.uint8),
            }
        )
    mat_payload = {
        "DATA": {"measurements": measurements_plain},
        "In": _recursive_plain(result.config),
        "Fit": {
            "bias_axis_v": result.bias_axis_v,
            "current_density_a_m2": result.fitted_current_density_a_m2,
            "slopes": result.fitted_slopes,
            "mu0_m2_v_s": result.mu0_m2_v_s,
            "gamma_m_sqrt_v": result.gamma_m_sqrt_v if result.gamma_m_sqrt_v is not None else np.array([]),
            "objective_value": result.objective_value,
            "model_parameters": _recursive_plain(result.model_parameters),
        },
    }
    io.savemat(output_path / f"{result.config.project} all.mat", mat_payload)


def _current_vbi_guess(config: FitConfig) -> float:
    return config.phi1.guess - config.phi2.guess


def _current_vbi_bounds(config: FitConfig) -> tuple[float, float]:
    lower = config.phi1.lower - config.phi2.upper
    upper = config.phi1.upper - config.phi2.lower
    return lower, upper


def _mobility_temperature_exponents(mobility_model: str) -> tuple[float, float]:
    if mobility_model == "gdm":
        return 2.0 / 3.0, 2.0
    return 1.0, 1.0


def _masked_curve(measurement: Measurement) -> tuple[np.ndarray, np.ndarray]:
    return measurement.bias_v[measurement.fit_mask], measurement.current_density_a_m2[measurement.fit_mask]


def _store_curve(output_bias: np.ndarray, fitted: np.ndarray, slopes: np.ndarray, index: int, curve: np.ndarray) -> None:
    safe_curve = np.asarray(curve, dtype=float)
    safe_curve = np.where(np.isfinite(safe_curve), safe_curve, np.nan)
    fitted[:, index] = safe_curve
    if np.all(np.isfinite(safe_curve)) and np.all(safe_curve > 0.0):
        slopes[:, index] = _log_slope(output_bias, safe_curve)
    else:
        slopes[:, index] = np.nan


def _free_fit_temperature(
    measurement: Measurement,
    config: FitConfig,
    v_bi: float,
) -> tuple[np.ndarray, float, float, float]:
    bias, current = _masked_curve(measurement)
    c_prefactor, c_exponent = _mobility_temperature_exponents(config.mobility_model)
    if config.mobility_model == "gdm":
        mu_guess = float(
            mu0_vs_temperature(
                mu_star_m2_v_s=config.gdm_mu_star.guess,
                c_prefactor=c_prefactor,
                c_exponent=c_exponent,
                activation_scale_ev=config.gdm_sigma.guess,
                temperature_k=measurement.temperature_k,
            )
        )
    else:
        mu_guess = float(
            mu0_vs_temperature(
                mu_star_m2_v_s=config.arrhenius_mu_star.guess,
                c_prefactor=c_prefactor,
                c_exponent=c_exponent,
                activation_scale_ev=config.arrhenius_e_act.guess,
                temperature_k=measurement.temperature_k,
            )
        )
    gamma_guess = float(gill_gamma(config.gill_b.guess, config.gill_t0.guess, measurement.temperature_k, config.min_gamma))
    effective_bias = bias - v_bi

    def objective(parameters: np.ndarray) -> float:
        mu0 = 10.0 ** parameters[0]
        gamma = max(config.min_gamma, parameters[1])
        model_current = sclc_current(mu0, gamma, measurement.thickness_m, config.eps_r, effective_bias)
        if not np.all(np.isfinite(model_current)) or np.any(model_current <= 0.0):
            return 1.0e6
        return float(np.sum(np.square(np.log10(np.abs(current)) - np.log10(np.abs(model_current)))))

    fit = optimize.minimize(
        objective,
        x0=np.asarray([np.log10(mu_guess), gamma_guess], dtype=float),
        method="Nelder-Mead",
        options={"maxiter": 500},
    )
    mu0_fit = 10.0 ** fit.x[0]
    gamma_fit = fit.x[1]
    model_current = sclc_current(mu0_fit, gamma_fit, measurement.thickness_m, config.eps_r, effective_bias)
    error = float(np.sum(np.square(np.log10(np.abs(current)) - np.log10(np.abs(model_current)))))
    return model_current, mu0_fit, gamma_fit, error


def _fit_murgatroyd_free(dataset: Dataset, config: FitConfig) -> FitResult:
    vbi_bounds = _current_vbi_bounds(config)
    selected_points = dataset.selected_points

    def objective(v_bi: float) -> float:
        total = 0.0
        for measurement in dataset.measurements:
            _, _, _, error = _free_fit_temperature(measurement, config, v_bi)
            total += error
        return math.sqrt(total / selected_points)

    scalar_fit = optimize.minimize_scalar(objective, bounds=vbi_bounds, method="bounded")
    final_vbi = float(scalar_fit.x)

    output_bias = config.output.bias_axis()
    fitted = np.full((output_bias.size, len(dataset.measurements)), np.nan, dtype=float)
    slopes = np.full((output_bias.size - 1, len(dataset.measurements)), np.nan, dtype=float)
    mu0_values = np.zeros(len(dataset.measurements), dtype=float)
    gamma_values = np.zeros(len(dataset.measurements), dtype=float)

    total = 0.0
    for index, measurement in enumerate(dataset.measurements):
        _, mu0_fit, gamma_fit, error = _free_fit_temperature(measurement, config, final_vbi)
        mu0_values[index] = mu0_fit
        gamma_values[index] = gamma_fit
        _store_curve(
            output_bias,
            fitted,
            slopes,
            index,
            sclc_current(mu0_fit, gamma_fit, measurement.thickness_m, config.eps_r, output_bias - final_vbi),
        )
        total += error

    c_prefactor, c_exponent = _mobility_temperature_exponents(config.mobility_model)
    parameter_records = [
        ParameterRecord("phi1", config.phi1.guess, config.phi1.guess),
        ParameterRecord("phi2", config.phi2.guess, config.phi1.guess - final_vbi),
    ]

    if len(dataset.measurements) > 1:
        gamma_fit = optimize.minimize(
            lambda parameters: 1.0e8
            * float(
                np.sum(
                    np.square(
                        gamma_values
                        - gill_gamma(parameters[0], parameters[1], dataset.temperatures_k, config.min_gamma)
                    )
                )
            ),
            x0=np.asarray([config.gill_b.guess, config.gill_t0.guess], dtype=float),
            method="Nelder-Mead",
            options={"maxiter": 500},
        )
        fitted_gill_b = float(gamma_fit.x[0])
        fitted_gill_t0 = float(gamma_fit.x[1])
        x_axis = np.power(dataset.temperatures_k, -c_exponent)
        slope, intercept = np.polyfit(x_axis, np.log(mu0_values), 1)
        fitted_mu_star = float(np.exp(intercept))
        fitted_e0 = float((BOLTZMANN_J_K / ELEMENTARY_CHARGE_C) * (-slope) ** (1.0 / c_exponent) / c_prefactor)
    else:
        fitted_gill_b = float(config.gill_b.guess)
        fitted_gill_t0 = float(config.gill_t0.guess)
        fitted_mu_star = float(config.gdm_mu_star.guess if config.mobility_model == "gdm" else config.arrhenius_mu_star.guess)
        fitted_e0 = float(config.gdm_sigma.guess if config.mobility_model == "gdm" else config.arrhenius_e_act.guess)

    parameter_records.extend(
        [
            ParameterRecord("Gill B", config.gill_b.guess, fitted_gill_b),
            ParameterRecord("Gill T0", config.gill_t0.guess, fitted_gill_t0),
        ]
    )
    if config.mobility_model == "gdm":
        parameter_records.extend(
            [
                ParameterRecord("GDM mu*", config.gdm_mu_star.guess, fitted_mu_star),
                ParameterRecord("GDM sigma", config.gdm_sigma.guess, fitted_e0),
            ]
        )
    else:
        parameter_records.extend(
            [
                ParameterRecord("Arrhenius mu*", config.arrhenius_mu_star.guess, fitted_mu_star),
                ParameterRecord("Arrhenius Eact", config.arrhenius_e_act.guess, fitted_e0),
            ]
        )

    return FitResult(
        config=config,
        dataset=dataset,
        bias_axis_v=output_bias,
        fitted_current_density_a_m2=fitted,
        fitted_slopes=slopes,
        mu0_m2_v_s=mu0_values,
        gamma_m_sqrt_v=gamma_values,
        objective_value=math.sqrt(total / selected_points),
        parameter_records=parameter_records,
        model_parameters={
            "Vbi": final_vbi,
            "Gill_B": fitted_gill_b,
            "Gill_T0": fitted_gill_t0,
            "mu_star": fitted_mu_star,
            "E0": fitted_e0,
        },
    )


def _fit_murgatroyd_constrained(dataset: Dataset, config: FitConfig) -> FitResult:
    c_prefactor, c_exponent = _mobility_temperature_exponents(config.mobility_model)
    vbi_guess = _current_vbi_guess(config)
    vbi_lower, vbi_upper = _current_vbi_bounds(config)
    if config.mobility_model == "gdm":
        mu_spec = config.gdm_mu_star
        e0_spec = config.gdm_sigma
    else:
        mu_spec = config.arrhenius_mu_star
        e0_spec = config.arrhenius_e_act

    bounds = [
        (vbi_lower, vbi_upper),
        (math.log10(mu_spec.lower), math.log10(mu_spec.upper)),
        (e0_spec.lower, e0_spec.upper),
        (math.log10(config.gill_b.lower), math.log10(config.gill_b.upper)),
        (config.gill_t0.lower, config.gill_t0.upper),
    ]
    x0 = np.asarray(
        [
            vbi_guess,
            math.log10(mu_spec.guess),
            e0_spec.guess,
            math.log10(config.gill_b.guess),
            config.gill_t0.guess,
        ],
        dtype=float,
    )

    def objective(parameters: np.ndarray) -> float:
        total = 0.0
        for measurement in dataset.measurements:
            bias, current = _masked_curve(measurement)
            gamma = float(gill_gamma(10.0 ** parameters[3], parameters[4], measurement.temperature_k, config.min_gamma))
            mu0 = float(
                mu0_vs_temperature(
                    mu_star_m2_v_s=10.0 ** parameters[1],
                    c_prefactor=c_prefactor,
                    c_exponent=c_exponent,
                    activation_scale_ev=parameters[2],
                    temperature_k=measurement.temperature_k,
                )
            )
            model_current = sclc_current(mu0, gamma, measurement.thickness_m, config.eps_r, bias - parameters[0])
            if not np.all(np.isfinite(model_current)) or np.any(model_current <= 0.0):
                return 1.0e6
            total += float(np.sum(np.square(np.log10(np.abs(current)) - np.log10(np.abs(model_current)))))
        return math.sqrt(total / dataset.selected_points)

    fit = optimize.minimize(objective, x0=x0, bounds=bounds, method="L-BFGS-B")
    fitted_parameters = fit.x

    output_bias = config.output.bias_axis()
    fitted = np.full((output_bias.size, len(dataset.measurements)), np.nan, dtype=float)
    slopes = np.full((output_bias.size - 1, len(dataset.measurements)), np.nan, dtype=float)
    mu0_values = np.zeros(len(dataset.measurements), dtype=float)
    gamma_values = np.zeros(len(dataset.measurements), dtype=float)
    for index, measurement in enumerate(dataset.measurements):
        gamma_values[index] = float(
            gill_gamma(10.0 ** fitted_parameters[3], fitted_parameters[4], measurement.temperature_k, config.min_gamma)
        )
        mu0_values[index] = float(
            mu0_vs_temperature(
                mu_star_m2_v_s=10.0 ** fitted_parameters[1],
                c_prefactor=c_prefactor,
                c_exponent=c_exponent,
                activation_scale_ev=fitted_parameters[2],
                temperature_k=measurement.temperature_k,
            )
        )
        _store_curve(
            output_bias,
            fitted,
            slopes,
            index,
            sclc_current(
                mu0_m2_v_s=mu0_values[index],
                gamma_m_sqrt_v=gamma_values[index],
                thickness_m=measurement.thickness_m,
                eps_r=config.eps_r,
                bias_v=output_bias - fitted_parameters[0],
            ),
        )

    parameter_records = [
        ParameterRecord("phi1", config.phi1.guess, config.phi1.guess),
        ParameterRecord("phi2", config.phi2.guess, config.phi1.guess - float(fitted_parameters[0])),
        ParameterRecord("Gill B", config.gill_b.guess, 10.0 ** fitted_parameters[3]),
        ParameterRecord("Gill T0", config.gill_t0.guess, float(fitted_parameters[4])),
    ]
    if config.mobility_model == "gdm":
        parameter_records.extend(
            [
                ParameterRecord("GDM mu*", config.gdm_mu_star.guess, 10.0 ** fitted_parameters[1]),
                ParameterRecord("GDM sigma", config.gdm_sigma.guess, float(fitted_parameters[2])),
            ]
        )
    else:
        parameter_records.extend(
            [
                ParameterRecord("Arrhenius mu*", config.arrhenius_mu_star.guess, 10.0 ** fitted_parameters[1]),
                ParameterRecord("Arrhenius Eact", config.arrhenius_e_act.guess, float(fitted_parameters[2])),
            ]
        )

    return FitResult(
        config=config,
        dataset=dataset,
        bias_axis_v=output_bias,
        fitted_current_density_a_m2=fitted,
        fitted_slopes=slopes,
        mu0_m2_v_s=mu0_values,
        gamma_m_sqrt_v=gamma_values,
        objective_value=float(fit.fun),
        parameter_records=parameter_records,
        model_parameters={
            "Vbi": float(fitted_parameters[0]),
            "mu_star": 10.0 ** fitted_parameters[1],
            "E0": float(fitted_parameters[2]),
            "Gill_B": 10.0 ** fitted_parameters[3],
            "Gill_T0": float(fitted_parameters[4]),
        },
    )


def _current_dd_parameters(config: FitConfig) -> dict[str, float]:
    parameters = {
        "phi1_ev": config.phi1.guess,
        "phi2_ev": config.phi2.guess,
        "sigma_ev": config.egdm_sigma.guess,
        "nu0_hz": config.egdm_nu0.guess,
        "a_nn_m": config.egdm_a_nn.guess,
        "alpha_m": config.et_gdm_alpha.guess,
    }
    return parameters


def _dd_parameter_vector(config: FitConfig) -> tuple[np.ndarray, list[tuple[float, float]], list[str]]:
    vector = np.asarray(
        [
            config.phi1.guess,
            config.phi2.guess,
            config.egdm_sigma.guess,
            math.log10(config.egdm_nu0.guess),
            1.0e9 * config.egdm_a_nn.guess,
        ],
        dtype=float,
    )
    bounds = [
        (config.phi1.lower, config.phi1.upper),
        (config.phi2.lower, config.phi2.upper),
        (config.egdm_sigma.lower, config.egdm_sigma.upper),
        (math.log10(config.egdm_nu0.lower), math.log10(config.egdm_nu0.upper)),
        (1.0e9 * config.egdm_a_nn.lower, 1.0e9 * config.egdm_a_nn.upper),
    ]
    names = ["phi1", "phi2", "sigma", "log10_nu0", "aNN_nm"]
    if config.mobility_model in {"et_gdm_lattice", "et_gdm_random"}:
        vector = np.concatenate([vector, np.asarray([1.0e9 * config.et_gdm_alpha.guess], dtype=float)])
        bounds.append((1.0e9 * config.et_gdm_alpha.lower, 1.0e9 * config.et_gdm_alpha.upper))
        names.append("alpha_nm")
    return vector, bounds, names


def _dd_parameter_dict(parameters: np.ndarray) -> dict[str, float]:
    output = {
        "phi1_ev": float(parameters[0]),
        "phi2_ev": float(parameters[1]),
        "sigma_ev": float(parameters[2]),
        "nu0_hz": 10.0 ** float(parameters[3]),
        "a_nn_m": 1.0e-9 * float(parameters[4]),
        "alpha_m": None,
    }
    if parameters.size > 5:
        output["alpha_m"] = 1.0e-9 * float(parameters[5])
    return output


def _solve_dd_measurement(
    measurement: Measurement,
    config: FitConfig,
    parameter_dict: dict[str, float],
    lookup: Any,
    bias_v: np.ndarray,
) -> DriftDiffusionResult:
    return solve_oddd(
        DriftDiffusionInput(
            eps_r=config.eps_r,
            phi0_ev=(parameter_dict["phi1_ev"], parameter_dict["phi2_ev"]),
            sigma_ev=parameter_dict["sigma_ev"],
            nu0_hz=parameter_dict["nu0_hz"],
            a_nn_m=parameter_dict["a_nn_m"],
            alpha_m=parameter_dict["alpha_m"],
            temperature_k=measurement.temperature_k,
            thickness_m=measurement.thickness_m,
            bias_v=bias_v,
            mobility_model=config.mobility_model,
            params=config.dd,
            lookup=lookup,
            trap=config.trap,
        )
    )


def _fit_drift_diffusion(dataset: Dataset, config: FitConfig) -> FitResult:
    x0, bounds, _ = _dd_parameter_vector(config)
    selected_points = dataset.selected_points
    penalty = 1.0e6

    def objective(parameters: np.ndarray) -> float:
        parameter_dict = _dd_parameter_dict(parameters)
        lookup = None
        if config.mobility_model in {"et_gdm_lattice", "et_gdm_random"}:
            lookup = make_etgdm_lookup(
                params=ETGDMParameters(
                    mu_model=config.mobility_model,
                    sigma_ev=parameter_dict["sigma_ev"],
                    nu0_hz=parameter_dict["nu0_hz"],
                    a_nn_m=parameter_dict["a_nn_m"],
                    alpha_m=parameter_dict["alpha_m"],
                ),
                data_temperatures_k=dataset.temperatures_k,
                max_voltage_v=max(float(np.max(measurement.bias_v[measurement.fit_mask])) for measurement in dataset.measurements),
                thickness_m=float(np.min(dataset.thicknesses_m)),
            )
        total = 0.0
        for measurement in dataset.measurements:
            selected_bias, selected_current = _masked_curve(measurement)
            if config.speed_mode:
                n_bias = int(math.ceil(config.output.points_per_decade * math.log10(selected_bias.max() / selected_bias.min()) + 1.0))
                solver_bias = np.logspace(np.log10(selected_bias.min()), np.log10(selected_bias.max()), n_bias)
            else:
                solver_bias = selected_bias
            try:
                solver_result = _solve_dd_measurement(measurement, config, parameter_dict, lookup, solver_bias)
            except Exception:
                return penalty
            finite = np.isfinite(solver_result.current_density_a_m2)
            if config.speed_mode:
                if int(np.sum(finite)) < 2:
                    return penalty
                interpolator = PchipInterpolator(
                    solver_bias[finite],
                    solver_result.current_density_a_m2[finite],
                    extrapolate=False,
                )
                model_current = interpolator(selected_bias)
            else:
                model_current = solver_result.current_density_a_m2
            if not np.all(np.isfinite(model_current)) or np.any(model_current <= 0.0):
                return penalty
            total += float(np.sum(np.square(np.log10(np.abs(selected_current)) - np.log10(np.abs(model_current)))))
        return math.sqrt(total / selected_points)

    fit = optimize.minimize(objective, x0=x0, bounds=bounds, method="L-BFGS-B")
    fitted_parameters = _dd_parameter_dict(fit.x)
    lookup = None
    if config.mobility_model in {"et_gdm_lattice", "et_gdm_random"}:
        lookup = make_etgdm_lookup(
            params=ETGDMParameters(
                mu_model=config.mobility_model,
                sigma_ev=fitted_parameters["sigma_ev"],
                nu0_hz=fitted_parameters["nu0_hz"],
                a_nn_m=fitted_parameters["a_nn_m"],
                alpha_m=fitted_parameters["alpha_m"],
            ),
            data_temperatures_k=dataset.temperatures_k,
            max_voltage_v=config.output.max_voltage_v,
            thickness_m=float(np.min(dataset.thicknesses_m)),
        )

    output_bias = config.output.bias_axis()
    fitted = np.full((output_bias.size, len(dataset.measurements)), np.nan, dtype=float)
    slopes = np.full((output_bias.size - 1, len(dataset.measurements)), np.nan, dtype=float)
    mu0_values = np.zeros(len(dataset.measurements), dtype=float)
    for index, measurement in enumerate(dataset.measurements):
        solver_result = _solve_dd_measurement(measurement, config, fitted_parameters, lookup, output_bias)
        _store_curve(output_bias, fitted, slopes, index, solver_result.current_density_a_m2)
        mu0_values[index] = solver_result.mu0_m2_v_s
        if config.mobility_model in {"et_gdm_lattice", "et_gdm_random"} and lookup is not None:
            mu0_values[index] *= float(
                et_gdm_enhancement(
                    lookup=lookup,
                    mu0_m2_v_s=solver_result.mu0_m2_v_s,
                    temperature_k=measurement.temperature_k,
                    gamma_teff=0.67,
                    concentration=np.asarray([0.0]),
                    field_norm=np.asarray([0.0]),
                )[0]
            )

    parameter_records = [
        ParameterRecord("phi1", config.phi1.guess, fitted_parameters["phi1_ev"]),
        ParameterRecord("phi2", config.phi2.guess, fitted_parameters["phi2_ev"]),
        ParameterRecord("sigma", config.egdm_sigma.guess, fitted_parameters["sigma_ev"]),
        ParameterRecord("nu0", config.egdm_nu0.guess, fitted_parameters["nu0_hz"]),
        ParameterRecord("aNN", config.egdm_a_nn.guess, fitted_parameters["a_nn_m"]),
    ]
    if fitted_parameters["alpha_m"] is not None:
        parameter_records.append(ParameterRecord("alpha", config.et_gdm_alpha.guess, fitted_parameters["alpha_m"]))

    return FitResult(
        config=config,
        dataset=dataset,
        bias_axis_v=output_bias,
        fitted_current_density_a_m2=fitted,
        fitted_slopes=slopes,
        mu0_m2_v_s=mu0_values,
        gamma_m_sqrt_v=None,
        objective_value=float(fit.fun),
        parameter_records=parameter_records,
        model_parameters=fitted_parameters,
    )
