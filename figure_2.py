#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / ".cache"))

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize

from fitsclc import FitConfig, fit_dataset, load_dataset, select_fit_ranges, smooth_dataset
from fitsclc.models import BOLTZMANN_J_K, ELEMENTARY_CHARGE_C, EPSILON_0_F_M, gill_gamma


FIGURE2_MEMBERS = [
    "HOMO_TQ1_pristine_160nm_200K.txt",
    "HOMO_TQ1_pristine_160nm_220K.txt",
    "HOMO_TQ1_pristine_160nm_240K.txt",
    "HOMO_TQ1_pristine_160nm_260K.txt",
    "HOMO_TQ1_pristine_160nm_280K.txt",
    "HOMO_TQ1_pristine_160nm_300K.txt",
]


@dataclass(slots=True)
class GammaZeroResult:
    vbi_v: float
    mu0_m2_v_s: np.ndarray
    gamma_m_sqrt_v: np.ndarray
    fitted_current_density_a_m2: np.ndarray
    slope_masks: list[np.ndarray]
    objective_value: float


def extract_figure2_files(zip_path: Path, temp_root: Path) -> list[Path]:
    temp_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        available = set(archive.namelist())
        missing = [name for name in FIGURE2_MEMBERS if name not in available]
        if missing:
            raise FileNotFoundError(f"Missing Figure 2 members in archive: {missing}")
        paths: list[Path] = []
        for member in FIGURE2_MEMBERS:
            target = temp_root / Path(member).name
            with archive.open(member) as source, target.open("wb") as sink:
                sink.write(source.read())
            paths.append(target)
    return paths


def make_base_config(min_voltage_v: float, max_voltage_v: float, points_per_decade: int) -> FitConfig:
    config = FitConfig(project="figure_2", fit_model="murgatroyd", mobility_model="gdm", positive_gamma=True)
    config.output.min_voltage_v = min_voltage_v
    config.output.max_voltage_v = max_voltage_v
    config.output.points_per_decade = points_per_decade
    config.range_config.method = "auto"
    return config


def fit_gdm_relation(temperatures_k: np.ndarray, mu0_m2_v_s: np.ndarray) -> tuple[float, float]:
    x = np.power(temperatures_k, -2.0)
    y = np.log(mu0_m2_v_s)
    slope, intercept = np.polyfit(x, y, 1)
    mu_star = float(np.exp(intercept))
    sigma_ev = float((BOLTZMANN_J_K / ELEMENTARY_CHARGE_C) * np.sqrt(max(0.0, -slope)) / (2.0 / 3.0))
    return mu_star, sigma_ev


def fit_gill_relation(temperatures_k: np.ndarray, gamma_m_sqrt_v: np.ndarray) -> tuple[float, float]:
    objective = lambda parameters: float(
        np.sum(np.square(gamma_m_sqrt_v - gill_gamma(parameters[0], parameters[1], temperatures_k, 0.0)))
    )
    fit = optimize.minimize(
        objective,
        x0=np.asarray([2.8e-5, 600.0], dtype=float),
        method="Nelder-Mead",
        options={"maxiter": 1000},
    )
    return float(fit.x[0]), float(fit.x[1])


def select_slope2_masks(dataset, min_voltage_v: float, window_radius: int) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    for measurement in dataset.measurements:
        candidate = np.where(measurement.bias_v[1:] >= min_voltage_v)[0]
        if candidate.size == 0:
            candidate = np.arange(measurement.smooth_slope.size)
        best_index = int(candidate[np.argmin(np.abs(measurement.smooth_slope[candidate] - 2.0))])
        lo = max(0, best_index - window_radius)
        hi = min(measurement.bias_v.size - 1, best_index + window_radius + 1)
        mask = np.zeros_like(measurement.bias_v, dtype=bool)
        mask[lo : hi + 1] = True
        masks.append(mask)
    return masks


def fit_gamma_zero_branch(dataset, output_bias_v: np.ndarray, masks: list[np.ndarray], eps_r: float) -> GammaZeroResult:
    prefactor = (9.0 / 8.0) * EPSILON_0_F_M * eps_r
    total_points = int(sum(int(mask.sum()) for mask in masks))

    def fit_mu0_for_vbi(measurement, mask: np.ndarray, vbi_v: float) -> tuple[float, float]:
        bias_v = measurement.bias_v[mask]
        current_density = measurement.current_density_a_m2[mask]
        effective_bias_v = bias_v - vbi_v
        if np.any(effective_bias_v <= 0.0):
            return float("nan"), float("inf")
        log_mu0 = np.mean(
            np.log(current_density)
            - np.log(prefactor)
            + 3.0 * np.log(measurement.thickness_m)
            - 2.0 * np.log(effective_bias_v)
        )
        mu0_m2_v_s = float(np.exp(log_mu0))
        model_current_density = prefactor * mu0_m2_v_s * measurement.thickness_m**-3 * np.square(effective_bias_v)
        error = float(np.sum(np.square(np.log10(current_density) - np.log10(model_current_density))))
        return mu0_m2_v_s, error

    def objective(vbi_v: float) -> float:
        total = 0.0
        for measurement, mask in zip(dataset.measurements, masks):
            _, error = fit_mu0_for_vbi(measurement, mask, vbi_v)
            if not np.isfinite(error):
                return 1.0e6
            total += error
        return float(np.sqrt(total / total_points))

    fit = optimize.minimize_scalar(objective, bounds=(-0.2, 0.2), method="bounded")
    vbi_v = float(fit.x)

    mu0_values = np.zeros(len(dataset.measurements), dtype=float)
    fitted_current_density = np.full((output_bias_v.size, len(dataset.measurements)), np.nan, dtype=float)
    gamma_values = np.zeros(len(dataset.measurements), dtype=float)
    for index, (measurement, mask) in enumerate(zip(dataset.measurements, masks)):
        mu0_values[index], _ = fit_mu0_for_vbi(measurement, mask, vbi_v)
        effective_bias_v = output_bias_v - vbi_v
        valid = effective_bias_v > 0.0
        fitted_current_density[valid, index] = (
            prefactor * mu0_values[index] * measurement.thickness_m**-3 * np.square(effective_bias_v[valid])
        )

    return GammaZeroResult(
        vbi_v=vbi_v,
        mu0_m2_v_s=mu0_values,
        gamma_m_sqrt_v=gamma_values,
        fitted_current_density_a_m2=fitted_current_density,
        slope_masks=masks,
        objective_value=float(fit.fun),
    )


def plot_figure_2(dataset_raw, dataset_red, red_result, blue_result: GammaZeroResult, output_bias_v: np.ndarray, output_path: Path) -> None:
    temperatures_k = dataset_raw.temperatures_k
    inverse_t = 1.0 / temperatures_k
    inverse_t2 = 1.0 / np.square(temperatures_k)

    red_mu_star, red_sigma_ev = fit_gdm_relation(temperatures_k, red_result.mu0_m2_v_s)
    blue_mu_star, blue_sigma_ev = fit_gdm_relation(temperatures_k, blue_result.mu0_m2_v_s)
    red_gill_b, red_gill_t0 = fit_gill_relation(temperatures_k, red_result.gamma_m_sqrt_v)

    t_grid = np.linspace(float(np.min(temperatures_k)), float(np.max(temperatures_k)), 300)
    x_grid_t = 1.0 / t_grid
    x_grid_t2 = 1.0 / np.square(t_grid)
    k_t_grid_ev = BOLTZMANN_J_K * t_grid / ELEMENTARY_CHARGE_C
    red_mu_line = red_mu_star * np.exp(-np.square((2.0 / 3.0) * red_sigma_ev / k_t_grid_ev))
    blue_mu_line = blue_mu_star * np.exp(-np.square((2.0 / 3.0) * blue_sigma_ev / k_t_grid_ev))
    red_gamma_line = gill_gamma(red_gill_b, red_gill_t0, t_grid, 0.0)

    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    figure = plt.figure(figsize=(13, 8), constrained_layout=True)
    mosaic = figure.subplot_mosaic(
        [["jv", "mu"], ["slope", "gamma"]],
        width_ratios=[1.65, 1.0],
        height_ratios=[1.0, 0.8],
    )
    ax_jv = mosaic["jv"]
    ax_slope = mosaic["slope"]
    ax_mu = mosaic["mu"]
    ax_gamma = mosaic["gamma"]

    for index, measurement in enumerate(dataset_raw.measurements):
        ax_jv.plot(
            measurement.bias_v,
            measurement.current_density_a_m2,
            linestyle="none",
            marker="o",
            markersize=4,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.8,
        )
        ax_jv.plot(output_bias_v, red_result.fitted_current_density_a_m2[:, index], color="#c03a2b", linewidth=1.7)
        ax_jv.plot(output_bias_v, blue_result.fitted_current_density_a_m2[:, index], color="#2e86c1", linewidth=1.4)

        slope_bias_v = measurement.bias_v[1:]
        ax_slope.plot(
            slope_bias_v,
            measurement.slope,
            linestyle="none",
            marker="o",
            markersize=3.5,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.7,
        )
        ax_slope.plot(slope_bias_v, measurement.smooth_slope, color="0.3", linewidth=1.0, alpha=0.8)
    ax_slope.axhline(2.0, color="0.25", linestyle="--", linewidth=1.0, label="slope = 2")

    ax_mu.plot(inverse_t2, red_result.mu0_m2_v_s, linestyle="none", marker="s", markersize=6, markerfacecolor="white", markeredgecolor="#c03a2b", markeredgewidth=1.3, label=r"$\gamma \geq 0$")
    ax_mu.plot(inverse_t2, blue_result.mu0_m2_v_s, linestyle="none", marker="o", markersize=6, markerfacecolor="white", markeredgecolor="#2e86c1", markeredgewidth=1.3, label=r"$\gamma = 0$")
    ax_mu.plot(x_grid_t2, red_mu_line, color="#c03a2b", linewidth=1.6)
    ax_mu.plot(x_grid_t2, blue_mu_line, color="#2e86c1", linewidth=1.6)

    ax_gamma.plot(inverse_t, red_result.gamma_m_sqrt_v, linestyle="none", marker="s", markersize=6, markerfacecolor="white", markeredgecolor="#c03a2b", markeredgewidth=1.3, label=r"$\gamma \geq 0$")
    ax_gamma.plot(x_grid_t, red_gamma_line, color="#c03a2b", linewidth=1.6)
    ax_gamma.plot(inverse_t, blue_result.gamma_m_sqrt_v, linestyle="none", marker="o", markersize=6, markerfacecolor="white", markeredgecolor="#2e86c1", markeredgewidth=1.3, label=r"$\gamma = 0$")
    ax_gamma.plot(x_grid_t, np.zeros_like(x_grid_t), color="#2e86c1", linewidth=1.4)

    ax_jv.set_xscale("log")
    ax_jv.set_yscale("log")
    ax_jv.set_xlabel("Voltage [V]")
    ax_jv.set_ylabel(r"Current Density [A/m$^2$]")
    ax_jv.set_title("Figure 2a: Pristine TQ1 J-V Data And Fits")

    ax_slope.set_xscale("log")
    ax_slope.set_ylim(0.0, 5.0)
    ax_slope.set_xlabel("Voltage [V]")
    ax_slope.set_ylabel(r"$d\log(J)/d\log(V)$")
    ax_slope.legend(loc="upper left", fontsize=8, frameon=False)

    ax_mu.set_yscale("log")
    ax_mu.set_xlabel(r"$1/T^2$ [K$^{-2}$]")
    ax_mu.set_ylabel(r"$\mu_0$ [m$^2$/Vs]")
    ax_mu.set_title("Figure 2b: Extracted Zero-Field Mobilities")
    ax_mu.legend(loc="best", fontsize=8, frameon=False)

    ax_gamma.set_xlabel(r"$1/T$ [K$^{-1}$]")
    ax_gamma.set_ylabel(r"$\gamma$ [(V/m)$^{-1/2}$]")
    ax_gamma.set_title("Figure 2c: Field Enhancement")
    ax_gamma.legend(loc="best", fontsize=8, frameon=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)

    print("Saved:", output_path)
    print()
    print("Positive-gamma branch")
    print(f"  Vbi [V]: {red_result.model_parameters['Vbi']:.6g}")
    print(f"  objective: {red_result.objective_value:.6g}")
    print(f"  GDM mu* [m^2/Vs]: {red_mu_star:.6g}")
    print(f"  GDM sigma [eV]: {red_sigma_ev:.6g}")
    print(f"  Gill B [(V/m)^-0.5 eV]: {red_gill_b:.6g}")
    print(f"  Gill T0 [K]: {red_gill_t0:.6g}")
    for temperature_k, mu0_value, gamma_value in zip(temperatures_k, red_result.mu0_m2_v_s, red_result.gamma_m_sqrt_v):
        print(f"  T={temperature_k:.0f} K  mu0={mu0_value:.6e}  gamma={gamma_value:.6e}")
    print()
    print("Gamma-zero branch")
    print(f"  Vbi [V]: {blue_result.vbi_v:.6g}")
    print(f"  objective: {blue_result.objective_value:.6g}")
    print(f"  GDM mu* [m^2/Vs]: {blue_mu_star:.6g}")
    print(f"  GDM sigma [eV]: {blue_sigma_ev:.6g}")
    for temperature_k, mu0_value in zip(temperatures_k, blue_result.mu0_m2_v_s):
        print(f"  T={temperature_k:.0f} K  mu0={mu0_value:.6e}  gamma=0")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the Figure 2 analysis for pristine TQ1 data.")
    parser.add_argument(
        "--zip-path",
        default="hole-only sample data.zip",
        help="Path to the sample-data zip archive that contains the pristine TQ1 series.",
    )
    parser.add_argument(
        "--output",
        default="python-output/figure_2.png",
        help="Path to the output image file.",
    )
    parser.add_argument(
        "--slope2-window-radius",
        type=int,
        default=3,
        help="Half-width of the local window used for the gamma=0 slope≈2 fit.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively after saving.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    zip_path = Path(args.zip_path)
    if not zip_path.is_absolute():
        zip_path = repo_root / zip_path
    if not zip_path.exists():
        raise FileNotFoundError(f"Could not find sample-data archive: {zip_path}")

    with tempfile.TemporaryDirectory(prefix="figure2-data-") as tmp_dir:
        data_paths = extract_figure2_files(zip_path, Path(tmp_dir))

        bias_min = min(float(np.min(np.loadtxt(path)[:, 0])) for path in data_paths)
        bias_max = max(float(np.max(np.loadtxt(path)[:, 0])) for path in data_paths)
        config = make_base_config(min_voltage_v=bias_min, max_voltage_v=bias_max, points_per_decade=70)

        dataset_red = select_fit_ranges(smooth_dataset(load_dataset(data_paths, config), config), config)
        red_result = fit_dataset(dataset_red, config)

        dataset_blue = smooth_dataset(load_dataset(data_paths, config), config)
        slope2_masks = select_slope2_masks(
            dataset_blue,
            min_voltage_v=config.range_config.auto_min_voltage_v,
            window_radius=max(0, args.slope2_window_radius),
        )
        blue_result = fit_gamma_zero_branch(dataset_blue, red_result.bias_axis_v, slope2_masks, config.eps_r)

        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = repo_root / output_path
        plot_figure_2(dataset_blue, dataset_red, red_result, blue_result, red_result.bias_axis_v, output_path)

        if args.show:
            image = plt.imread(output_path)
            plt.figure(figsize=(13, 8))
            plt.imshow(image)
            plt.axis("off")
            plt.show()


if __name__ == "__main__":
    main()
