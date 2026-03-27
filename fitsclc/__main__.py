from __future__ import annotations

import argparse
from pathlib import Path

from .workflow import FitConfig, fit_dataset, generate_guess_curves, load_dataset, save_fit_result, select_fit_ranges, smooth_dataset


def _collect_input_files(values: list[str]) -> list[Path]:
    files: list[Path] = []
    for value in values:
        path = Path(value)
        if path.is_dir():
            files.extend(sorted(path.glob("*.txt")))
        else:
            files.append(path)
    if not files:
        raise ValueError("No input files found")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Python port of the FitSCLC fitting workflow.")
    parser.add_argument("inputs", nargs="+", help="Input .txt files or directories containing them")
    parser.add_argument("--config-json", help="Path to a JSON file with FitConfig fields")
    parser.add_argument("--output-dir", default="python-output", help="Directory for exported result files")
    parser.add_argument("--project", help="Project name used in exported file names")
    parser.add_argument("--fit-model", choices=["murgatroyd", "drift_diffusion"])
    parser.add_argument("--mobility-model", choices=["gdm", "arrhenius", "egdm", "cgdm", "et_gdm_lattice", "et_gdm_random"])
    parser.add_argument("--range-method", choices=["auto", "voltage", "current"])
    parser.add_argument("--current-unit", choices=["mA_cm2", "A_m2"])
    parser.add_argument("--constrained", action="store_true", help="Use the constrained global Murgatroyd fit")
    parser.add_argument("--full-bias", action="store_true", help="Disable the reduced-bias speed mode in drift-diffusion fits")
    parser.add_argument("--no-smooth", action="store_true", help="Skip the smoothing pass before auto range selection")
    parser.add_argument("--guess-only", action="store_true", help="Export model curves from the current parameter guesses instead of fitting")
    args = parser.parse_args()

    config = FitConfig.from_json(args.config_json) if args.config_json else FitConfig()
    if args.project:
        config.project = args.project
    if args.fit_model:
        config.fit_model = args.fit_model
    if args.mobility_model:
        config.mobility_model = args.mobility_model
    if args.range_method:
        config.range_config.method = args.range_method
    if args.current_unit:
        config.current_input_unit = args.current_unit
    if args.constrained:
        config.constrained = True
    if args.full_bias:
        config.speed_mode = False

    input_files = _collect_input_files(args.inputs)
    dataset = load_dataset([str(path) for path in input_files], config)
    if not args.no_smooth:
        dataset = smooth_dataset(dataset, config)
    dataset = select_fit_ranges(dataset, config)

    if args.guess_only:
        result = generate_guess_curves(dataset, config)
        mode = "guess"
    else:
        result = fit_dataset(dataset, config)
        mode = "fit"

    save_fit_result(result, args.output_dir)

    print(f"mode: {mode}")
    print(f"files: {len(dataset.measurements)}")
    print(f"selected_points: {dataset.selected_points}")
    if not args.guess_only:
        print(f"objective: {result.objective_value:.6g}")
    print(f"output_dir: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
