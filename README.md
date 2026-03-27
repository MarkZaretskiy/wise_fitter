# FitSCLC Python Port

This directory now contains a Python implementation of the FitSCLC workflow in the `fitsclc` package.

What is included:

- Analytical Murgatroyd/Gill fitting
- Drift-diffusion solver with `eGDM`, `cGDM`, `ET-GDM (lattice)`, and `ET-GDM (random)` mobility options
- Data loading from the original `.txt` files
- Smoothing and automatic fit-range selection
- CLI export of `jV`, slope, parameter, and `mu/gamma` outputs in the same style as the MATLAB tool

Run it with:

```bash
python3 -m fitsclc /path/to/data/*.txt --project my_fit --output-dir python-output
```

Guess-only mode:

```bash
python3 -m fitsclc /path/to/data/*.txt --guess-only --output-dir python-output
```

Drift-diffusion mode:

```bash
python3 -m fitsclc /path/to/data/*.txt \
  --fit-model drift_diffusion \
  --mobility-model egdm \
  --output-dir python-output
```

Reproduce Figure 2 from the paper:

```bash
python3 figure_2.py --output python-output/figure_2.png
```

Notes:

- `figure_2.py` reads the pristine TQ1 temperature series from `hole-only sample data.zip`.
- It saves the figure image to the path passed with `--output`.
- It also prints the fitted `Vbi`, `mu0`, and `gamma` values used in the plot.

Optional configuration:

- Use `--config-json config.json` to load a serialized `FitConfig` override.
- CLI flags such as `--fit-model`, `--mobility-model`, `--range-method`, `--project`, and `--current-unit` override the config file.

Main files:

- `fitsclc/workflow.py`: loading, smoothing, range selection, fitting, export
- `fitsclc/solver.py`: drift-diffusion solver
- `fitsclc/models.py`: analytical and mobility models
