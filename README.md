# A Physics-Informed Neural Network for Gate Leakage Across Equivalent-Oxide-Thickness Scaling

**Author:** Aaryan Sah  
**Application ID:** 2306528  
**Course:** Next Generation Computing Systems — End Term Idea Paper  
**Institution:** ATLAS SkillTech University, Mumbai, India

## 1. Project overview

This experiment investigates whether a physics-informed neural network (PINN) improves gate-leakage prediction at oxide thicknesses below the training range compared with an otherwise identical data-only multilayer perceptron (MLP). The dataset is generated using a Fowler–Nordheim-style analytical current-density model with Gaussian noise in natural-log current space. Physical oxide thickness is used as a simplified scaling proxy, not as a full multilayer EOT model.

The PINN uses automatic differentiation to penalise deviations from the analytical inverse-field derivative. The residual includes the field-prefactor contribution, `2E`, and is normalised by the analytical tunnelling parameter `B`. The baseline uses only mean squared prediction error.

## 2. Files

| File | Purpose |
|---|---|
| `Gate_Leakage_PINN_Experiment.ipynb` | Complete data generation, model training, evaluation and plotting workflow |
| `README.md` | Setup and reproduction instructions |
| `gate_leakage_all_runs.csv` | Recorded metrics for all 18 runs |
| `gate_leakage_results_summary.csv` | Mean and sample standard deviation by physics-loss weight |
| `Synthetic Gate Leakage Dataset.png` | Dataset and thickness split plot |
| `figure1_extrapolation_error.png` | Test RMSE versus physics-loss weight |
| `figure2_B_recovery.png` | Slope-implied tunnelling parameter error versus physics-loss weight |

The CSVs and PNGs are reference outputs; the notebook generates its own synthetic data and does not require external input files.

## 3. Environment

Versions recorded in the notebook's metadata and successful import cell:

| Component | Version |
|---|---|
| Python | 3.11.4 (notebook metadata) |
| NumPy | 1.26.4 |
| pandas | 3.0.5 |
| Matplotlib | 3.11.2 |
| PyTorch | 2.5.1+cpu |
| scikit-learn | 1.4.2 |
| Device | CPU; CUDA unavailable in recorded run |

A GPU is not required. Use a clean Python 3.11 environment to avoid the unrelated package conflicts visible in the original Anaconda installation log. Exact CPU model, RAM and wall-clock runtime were not recorded in the notebook; these should be measured or confirmed by the author for the accompanying reproducibility sheet.

## 4. Installation and execution

Open a terminal in the extracted submission folder. With Python 3.11 installed, create an isolated environment:

```bash
python -m venv .venv
```

Activate it on Windows (Command Prompt):

```bat
.venv\Scripts\activate.bat
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the recorded dependencies and notebook tools:

```bash
python -m pip install --upgrade pip
python -m pip install numpy==1.26.4 pandas==3.0.5 matplotlib==3.11.2 scikit-learn==1.4.2 jupyter nbconvert ipykernel
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m ipykernel install --user --name gate-leakage-pinn --display-name "Python (Gate Leakage PINN)"
```

The CPU wheel command is intended for supported Windows/Linux platforms; on macOS install `torch==2.5.1` from the default package index if necessary. The notebook explicitly selects CPU.

Launch the notebook:

```bash
jupyter notebook Gate_Leakage_PINN_Experiment.ipynb
```

Select the `Python (Gate Leakage PINN)` kernel. The first cell installs unpinned packages; it can be skipped because the dependencies have already been installed above. Run the remaining cells sequentially, from the import/version check through the final plot. Do not change seeds, sample ranges, epochs or loss weights when reproducing the reported experiment.

For a command-line run of the original notebook (including its initial installation cell):

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=gate-leakage-pinn --ExecutePreprocessor.timeout=-1 --output Gate_Leakage_PINN_Executed.ipynb Gate_Leakage_PINN_Experiment.ipynb
```

This writes a separate executed notebook and regenerates the saved CSVs and results plots in the working directory. For strict version control, use the interactive route above and skip the unpinned installation cell. The commands are derived from the notebook and have not been independently executed end to end in this documentation pass.

## 5. Experimental configuration

| Setting | Value |
|---|---|
| Dataset size | 6,000 synthetic samples |
| Dataset seed | 42 |
| Thickness | 1.5–4.0 nm |
| Voltage | 0.7–1.5 V |
| Barrier height | 1.2–2.0 eV |
| Effective electron mass | 0.5 times electron rest mass |
| Synthetic prefactor | 1e-6 A/V² |
| Log-space noise standard deviation | 0.05 |
| Training split | Thickness >= 2.0 nm; 4,770 samples |
| Test split | Thickness < 2.0 nm; 1,230 samples |
| Input features | Inverse electric field / 1e-9, voltage / 1.5, barrier height / 2.0 |
| Architecture | 3–64–64–32–1; Tanh hidden activations, linear output |
| Optimiser | Adam, learning rate 0.001 |
| Training | Full batch, 500 epochs per run, float32 |
| Gradient clipping | Maximum norm 10 |
| Physics-loss weights | 0, 0.0001, 0.001, 0.01, 0.1, 1.0 |
| Training seeds | 17, 42, 123 |
| Total runs | 18 |

The test targets are noisy log-current values. B recovery is evaluated as the mean absolute relative error of the slope-implied B against the known analytical B, not as estimation of a separately learned global parameter.

## 6. Reproducing figures and tables

Run the notebook as described in Section 4. Cell references below use the notebook's visible Markdown headings.

| Paper item | Notebook section / reproduction action |
|---|---|
| Fig. 1 — Methodology diagram | Static explanatory schematic in the paper; not an experimental plot or a notebook-generated output |
| Fig. 2 — Synthetic dataset | `Visualise the generated data`; run the scatter-plot cell with the export command below |
| Fig. 3 — Extrapolation RMSE | `Generate the headline figure`; automatically saves `figure1_extrapolation_error.png` at 300 dpi |
| Fig. 4 — B recovery error | `Plot physical constant recovery`; automatically saves `figure2_B_recovery.png` at 300 dpi |
| Results table | `Final metrics` / `Calculate mean and standard deviation`; automatically saves both CSVs |

The original dataset plotting cell displays its figure without saving it. To export it, insert the following line immediately before `plt.show()` in the cell under `Visualise the generated data`, then run that cell:

```python
plt.savefig("Synthetic Gate Leakage Dataset.png", dpi=300)
```

The two result plots use error bars of plus/minus one sample standard deviation across the three seeds. The methodology diagram is not generated by the experiment; the paper itself contains the schematic.

## 7. Expected results

Reference values from the supplied summary CSV (mean ± sample standard deviation):

| Physics weight | Test RMSE | B error (%) |
|---:|---:|---:|
| 0 | 0.804307 ± 0.110133 | 22.368145 ± 0.783564 |
| 0.0001 | 0.804303 ± 0.110133 | 22.368123 ± 0.783706 |
| 0.001 | 0.804266 ± 0.110115 | 22.367750 ± 0.783769 |
| 0.01 | 0.803954 ± 0.110078 | 22.357911 ± 0.782619 |
| 0.1 | 0.800864 ± 0.109495 | 22.260511 ± 0.766839 |
| 1.0 | 0.772624 ± 0.104253 | 21.373010 ± 0.634416 |

The best tested weight (1.0) reduces mean test RMSE by approximately 3.94% relative to the baseline. Mean B error decreases by approximately 0.995 percentage points. Small numerical differences may occur across hardware and software builds; exact bitwise reproducibility is not guaranteed. Compare the regenerated CSVs with the supplied reference outputs.

## 8. Scope and limitations

The results concern a synthetic thickness-holdout experiment, not real-device validation. Approximately 73.82% of test samples lie within the training electric-field range. The same analytical relationship supplies the data generator and physics penalty. No independent validation set is used for choosing the physics weight, and only three training seeds are evaluated. The best tested weight lies at the upper end of the sweep; a globally optimal weight has not been established.

The accompanying paper discusses these limitations. The separate reproducibility sheet and AI-use declaration should report the actual execution environment, measured runtime and assistance used.
