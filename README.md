# A Physics-Informed Neural Network for Gate Leakage Across Equivalent-Oxide-Thickness Scaling

**Author:** Aaryan Sah  
**Application ID:** 2306528  
**Course:** Next Generation Computing — End Term Idea Paper  
**Institution:** ATLAS SkillTech University, Mumbai, India  
**Repository:** https://github.com/aaryansah7/Gate-Leakage-PINN-

## 1. Project Overview

This experiment investigates whether a physics-informed neural network (PINN) improves gate-leakage prediction at oxide thicknesses below the training range compared with an otherwise identical data-only multilayer perceptron (MLP).

The dataset is generated using a Fowler–Nordheim-style analytical current-density model with Gaussian noise in natural-log current space. Physical oxide thickness is used as a simplified scaling proxy, not as a full multilayer equivalent-oxide-thickness (EOT) model.

The PINN uses automatic differentiation to penalise deviations from the analytical inverse-field derivative. The residual includes the field-prefactor contribution, `2E`, and is normalised by the analytical tunnelling parameter `B`. The baseline uses only mean squared prediction error.

## 2. Repository Files

| File | Purpose |
|---|---|
| `Gate_Leakage_PINN_Experiment.ipynb` | Complete data generation, model training, evaluation, runtime measurement and plotting workflow |
| `README.md` | Setup and reproduction instructions |
| `gate_leakage_all_runs.csv` | Recorded metrics for all 18 experimental runs |
| `gate_leakage_results_summary.csv` | Mean and sample standard deviation by physics-loss weight |
| `Synthetic Gate Leakage Dataset.png` | Dataset and thickness split plot |
| `figure1_extrapolation_error.png` | Test RMSE versus physics-loss weight |
| `figure2_B_recovery.png` | Slope-implied tunnelling parameter error versus physics-loss weight |

The CSVs and PNGs are reference outputs. The notebook generates its own synthetic dataset and does not require external input files.

## 3. Environment

The experiment was executed locally using a CPU-only Python environment. The following software versions and hardware specifications were recorded by the author.

### 3.1 Software Environment

| Component | Version |
|---|---|
| Python | 3.11.4 (Anaconda, 64-bit) |
| NumPy | 1.26.4 |
| pandas | 3.0.5 |
| Matplotlib | 3.11.2 |
| PyTorch | 2.5.1+cpu |
| scikit-learn | 1.4.2 |
| Operating system | Windows 11 (Build 22631) |

### 3.2 Hardware and Execution Environment

| Component | Specification |
|---|---|
| Processor | 12th Gen Intel Core i7-12650H |
| Physical CPU cores | 10 |
| RAM | 16 GB (15.68 GiB reported) |
| Execution device | CPU |
| CUDA availability | False |
| Total experimental runs | 18 |
| Epochs per run | 500 |
| Total training epochs | 9,000 |
| Measured wall-clock runtime | 89.90 seconds (1.50 minutes) |

The wall-clock runtime was measured using Python's `time.perf_counter()` by restarting the Jupyter kernel and executing the complete notebook sequentially. Timing cells were placed at the beginning and end of the notebook.

A GPU is not required to reproduce this experiment. A clean Python 3.11 environment is recommended to avoid the unrelated package conflicts visible in the original Anaconda installation log.

Runtime may vary depending on hardware, software configuration and system workload.

The accompanying one-page reproducibility sheet documents the execution environment and measured runtime.

## 4. Installation and Execution

### 4.1 Clone the Repository

Open a terminal and execute:

```bash
git clone https://github.com/aaryansah7/Gate-Leakage-PINN-.git
cd Gate-Leakage-PINN-
```

Alternatively, download the repository as a ZIP file from GitHub and extract its contents.

### 4.2 Create a Virtual Environment

With Python 3.11 installed, create an isolated environment:

```bash
python -m venv .venv
```

Activate the environment on Windows (Command Prompt):

```bat
.venv\Scripts\activate.bat
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 4.3 Install Dependencies

Install the recorded dependencies and notebook tools:

```bash
python -m pip install --upgrade pip
python -m pip install numpy==1.26.4 pandas==3.0.5 matplotlib==3.11.2 scikit-learn==1.4.2 jupyter nbconvert ipykernel
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m ipykernel install --user --name gate-leakage-pinn --display-name "Python (Gate Leakage PINN)"
```

The CPU wheel command is intended for supported Windows and Linux platforms. On macOS, install `torch==2.5.1` from the default package index if necessary.

The notebook explicitly selects CPU execution.

### 4.4 Execute the Jupyter Notebook

Launch the notebook:

```bash
jupyter notebook Gate_Leakage_PINN_Experiment.ipynb
```

Select the `Python (Gate Leakage PINN)` kernel.

The package installation cell installs unpinned packages and can be skipped if the dependencies have already been installed using the commands above.

Restart the kernel and execute the notebook cells sequentially from beginning to end, including the initial and final timing cells. For strict dependency version control, skip the unpinned package installation cell.

Do not change the random seeds, sample ranges, network architecture, training epochs or physics-loss weights when reproducing the reported experiment.

### 4.5 Command-Line Execution

For automated execution of the complete notebook, including its package installation cell, use:

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=gate-leakage-pinn --ExecutePreprocessor.timeout=-1 --output Gate_Leakage_PINN_Executed.ipynb Gate_Leakage_PINN_Experiment.ipynb
```

This creates a separate executed notebook and regenerates the saved CSV files and results plots in the working directory.

For strict dependency version control, use the interactive execution method described above and skip the unpinned package installation cell.

The notebook has been executed locally by the author. The clean-environment installation and command-line execution instructions have not been independently tested end to end.

### 4.6 Runtime Measurement

The notebook includes the following timing mechanism.

At the beginning of the notebook:

```python
import time
start_time = time.perf_counter()
```

At the end of the notebook:

```python
elapsed = time.perf_counter() - start_time

print(f"Total runtime: {elapsed:.2f} seconds")
print(f"Total runtime: {elapsed / 60:.2f} minutes")
```

Recorded execution output:

```text
Total runtime: 89.90 seconds
Total runtime: 1.50 minutes
```

This runtime corresponds to the author's local execution environment and is provided as a reference rather than a guaranteed runtime on other systems.

## 5. Experimental Configuration

| Setting | Value |
|---|---|
| Dataset size | 6,000 synthetic samples |
| Dataset generation seed | 42 |
| Physical oxide thickness | 1.5–4.0 nm |
| Applied voltage | 0.7–1.5 V |
| Barrier height | 1.2–2.0 eV |
| Effective electron mass | 0.5 times electron rest mass |
| Synthetic prefactor | 1e-6 A/V² |
| Log-space noise standard deviation | 0.05 |
| Training split | Thickness >= 2.0 nm; 4,770 samples |
| Testing split | Thickness < 2.0 nm; 1,230 samples |
| Input features | Inverse electric field / 1e-9, voltage / 1.5, barrier height / 2.0 |
| Network architecture | 3–64–64–32–1 |
| Hidden activation function | Tanh |
| Output activation | Linear |
| Trainable parameters | 6,529 |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Training strategy | Full batch |
| Numerical precision | float32 |
| Epochs per run | 500 |
| Gradient clipping | Maximum norm 10 |
| Physics-loss weights | 0, 0.0001, 0.001, 0.01, 0.1, 1.0 |
| Training seeds | 17, 42, 123 |
| Total experimental runs | 18 |

The data-only baseline corresponds to a physics-loss weight of zero. Positive physics-loss weights introduce a soft derivative-based physical penalty into the training objective.

The test targets are noisy log-current values.

B recovery is evaluated as the mean absolute relative error of the slope-implied B against the known analytical B, rather than as estimation of a separately learned global parameter.

## 6. Reproducing Figures and Tables

Run the notebook as described in Section 4. Cell references below use the notebook's visible Markdown headings.

| Paper Item | Notebook Section / Reproduction Action |
|---|---|
| Fig. 1 — Methodology diagram | Static explanatory schematic in the paper; not an experimental plot or notebook-generated output |
| Fig. 2 — Synthetic dataset | `Visualise the generated data`; run the scatter-plot cell with the export command below |
| Fig. 3 — Extrapolation RMSE | `Generate the headline figure`; automatically saves `figure1_extrapolation_error.png` at 300 dpi |
| Fig. 4 — B recovery error | `Plot physical constant recovery`; automatically saves `figure2_B_recovery.png` at 300 dpi |
| Results table | `Final metrics` / `Calculate mean and standard deviation`; automatically saves both CSV files |

### 6.1 Synthetic Dataset Visualisation

The original dataset plotting cell displays its figure without saving it.

To export the figure, insert the following line immediately before `plt.show()` in the cell under `Visualise the generated data`, then execute that cell:

```python
plt.savefig("Synthetic Gate Leakage Dataset.png", dpi=300)
```

### 6.2 Extrapolation Error Figure

Execute the notebook section titled `Generate the headline figure`.

Output file:

```text
figure1_extrapolation_error.png
```

This figure shows the mean test RMSE against the physics-loss weight, with error bars representing one sample standard deviation across the three training seeds.

### 6.3 Physical Parameter Recovery Figure

Execute the notebook section titled `Plot physical constant recovery`.

Output file:

```text
figure2_B_recovery.png
```

This figure shows the mean absolute relative error of the slope-implied tunnelling parameter B against the physics-loss weight.

The error bars represent one sample standard deviation across the three training seeds.

### 6.4 Numerical Results

Execute the notebook sections titled `Final metrics` and `Calculate mean and standard deviation`.

The following files are generated:

```text
gate_leakage_all_runs.csv
gate_leakage_results_summary.csv
```

The first file contains the individual experimental results for all 18 runs. The second contains the aggregated mean and sample standard deviation for each physics-loss weight.

The methodology diagram is a static explanatory schematic contained in the accompanying research paper and is not generated by the experimental notebook.

## 7. Expected Results

Reference values from the supplied summary CSV, reported as mean ± sample standard deviation:

| Physics-Loss Weight | Test RMSE | B Recovery Error (%) |
|---:|---:|---:|
| 0 | 0.804307 ± 0.110133 | 22.368145 ± 0.783564 |
| 0.0001 | 0.804303 ± 0.110133 | 22.368123 ± 0.783706 |
| 0.001 | 0.804266 ± 0.110115 | 22.367750 ± 0.783769 |
| 0.01 | 0.803954 ± 0.110078 | 22.357911 ± 0.782619 |
| 0.1 | 0.800864 ± 0.109495 | 22.260511 ± 0.766839 |
| 1.0 | 0.772624 ± 0.104253 | 21.373010 ± 0.634416 |

### 7.1 Baseline versus Best Tested PINN

| Evaluation Metric | Data-Only Baseline | PINN (Weight = 1.0) |
|---|---:|---:|
| Mean test RMSE | 0.804307 | 0.772624 |
| Mean B recovery error (%) | 22.368145 | 21.373010 |

### 7.2 Key Observations

- The best tested physics-loss weight is 1.0.
- Mean test RMSE decreases by approximately 3.94% relative to the data-only baseline.
- Mean B recovery error decreases by approximately 0.995 percentage points.
- RMSE improves across all three matched training seeds.
- The observed improvements are modest rather than substantial.
- The model retains measurable prediction and physical parameter recovery errors.
- The best tested physics-loss weight should not be interpreted as a globally optimal value.

Small numerical differences may occur across hardware platforms and software builds. Exact bitwise reproducibility is not guaranteed.

Compare the regenerated CSV files against the reference outputs included in this repository.

## 8. Scope and Limitations

The results concern a controlled synthetic thickness-holdout experiment rather than validation against real semiconductor devices.

The principal limitations are:

- Synthetic rather than experimentally measured semiconductor data.
- Simplified physical oxide thickness used as an EOT scaling proxy.
- Approximately 73.82% of test samples lie within the training electric-field range.
- The same analytical relationship supplies both the synthetic data generator and the physics penalty.
- No independent validation set is used for selecting the physics-loss weight.
- Only three training seeds are evaluated.
- The physics-loss weight search is restricted to six values.
- The best tested weight lies at the upper end of the evaluated sweep.
- No real-device measurements or TCAD simulations are used for independent validation.

The experiment therefore demonstrates a modest improvement under the specified synthetic experimental conditions. It does not establish universal improvements in semiconductor gate leakage prediction or unrestricted electric-field extrapolation.

The accompanying research paper discusses these limitations in further detail.

## 9. Reproducibility and Academic Integrity

The numerical results, CSV files and experimental visualisations were obtained by executing the experimental Jupyter notebook.

The author performed the experimental runs, reviewed the outputs and measured the wall-clock runtime using the local hardware and software environment documented in this README.

AI assistance was used for conceptual understanding, implementation support, debugging, research paper drafting, mathematical feedback, formatting and documentation. Section III of the research paper was independently drafted by the author and subsequently reviewed with AI-assisted mathematical feedback.

A separate AI-use declaration accompanies the academic submission.
