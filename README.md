<div align="center">

# 🪐 MARS

### Mamba-Augmented Residual Structures for Multivariate Time Series Anomaly Detection

**Accepted to AAAI 2027 · Main Technical Track**

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-6C63FF.svg)](https://aaai.org/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<p align="center">
  Zhihao Pei<sup>1</sup>, Guiling Li<sup>1*</sup>, Senzhang Wang<sup>2</sup>, Linquan Yang<sup>1</sup><br>
  <sup>1</sup>China University of Geosciences (Wuhan) &nbsp;&nbsp; <sup>2</sup>Central South University
</p>

[📄 Paper (Coming Soon)](#) · [Overview](#overview) · [Installation](#installation) · [Quick Start](#quick-start) · [Data Preparation](#data-preparation) · [Repository Structure](#repository-structure) · [Acknowledgements](#acknowledgements)

</div>

---

## 🔥 News

- **[2026.12]** 🎉 Our paper **MARS** has been accepted to the **AAAI 2027 Main Technical Track**!
- **[2026.12]** 🚀 The official codebase is now publicly released.

## Overview

**MARS** is the official implementation accompanying **“MARS: Mamba-Augmented Residual Structures for Multivariate Time Series Anomaly Detection,”** accepted to the **AAAI 2027 Main Technical Track**.

This repository provides the model implementation, configuration files, and scripts for running the multivariate time series anomaly detection evaluation pipeline.

> **Naming note:** Some implementation files and directories retain the name `MASTER`. These paths refer to the MARS implementation; please use the commands below as written.

## Installation

### Requirements

| Component            | Requirement                                                             |
| :------------------- | :---------------------------------------------------------------------- |
| **Operating system** | Linux recommended; Windows users can use WSL2                           |
| **Python**           | 3.9 or later (the example below uses Python 3.9)                        |
| **Hardware**         | NVIDIA GPU with CUDA support (required for Mamba's custom CUDA kernels) |
| **Dependencies**     | Listed in `requirements.txt`                                            |

### Set up the environment

Clone the repository and open a terminal in its root directory. A dedicated Conda environment is recommended:

```bash
conda create -n mars_env python=3.9 -y
conda activate mars_env
pip install -r requirements.txt
```

Ensure that your CUDA environment is compatible with the installed PyTorch and Mamba dependencies. If installation fails, check the package error messages and CUDA configuration before running the evaluation.

## Data Preparation

Due to GitHub's file size limitations, the raw dataset directory (`dataset/anomaly_detect/data/`) is **not** bundled in this repository.

| Resource                                   | Availability                               |
| :----------------------------------------- | :----------------------------------------- |
| MARS implementation and evaluation scripts | Included                                   |
| Dataset metadata (`DETECT_META.csv`)       | Included                                   |
| Benchmark datasets                         | Not bundled (download links coming soon)   |
| Pre-trained checkpoints                    | Coming soon                                |

To run the evaluation pipeline, please create the `dataset/anomaly_detect/data/` directory locally and place the prepared benchmark datasets inside it following the format expected by the data loader. Relevant files for dataset configuration and loading:

- `dataset/anomaly_detect/DETECT_META.csv` — dataset metadata
- `ts_benchmark/data/dataset.py` — data preprocessing and loading
- `config/unfixed_detect_score_multi_config.json` — evaluation configuration

## Quick Start

After placing the datasets under `dataset/anomaly_detect/data/`, run the provided evaluation script **from the repository root** (`MARS/`):

```bash
bash scripts/multivariate/score/MASTER.sh
```

Before running, you can inspect or adjust the dataset paths and runtime settings in:

- `scripts/multivariate/score/MASTER.sh`
- `config/unfixed_detect_score_multi_config.json`

> Invoking the script with `bash` does not require adding executable permissions.

## Repository Structure

| Path                                                      | Purpose                                                          |
| :-------------------------------------------------------- | :--------------------------------------------------------------- |
| `config/unfixed_detect_score_multi_config.json`           | Evaluation configuration                                         |
| `dataset/anomaly_detect/DETECT_META.csv`                  | Dataset metadata                                                 |
| `scripts/run_benchmark.py`                                | Benchmark entry point                                            |
| `scripts/multivariate/score/MASTER.sh`                    | MARS execution script                                            |
| `ts_benchmark/pipeline.py`                                | Benchmark pipeline                                               |
| `ts_benchmark/recording.py`                               | Run recording                                                    |
| `ts_benchmark/baselines/self_impl/MASTER/MASTER.py`       | MARS benchmark integration                                       |
| `ts_benchmark/baselines/self_impl/MASTER/MASTER_model.py` | Model implementation                                             |
| `ts_benchmark/data/`                                      | Data preprocessing and loading                                   |
| `ts_benchmark/evaluation/`                                | Evaluation logic, metrics, and strategies                        |
| `ts_benchmark/models/`                                    | Model loading                                                    |
| `ts_benchmark/report/`                                    | Result export                                                    |
| `ts_benchmark/utils/`                                     | Shared utilities and parallel execution support                  |
| `requirements.txt`                                        | Python dependencies                                              |

## Acknowledgements

Our evaluation framework and a substantial portion of the codebase (`ts_benchmark`) are built upon the official implementation of **CATCH** (*Channel-Aware Multivariate Time Series Anomaly Detection via Frequency Patching*, ICLR). We sincerely thank the authors of CATCH for open-sourcing their excellent benchmark framework and code.

<!-- ## Citation

If you find this work or codebase useful in your research, please consider citing our paper and giving this repo a ⭐:

```bibtex
@inproceedings{pei2027mars,
  title     = {MARS: Mamba-Augmented Residual Structures for Multivariate Time Series Anomaly Detection},
  author    = {Pei, Zhihao and Li, Guiling and Wang, Senzhang and Yang, Linquan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
``` -->

## Questions and Contact

For implementation questions or reproducibility issues, please open a GitHub issue in this repository (including the command you ran, configuration, environment details, and full error message), or contact us at `zhihaopei@cug.edu.cn`.

---

<div align="center">
Thank you for your interest in MARS.
</div>
