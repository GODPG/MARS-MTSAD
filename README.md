<div align="center">
  <img src="docs/MARS_logo.png" width="95" />
  <h1>MARS: Mamba-Augmented Residual Structures for Multivariate Time Series Anomaly Detection</h1>
</div>

**This code is the official PyTorch implementation of our AAAI'27 paper: Lost in the Deep? Rescuing Spatio-Temporal Anomalies with Mamba Residuals.**

[![AAAI](https://img.shields.io/badge/AAAI'27-MARS-orange)](https://aaai.org/) [![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-blue)](https://pytorch.org/) ![Stars](https://img.shields.io/github/stars/GODPG/MARS-MTSAD)

If you find this project helpful, please don't forget to give it a ⭐ Star to show your support. Thank you!

🚩 **News (2026.12)** MARS has been accepted by AAAI 2027 (Main Technical Track).

## Introduction

**MARS** is a multivariate time series anomaly detection framework based on Mamba-Augmented Residual Structures.

<div align="center">
    <img src="docs/overview.png" alt="MARS Overview" width="95%" />
</div>

## Quickstart

### Installation

Given a Python environment (**note**: Linux or Windows WSL2 with NVIDIA GPU / CUDA support is required for Mamba's custom CUDA kernels; Python `>= 3.9` is recommended), install the dependencies with:

```shell
conda create -n mars_env python=3.9 -y
conda activate mars_env
pip install -r requirements.txt
```

### Data preparation

Due to GitHub's file size limitations, the raw datasets are not bundled in this repository. Please prepare the benchmark datasets (following the format of `DETECT_META.csv` and [TAB](https://github.com/decisionintelligence/TAB)) and place them under `./dataset/anomaly_detect/data/`. _(Direct download links will be updated soon.)_

### Train and evaluate model

- To see the model implementation of MARS, click [here](./ts_benchmark/baselines/self_impl/MASTER/MASTER_model.py) _(note: internal implementation files retain the directory/file name `MASTER`)_.
- Configuration and execution scripts are provided under `./config` and `./scripts/multivariate/score`. You can run the evaluation pipeline from the repository root with:

```shell
bash scripts/multivariate/score/MASTER.sh
```

## Datasets

We evaluate **MARS** on seven widely used multivariate time series anomaly detection benchmarks. Detailed statistics are summarized below:

| Dataset     | Source Domain     | Features | Anomaly Ratio (%) | Avg Total Length | Avg Test Length | Brief Description                                                                                |
| :---------- | :---------------- | :------: | :---------------: | :--------------: | :-------------: | :----------------------------------------------------------------------------------------------- |
| **MSL**     | Spacecraft        |    55    |       5.88        |     132,046      |     73,729      | Telemetry logs and incident reports capturing the operational states of the Curiosity rover.     |
| **PSM**     | Server Machine    |    25    |       11.07       |     220,322      |     87,841      | Internal server metrics and health statuses aggregated from multiple eBay application nodes.     |
| **SWaT**    | Water Treatment   |    51    |       5.78        |     944,919      |     449,919     | Multimodal sensor data collected from a continuously operating physical water treatment testbed. |
| **SMD**     | Server Machine    |    38    |       2.08        |    1,416,825     |     708,420     | Comprehensive resource utilization logs gathered from 28 distributed computing clusters.         |
| **SMAP**    | Spacecraft        |    25    |       9.72        |     562,800      |     427,617     | Satellite telemetry data providing continuous operational metrics from the SMAP mission.         |
| **CalIt2**  | Visitor Flow Rate |    2     |       4.09        |      5,040       |      2,520      | Time series records tracking human foot traffic at building entrances over 15 days.              |
| **Genesis** | Machinery         |    18    |       0.31        |      16,220      |     12,616      | Sensor readings and control actuations derived from a cyber-physical production facility.        |

## Results

### Model Efficiency

MARS achieves the highest AUC-ROC with the fewest parameters compared to state-of-the-art baselines:

<div align="center">
    <img src="docs/parameters.png" alt="Model Efficiency Comparison" width="60%" />
</div>

### Full Experimental Results (All 6 Metrics)

Due to page limitations in the main paper, we provide the complete experimental results across all six evaluation metrics below. Click to collapse or expand:

<details open>
<summary><b>📊 Full Results (AUC-ROC, R-AUC-ROC, VUS-ROC, AUC-PR, R-AUC-PR, VUS-PR)</b></summary>

#### ROC-Based Metrics (AUC-ROC, R-AUC-ROC, VUS-ROC)

<div align="center">
    <img src="docs/Table1.png" alt="ROC-Based Metrics Results" width="100%" />
</div>

#### PR-Based Metrics (AUC-PR, R-AUC-PR, VUS-PR)

<div align="center">
    <img src="docs/Table2.png" alt="PR-Based Metrics Results" width="100%" />
</div>

</details>

## Acknowledgements

Our evaluation framework (`ts_benchmark`) is built upon [CATCH](https://github.com/decisionintelligence/CATCH) (ICLR 2025) and [TAB](https://github.com/decisionintelligence/TAB) (PVLDB 2025). We sincerely thank the authors for open-sourcing their excellent benchmark framework and codebase.

<!-- ## Citation

If you find this repo useful, please cite our paper:

```bibtex
@inproceedings{pei2027mars,
  title     = {{MARS}: Mamba-Augmented Residual Structures for Multivariate Time Series Anomaly Detection},
  author    = {Pei, Zhihao and Li, Guiling and Wang, Senzhang and Yang, Linquan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
``` -->

## Contact

If you have any questions or suggestions, feel free to contact:

- Zhihao Pei (`zhihaopei@cug.edu.cn`)

Or open an issue in this repository.
