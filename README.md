# SwinIceNet: Deep Learning-Based Error Correction of CMIP6 Sea Ice Projections

Enhanced ice-free Arctic persistence revealed by deep learning-based error correction of CMIP6 projections.

![Model Architecture](./figures/model_architecture.png)
<!-- 将你的模型架构图放在 ./figures/model_architecture.png -->

## Overview

SwinIceNet is a deep learning error correction method based on the Swin Transformer encoder–decoder architecture with integrated Residual Blocks. It systematically corrects sea ice concentration (SIC) errors across 12 selected CMIP6 models and projects Arctic sea ice area (SIA) evolution over 2025–2100 under the SSP2-4.5 scenario.

Evaluated on an independent test set (2020–2024), SwinIceNet outperforms a statistical correction method (SimBC) and three deep learning architectures (UNet, ConvLSTM, Ice-BCNet) across all models, demonstrating cross-model generalizability and seasonal-regional robustness.

## Key Findings

- The corrected projections project the first ice-free Arctic in **2039**
- From the mid-2040s onward, SIA declines faster than uncorrected CMIP6 projections
- Sustained multi-month ice-free states emerge **2–3 years earlier** than uncorrected estimates

## Data

The preprocessed data used in this study are available on Baidu Netdisk:

- Link: https://pan.baidu.com/s/1KFBRTB-K8FfOxIUdN98wkA?pwd=6666
- Password: `6666`

Download and place the data files into the corresponding directories (`observation/` and `inter_data/`).

Raw data sources:
- CMIP6 simulations: [ESGF](https://esgf-node.llnl.gov/search/cmip6/) (variable: `siconc`, frequency: monthly, experiments: historical & SSP2-4.5)
- OSI SAF SIC: [OSI-450-a](https://osi-saf.eumetsat.int/products/osi-450-a) / [OSI-430-a](https://osi-saf.eumetsat.int/products/osi-430-a)
- NSIDC NASA Team: [NSIDC-0051](https://nsidc.org/data/NSIDC-0051)
- NSIDC Bootstrap: [NSIDC-0079](https://nsidc.org/data/NSIDC-0079)

## Requirements

Using conda (recommended):
```bash
conda env create -f environment.yml
conda activate your_env_name
```

## Usage

Train and evaluate SwinIceNet on a specific CMIP6 model:
```bash
python main.py \
  --model SwinIceNet \
  --seq_len 24 \
  --batch_size 4 \
  --learning_rate 0.0005 \
  --train_epochs 200 \
  --root_path_correction ./inter_data/CanESM5/ \
  --root_path_pre ./inter_data/CanESM5/ \
  --checkpoints ../Experiment/SwinIceNet_CanESM5
```

Available models: `SwinIceNet`, `SwinIceNet_noRes`, `UNet`, `ConvLSTM`, `Ice_BCNet`

Recommended input sequence lengths:

| Model      | seq_len |
|------------|---------|
| SwinIceNet | 24      |
| UNet       | 18      |
| Ice-BCNet  | 18      |
| ConvLSTM   | 12      |

## Acknowledgments
This work is supported by the National Natural Science Foundation of China (No. 42130402 and No. 42376231), National Key Research and Development Program of China (No. 2019YFA0607001), and Natural Science Foundation of Shanghai (No. 22ZR1427400).

## License
This project is for academic research purposes.