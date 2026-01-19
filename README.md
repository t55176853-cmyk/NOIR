# NOIR: Neural Operator Independence Regularization

Official implementation of "Neural Operator Independence Regularization" 

## 🗂️ Repository Structure

```
NOIR/
├── src/                          # Core implementation
│   ├── fcn.py                   # Fully Connected Network
│   ├── deeponet.py              # DeepONet architecture
│   ├── noir.py                  # NOIR variants (Orthogonal DeepONet & FNO)
│   ├── fno.py                   # Fourier Neural Operator
│   ├── wno.py                   # Wavelet Neural Operator
│   ├── nomad.py                 # NOMAD architecture
│   ├── losses.py                # Loss functions including ICA loss
│   ├── utils.py                 # Utility functions
│   └── noise_generators.py     # Structured noise generation
│
├── experiments/
│   ├── naca/                    # NACA airfoil experiments
│   │   ├── config.yaml
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── utils_naca.py
│   │   └── visualize.py
│   │
│   ├── darcy/                   # Darcy flow experiments
│   │   ├── config.yaml
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── utils_darcy.py
│   │   └── visualize.py
│   │
│   └── burgers/                 # Burgers equation experiments
│       ├── config.yaml
│       ├── train.py
│       ├── evaluate.py
│       └── visualize.py
│
├── notebooks/                    # Jupyter notebooks for exploration
│   └── quick_demo.ipynb
│
├── results/                      # Output directory (auto-created)
│   ├── models/                  # Trained models
│   ├── logs/                    # Training logs
│   └── figures/                 # Generated figures
│
├── requirements.txt
└── README.md
```

## 🔧 Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (for GPU support)
- PyTorch 1.9+

### Setup

1. Clone the repository:
```bash
git clone https://github.com/cmykimcl/NOIR.git
cd NOIR
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📊 Datasets

### Download Links
- **NACA Airfoil**: [Download](https://csciitd-my.sharepoint.com/personal/aiz228171_iitd_ac_in/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Faiz228171%5Fiitd%5Fac%5Fin%2FDocuments%2Fdata%5Fsp2gno%2Fnaca&ga=1)
- **Darcy Flow**: [Download](https://csciitd-my.sharepoint.com/personal/aiz228171_iitd_ac_in/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Faiz228171%5Fiitd%5Fac%5Fin%2FDocuments%2Fdata%5Fsp2gno%2Fdarcy%2FDarcy%5F421&ga=1) 
- **Burgers Equation**: [Download](https://drive.google.com/drive/folders/1zaFl5s1E0rnmVThcwItzsL7rRnOrFQ8_?usp=sharing)

### Dataset Preparation
1. Download the datasets from the links above
2. Place them in the appropriate directories as specified in config files
3. Update the `data_path` in each experiment's `config.yaml`

## 🚀 Running Experiments

### Training Models

For each experiment (naca/darcy/burgers):

```bash
cd experiments/[experiment_name]
python train.py --config config.yaml
```

This will train all model variants with multiple seeds as specified in the configuration.

### Evaluating Noise Robustness

After training, evaluate models under various noise conditions:

```bash
python evaluate.py --config config.yaml
```

### Generating Figures

Create publication-ready figures and tables:

```bash
python visualize.py --config config.yaml
```

### Example: Complete Pipeline for NACA

```bash
cd experiments/naca

# Train all models (DeepONet, NOMAD, FNO, WNO, and NOIR variants)
python train.py

# Evaluate noise robustness
python evaluate.py

# Generate figures
python visualize.py
```

## 📝 Configuration

Each experiment uses a YAML configuration file with the following structure:

```yaml
data:
  data_path: /path/to/data
  ntrain: 1000
  ntest: 200
  batch_size: 32

models:
  types_don: ['default', 'nomad', 'ortho_ica']
  types_fno: ['fourier', 'fourier_ortho']

hyperparameters:
  width_don: 128
  width_fno: 64
  modes: 12
  ica_dim: 256

training:
  seeds: [0, 1, 42]
  epochs: 500
  learning_rate: 1e-3
  gamma: 0.001  # orthogonality weight

noise_testing:
  types: ['partial_random', 'harmonic_spatial']
  levels: [0.0, 0.1, 0.5, 1.0]
```

## 📊 Notebooks

Interactive Jupyter notebooks are provided for:
- Data exploration and visualization
- Model architecture inspection
- Noise generation demonstration
- Result analysis and plotting


## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Thanks to the authors of DeepONet, FNO, and NOMAD for their foundational work
- Darcy and Airfoil Datasets provided by
```cite
@article{SARKAR2025117659,
title = {Spatio-spectral graph neural operator for solving computational mechanics problems on irregular domain and unstructured grid},
journal = {Computer Methods in Applied Mechanics and Engineering},
volume = {435},
pages = {117659},
year = {2025},
issn = {0045-7825},
doi = {https://doi.org/10.1016/j.cma.2024.117659},
url = {https://www.sciencedirect.com/science/article/pii/S0045782524009137},
author = {Subhankar Sarkar and Souvik Chakraborty},
keywords = {Operator learning, Graph neural network, Spectral graph neural network, Neural operator, Computational mechanics},
abstract = {Scientific machine learning has seen significant progress with the emergence of operator learning. However, existing methods encounter difficulties when applied to problems on unstructured grids and irregular domains. Spatial graph neural networks utilize local convolution in a neighborhood to potentially address these challenges, yet they often suffer from issues such as over-smoothing and over-squashing in deep architectures. Conversely, spectral graph neural networks leverage global convolution to capture extensive features and long-range dependencies in domain graphs, albeit at a high computational cost due to Eigenvalue decomposition. In this paper, we introduce a novel approach, referred to as Spatio-Spectral Graph Neural Operator (Sp2GNO) that integrates spatial and spectral GNNs effectively. This framework mitigates the limitations of individual methods and enables the learning of solution operators across arbitrary geometries, thus catering to a wide range of real-world problems. Sp2GNO demonstrates exceptional performance in solving both time-dependent and time-independent partial differential equations on regular and irregular domains. Our approach is validated through comprehensive benchmarks and practical applications drawn from computational mechanics and scientific computing literature.}
}
```
