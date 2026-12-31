## Environment

All experiments were conducted using the following software and hardware environment:

| Component | Version / Specification |
|---|---|
| Python | 3.8.20 |
| PyTorch | 2.3.1 |
| PyTorch Geometric | 2.4.0 |
| CUDA | 12.1 |
| RDKit | 2024.03.5 |
| NumPy | 1.24.3 |
| Scikit-learn | 1.3.2 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

### Training Configuration

- Optimizer: Adam
- Learning rate: 0.0002
- Batch size: 32
- Drug encoder dropout: 0.2
- Protein encoder dropout: 0.2
- Prediction head dropout: 0.3
- Random seeds: 42, 123, and 4221

### Additional Dependencies

The implementation also uses the following Python packages:

- pandas
- SciPy
- NetworkX
- tqdm
- lifelines (optional)

The experiments were performed using the software versions specified above. Additional dependency versions should be recorded in the environment configuration file.
