# Density Matrix Reconstruction (Track 1: Classical Shadows)

## Project Overview
This project implements a Transformer-based neural network to reconstruct quantum density matrices from Classical Shadow measurements. The model enforces physical constraints (Hermiticity, PSD, Unit Trace) via a Cholesky factorization approach.

## Structure
- `/src`: Core source code (`data_gen.py`, `model.py`, `train.py`, `evaluate.py`).
- `/outputs`: Saved model weights (`model.pt`).
- `/docs`: Detailed documentation.
    - [Model Working](docs/model_working.md)
    - [Replication Guide](docs/replication_guide.md)

## AI Attribution
See [AI_USAGE.md](AI_USAGE.md) for details on AI tools used.

## Final Report Metrics
| Metric | Result | Description |
| :--- | :--- | :--- |
| **Mean Fidelity** | **0.9709** | High fidelity reconstruction indicating accurate quantum state tomography. |
| **Mean Trace Distance** | **0.1315** | Low trace distance confirms the predicted state is close to the true state. |
| **Inference Latency** | **4.79 ms** | Average time to reconstruct a density matrix from measurement data. |

## Usage
1. **Install Dependencies**: `pip install torch numpy scipy`
2. **Train**: `python src/train.py`
3. **Evaluate**: `python src/evaluate.py`
