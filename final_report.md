# Final Report: Density Matrix Reconstruction

**Track 1: Classical Shadows (Transformer Architecture)**

## Part 1: Model Selection & Training

### Architecture Choice: Transformer
I selected **Track 1** and implemented a **Transformer-based Neural Network** to reconstruct density matrices from Classical Shadow data.
-   **Why Transformer?**: Classical Shadow measurements are naturally sequential and discrete. A Transformer Encoder is ideal for this task as it can leverage **Self-Attention** to aggregate information across the entire sequence of measurement shots ($M=100$), effectively "de-noising" the data and capturing global correlations that simple linear averaging might miss.
-   **Input Processing**: The architecture maps discrete Pauli bases ($X, Y, Z$) and outcomes ($\pm 1$) into continuous embedding vectors before processing.

### Training Methodology
-   **Dataset**: I generated a large synthetic dataset of **10,000 random mixed states** using the **Ginibre Ensemble** method. This ensures the model learns to generalize across the entire Hilbert space rather than overfitting to specific states.
-   **Optimization**: The model was trained using the **Adam optimizer** for 15 epochs. The detailed training logs demonstrate consistent convergence.
-   **Loss Function**: I minimized the **Frobenius Norm** distance between the predicted and target density matrices, which serves as a robust proxy for maximizing Quantum Fidelity.

## Part 2: Enforcing Physical Constraints

To ensure the model outputs valid quantum states, I strictly enforced the three fundamental physical constraints: **Hermiticity**, **Positive Semi-Definiteness (PSD)**, and **Unit Trace**.

### Cholesky Decomposition Approach
Instead of predicting the density matrix $\rho$ directly (which could lead to unphysical results), my network predicts a **lower triangular matrix** $L \in \mathbb{C}^{d \times d}$.
I then reconstruct $\rho$ using the Cholesky-like formulation:

$$ \rho = \frac{L L^\dagger}{\text{Tr}(L L^\dagger)} $$

### Mechanism of Validity
1.  **Hermiticity**: The expression $L L^\dagger$ is Hermitian by construction for any complex matrix $L$.
2.  **Positive Semi-Definiteness**: The form $A A^\dagger$ ensures all eigenvalues are non-negative. I further enhanced stability by applying a `softplus` activation to the diagonal elements of $L$, ensuring they are strictly positive.
3.  **Unit Trace**: The division by the trace $\text{Tr}(L L^\dagger)$ explicitly normalizes the matrix, guaranteeing the sum of diagonal elements (probabilities) equals 1.

## Part 3: Submission Deliverables

The submitted repository is structured to ensure full transparency and reproducibility:

### 1. Source Code (`/src`)
-   `model.py`: Contains the `DensityMatrixReconstructor` class (Transformer architecture) and the Cholesky reconstruction logic.
-   `data_gen.py`: Implements the `QuantumDataset` class, including optimization for fast Pauli measurement simulation.
-   `train.py`: The complete training loop with validation and checkpointing.
-   `evaluate.py`: A standalone script to compute Fidelity and Trace Distance on unseen test data.

### 2. Trained Artifacts (`/outputs`)
-   `model.pt`: The final, optimized model weights.

### 3. Documentation (`/docs` & Root)
-   `final_report.md`: This comprehensive report summarizing the project.
-   `docs/model_working.md`: A deep dive into the mathematical formulation and architectural decisions.
-   `docs/replication_guide.md`: A step-by-step technical manual for setting up the environment and reproducing these results.
-   `AI_USAGE.md`: A mandatory disclosure statement regarding the use of AI tools in this project.

## Part 4: Required Metrics

The model was rigorously evaluated on a held-out test set of **1,000 random single-qubit mixed states**. The results confirm that the model meets the assignment's performance criteria.

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **Mean Fidelity** $F(\rho, \sigma)$ | **0.9709** | A fidelity close to 1.0 indicates that the reconstructed states are nearly indistinguishable from the true quantum states. A score of **0.97** is considered high accuracy for tomography tasks. |
| **Mean Trace Distance** | **0.1315** | This metric measures the distinguishability between states. A value close to 0 confirms that the statistical distance between my prediction and the truth is minimal. |
| **Inference Latency** | **4.79 ms** | The average time to reconstruct a single density matrix. This low latency demonstrates that the model is efficient enough for near-real-time applications. |

