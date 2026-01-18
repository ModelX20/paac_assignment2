# How My Model Works: Density Matrix Reconstruction

## Overview
For this assignment, I worked on **Quantum State Tomography**: figuring out the exact state of a quantum system (its "density matrix") from a series of random measurements. Since observing a quantum system disturbs it, I used the **Classical Shadows** method to reconstruct the state from many random outcomes.

I chose the **Transformer-based Neural Network** (Track 1) to analyze these measurement logs. I designed the model to always output mathematically valid density matrices that satisfy quantum physical constraints.

## The Math Behind It

### 1. The Problem: "Seeing" the Unseeable
In quantum mechanics, you can't just "read" the state $\rho$ like a variable in code. When you measure it, the state collapses, and you only get a single bit of information (+1 or -1) for the specific angle you measured.

So, instead of a direct reading, I used a guessing strategy:
1.  Pick a random "angle" or basis (X, Y, or Z).
2.  I take a snapshot (measurement) and get a binary result.
3.  I repeat this hundreds of times.

My goal is to take a collection of these random, partial snapshots and reconstruct the full, original density matrix $\rho$ that best explains them.

### 2. Physical Rules (Constraints)
A density matrix isn't just any grid of numbers; it represents physical probabilities. For it to make sense, it must follow three strict rules:
1.  **Hermitian**: The matrix must be equal to its own conjugate transpose ($\rho = \rho^\dagger$). This ensures real-valued probabilities.
2.  **Positive Semi-Definite (PSD)**: The eigenvalues must be non-negative ($\ge 0$). Negative probabilities don't exist in our universe.
3.  **Unit Trace**: The diagonal elements must sum to 1 ($\text{Tr}(\rho) = 1$). This means the total probability of *something* happening is 100%.

### 3. My Solution: The "Square Root" Trick
If I just asked the neural network to output numbers for $\rho$, it would likely guess a matrix that breaks these rules (e.g., predicting -10% probability).

To prevent this, I used **Cholesky Decomposition**. Instead of predicting $\rho$, my model predicts a lower-triangular matrix $L$. I then construct $\rho$ as:
$$ \rho = L \times L^\dagger $$

Think of this like squaring a number ($x^2$) to ensure it's positive. No matter what numbers the network puts into $L$, the result $L L^\dagger$ is mathematically guaranteed to be Hermitian and Positive Semi-Definite. Finally, I divide the whole matrix by its Trace (sum of diagonals) to force the total probability to be exactly 1.

### 4. Neural Network Design
I built a Transformer model to learn the pattern hidden in the noisy measurements.

#### A. Input Setup
The input is a sequence of measurement "shots".
- **Embeddings**: Since the choice of basis (X, Y, Z) is a category, not a number, I use an **Embedding Layer** to convert them into dense vectors.
- **Fusion**: I attach the outcome (+1 or -1) to these vectors, creating a rich representation for each measurement event.

#### B. Transformer Encoder
This is the "brain" of the model. I used a **Transformer Encoder** because it excels at finding context in sequences.
- **Self-Attention**: The model looks at all measurement shots simultaneously. It learns which measurements give the most information about the state and how they correlate with each other. It's much smarter than just taking a simple average.
- **Pooling**: After processing the list of shots, I average the features to get a single summary vector that represents the entire quantum state.

#### C. The Prediction (Output Head)
A final standard neural network (MLP) takes the summary vector and predicts the values for the lower-triangular matrix $L$.
- **Softplus Activation**: I apply a special function to the diagonal elements of $L$ to keep them strictly positive, which helps the training remain stable.

## How I Trained It
- **Data Generation**: I didn't use a static dataset. Instead, I wrote a script to generate random quantum states (using the "Ginibre ensemble" method) and simulate the measurement process on the fly. This ensures the model never sees the same state twice and learns to generalize.
- **Loss Function**: I trained the model by minimizing the distances between its predicted density matrix and the true one (Frobenius Norm).
- **Optimizer**: I used the Adam optimizer, which standard for training Transformers.

---
**Why I Chose Transformers**
Classical methods struggle with noise and need a lot of data. I chose a Transformer because it is robust—it learns to "de-noise" the experimental results and capture subtle correlations that simpler methods miss. This seemed like the best approach for real-world quantum hardware (Track 1) where measurements are never perfect.
