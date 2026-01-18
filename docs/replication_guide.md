# Replication Guide

Here is a step-by-step guide on how I built this project and how to run it. The code is self-contained, so no external dataset downloads are needed.

## 1. Setting Up Your Computer
To run this code, you'll need Python installed (version 3.8 or higher) and a few standard libraries.

### Installation
You can install the necessary tools with one command. Here is what they do:
- **`torch`**: The PyTorch deep learning library, used for building the Transformer.
- **`numpy` & `scipy`**: Used for the quantum physics math and generating random matrices.

```bash
pip install torch numpy scipy
```

## 2. My Project Structure
I organized the folders like this:
```
/
├── src/
│   ├── data_gen.py    # Where I create the random quantum states
│   ├── model.py       # My Transformer model code
│   ├── train.py       # The script to train the model
│   ├── evaluate.py    # The script to check how well it works
├── outputs/           # Where the trained model gets saved
├── docs/              # My reports and guides
```

## 3. How to Train the Model
I automated the training process. Running the script generates the dataset from scratch and trains the model in one go.

```bash
python src/train.py
```
**What's happening inside:**
1.  **Data Generation**: The script uses a method called the "Ginibre Ensemble" to create 10,000 completely random, valid quantum density matrices.
2.  **Simulation**: For each state, it simulates a quantum computer performing 100 random Pauli measurements, returning binary outcomes.
3.  **Training**: The Transformer learns to map those 100 random outcomes back to the original density matrix over 15 epochs.
4.  **Optimization**: It saves the "best" version of the model (lowest validation error) to `outputs/model.pt`.

## 4. How to Test It
Once the model is trained, you can verify its performance using the evaluation script. This runs the model on a fresh set of test data that it has never seen before.

```bash
python src/evaluate.py
```
**Understanding the Results:**
- **Mean Fidelity**: This measures how "close" the predicted quantum state is to the real one.
    - **1.0** = Perfect match.
    - **> 0.90** = Excellent reconstruction.
- **Mean Trace Distance**: This is the "distance" between the two states.
    - **0.0** = Perfect match.
    - **< 0.10** = Very high accuracy.
- **Latency**: The time it takes for the neural network to give an answer. It should be instantaneous (~1-5 ms) on a standard CPU.

## 5. Other Tracks
*(I chose the Transformer track, so hardware simulation steps typically required for other tracks aren't needed here.)*
