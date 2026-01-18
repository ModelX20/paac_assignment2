import torch
from data_gen import QuantumDataset
from model import DensityMatrixReconstructor
import numpy as np
import scipy.linalg
import time
import os

def calculate_fidelity(rho1, rho2):
    sqrt_rho1 = scipy.linalg.sqrtm(rho1)
    fusion = sqrt_rho1 @ rho2 @ sqrt_rho1
    fidelity = (np.trace(scipy.linalg.sqrtm(fusion)).real)**2
    return fidelity

def calculate_trace_distance(rho1, rho2):
    diff = rho1 - rho2
    eigvals = np.linalg.eigvalsh(diff)
    return 0.5 * np.sum(np.abs(eigvals))

def evaluate():
    num_qubits = 1
    model = DensityMatrixReconstructor(num_qubits=num_qubits)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "../outputs/model.pt")
    
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    dataset = QuantumDataset(num_samples=1000, num_qubits=num_qubits)
    
    fidelities = []
    trace_dists = []
    latencies = []
    
    print("Evaluating...")
    with torch.no_grad():
        for i in range(len(dataset)):
            bases, outcomes, rho_target_tensor = dataset[i]
            
            t0 = time.time()
            bases = bases.unsqueeze(0)
            outcomes = outcomes.unsqueeze(0)
            
            rho_pred_tensor = model(bases, outcomes)
            t1 = time.time()
            latencies.append((t1 - t0) * 1000)
            
            rho_pred = rho_pred_tensor.squeeze(0).numpy()
            rho_true = torch.complex(rho_target_tensor[0], rho_target_tensor[1]).numpy()
            
            f = calculate_fidelity(rho_pred, rho_true)
            td = calculate_trace_distance(rho_pred, rho_true)
            
            fidelities.append(f)
            trace_dists.append(td)
            
    print(f"Mean Fidelity: {np.mean(fidelities):.4f}")
    print(f"Mean Trace Distance: {np.mean(trace_dists):.4f}")
    print(f"Avg Inference Latency: {np.mean(latencies):.2f} ms")

if __name__ == "__main__":
    evaluate()
