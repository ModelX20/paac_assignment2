import numpy as np
import torch
from torch.utils.data import Dataset
import cmath

class QuantumDataset(Dataset):
    def __init__(self, num_samples, num_qubits, measurements_per_sample=100):
        self.num_samples = num_samples
        self.num_qubits = num_qubits
        self.dim = 2**num_qubits
        self.measurements_per_sample = measurements_per_sample
        
        self.I = np.array([[1, 0], [0, 1]], dtype=complex)
        self.X = np.array([[0, 1], [1, 0]], dtype=complex)
        self.Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        self.Z = np.array([[1, 0], [0, -1]], dtype=complex)
        self.Paulis = [self.X, self.Y, self.Z]
        
        self.eig_cache = {}
        for i, P in enumerate(self.Paulis):
             self.eig_cache[i] = np.linalg.eigh(P)

        self.data = self._generate_data()

    def _random_density_matrix(self):
        """Generates a random density matrix using Ginibre ensemble."""
        G = np.random.randn(self.dim, self.dim) + 1j * np.random.randn(self.dim, self.dim)
        rho = G @ G.conj().T
        rho /= np.trace(rho)
        return rho

    def _get_pauli_tensor(self, basis_indices):
        """Constructs the tensor product of Pauli matrices for a given basis configuration."""
        matrix = np.array([1], dtype=complex)
        for b in basis_indices:
             matrix = np.kron(matrix, self.Paulis[b])
        return matrix

    def _generate_data(self):
        """Generates the dataset of measurement sequences and target density matrices."""
        samples = []
        for _ in range(self.num_samples):
            rho = self._random_density_matrix()
            
            meas_bases = np.random.randint(0, 3, size=(self.measurements_per_sample, self.num_qubits))
            meas_outcomes = np.zeros((self.measurements_per_sample, self.num_qubits))
            
            for m in range(self.measurements_per_sample):
                bases = meas_bases[m]
                
                projectors = []
                for q in range(self.num_qubits):
                    b = bases[q]
                    eigvals, eigvecs = self.eig_cache[b]
                    projectors.append((eigvals, eigvecs))
                
                probs = []
                outcomes_list = []
                
                for i in range(2**self.num_qubits):
                    bits = [(i >> bit) & 1 for bit in range(self.num_qubits - 1, -1, -1)]
                    
                    vec = np.array([1], dtype=complex)
                    for q, bit in enumerate(bits):
                        vec = np.kron(vec, projectors[q][1][:, bit])
                    
                    p = np.real(vec.conj().T @ rho @ vec)
                    probs.append(max(0, p))
                    outcomes_list.append(bits)

                probs = np.array(probs)
                if np.sum(probs) > 0:
                    probs /= np.sum(probs)
                else:
                    probs = np.ones(len(probs)) / len(probs)
                
                choice = np.random.choice(range(len(probs)), p=probs)
                chosen_bits = outcomes_list[choice]
                
                meas_outcomes[m] = chosen_bits

            samples.append({
                'rho': rho,
                'bases': meas_bases,
                'outcomes': meas_outcomes
            })
        return samples

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        rho = sample['rho']
        bases = sample['bases']
        outcomes = sample['outcomes']
        
        rho_real = torch.from_numpy(np.real(rho)).float()
        rho_imag = torch.from_numpy(np.imag(rho)).float()
        rho_tensor = torch.stack([rho_real, rho_imag], dim=0)
        
        bases_tensor = torch.from_numpy(bases).long()
        outcomes_tensor = torch.from_numpy(outcomes).float()
        
        return bases_tensor, outcomes_tensor, rho_tensor

if __name__ == "__main__":
    ds = QuantumDataset(num_samples=10, num_qubits=1)
    print("Dataset generated")
    b, o, r = ds[0]
    print(f"Bases shape: {b.shape}")
    print(f"Outcomes shape: {o.shape}")
    print(f"Rho shape: {r.shape}")
