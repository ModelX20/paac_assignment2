import time
from data_gen import QuantumDataset

start = time.time()
print("Generating 1000 samples...")
ds = QuantumDataset(num_samples=1000, num_qubits=1)
end = time.time()
print(f"Time taken: {end - start:.2f} seconds")
print(f"Est time for 10k: {(end - start)*10:.2f} seconds")
