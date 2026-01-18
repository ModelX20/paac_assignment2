import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from data_gen import QuantumDataset
from model import DensityMatrixReconstructor
import os
import numpy as np

def quantum_fidelity(rho_pred, rho_true):
    diff = rho_pred - rho_true
    loss = torch.norm(diff) # Frobenius norm
    return loss

def train():
    num_qubits = 1
    batch_size = 64
    epochs = 15
    lr = 1e-3
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(base_dir, "../outputs")
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Saving outcomes to: {save_dir}")
    
    print("Generating Training Data (10,000 samples)...")
    train_dataset = QuantumDataset(num_samples=10000, num_qubits=num_qubits)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    print("Generating Validation Data (2,000 samples)...")
    val_dataset = QuantumDataset(num_samples=2000, num_qubits=num_qubits)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    model = DensityMatrixReconstructor(num_qubits=num_qubits)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    best_val_loss = float('inf')
    
    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for bases, outcomes, rho_target in train_loader:
            optimizer.zero_grad()
            
            rho_pred = model(bases, outcomes)
            
            rho_true_complex = torch.complex(rho_target[:, 0], rho_target[:, 1])
            
            loss = torch.norm(rho_pred - rho_true_complex)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_train_loss = total_loss / len(train_loader)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for bases, outcomes, rho_target in val_loader:
                rho_pred = model(bases, outcomes)
                rho_true_complex = torch.complex(rho_target[:, 0], rho_target[:, 1])
                loss = torch.norm(rho_pred - rho_true_complex)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "model.pt"))
            
    print(f"Training complete. Best Validation Loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    train()
