import torch
import torch.nn as nn
import torch.nn.functional as F

class DensityMatrixReconstructor(nn.Module):
    def __init__(self, num_qubits, dim_model=64, num_heads=4, num_layers=2):
        super().__init__()
        self.num_qubits = num_qubits
        self.dim_hilbert = 2**num_qubits
        
        self.basis_embedding = nn.Embedding(3, 16)
        
        input_dim = (16 + 1) * num_qubits
        
        self.projection = nn.Linear(input_dim, dim_model)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=dim_model, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.output_dim = self.dim_hilbert**2
        self.head = nn.Linear(dim_model, self.output_dim)

    def forward(self, bases, outcomes):
        B, M, Q = bases.shape
        
        base_embeds = self.basis_embedding(bases)
        
        outcomes_expanded = outcomes.unsqueeze(-1)
        
        features = torch.cat([base_embeds, outcomes_expanded], dim=-1)
        
        features = features.view(B, M, -1)
        
        x = self.projection(features)
        
        x = self.transformer(x)
        
        x_pool = x.mean(dim=1)
        
        params = self.head(x_pool)
        
        return self._construct_density_matrix(params)

    def _construct_density_matrix(self, params):
        D = self.dim_hilbert
        batch_size = params.shape[0]
        
        diag_params = params[:, :D]
        off_diag_params = params[:, D:]
        
        num_off_diag = (D * D - D) // 2
        off_real = off_diag_params[:, :num_off_diag]
        off_imag = off_diag_params[:, num_off_diag:]
        
        L = torch.zeros(batch_size, D, D, dtype=torch.complex64, device=params.device)
        
        real_diag = F.softplus(diag_params)
        L.diagonal(dim1=-2, dim2=-1).copy_(torch.complex(real_diag, torch.zeros_like(real_diag)))
        
        r_idx, c_idx = torch.tril_indices(D, D, offset=-1)
        
        L[:, r_idx, c_idx] = torch.complex(off_real, off_imag)
        
        L_dagger = torch.conj(L).transpose(-2, -1)
        rho_unscaled = L @ L_dagger
        
        trace = torch.einsum('bii->b', rho_unscaled).real
        trace = trace.unsqueeze(-1).unsqueeze(-1)
        rho = rho_unscaled / (trace + 1e-6)
        
        return rho

if __name__ == "__main__":
    model = DensityMatrixReconstructor(num_qubits=1)
    print("Model initialized")
