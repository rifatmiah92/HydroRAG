import sys
import os
import numpy as np
import torch
import torch.nn as nn

# Add src to path
sys.path.insert(0, os.path.abspath('src'))
from hydrorag_net import HydroRAGNet, layer_norm_forward, layer_norm_backward, sigmoid

def test_isolated_components():
    print("=== 1. Testing LayerNorm Backward ===")
    np.random.seed(42)
    B, D = 16, 64
    x = np.random.randn(B, D).astype(np.float64)
    x_th = torch.tensor(x, requires_grad=True, dtype=torch.float64)
    
    # PyTorch layer norm without affine params
    ln_th = nn.LayerNorm(D, elementwise_affine=False, eps=1e-5)
    y_th = ln_th(x_th)
    dout = np.random.randn(B, D).astype(np.float64)
    dout_th = torch.tensor(dout, dtype=torch.float64)
    y_th.backward(dout_th)
    dx_th = x_th.grad.detach().numpy()
    
    # NumPy layer norm
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    std = np.sqrt(var + 1e-5)
    x_norm = (x - mean) / std
    dx_np = layer_norm_backward(dout, x_norm, std)
    
    diff_ln = np.max(np.abs(dx_np - dx_th))
    print(f"LayerNorm dx max diff: {diff_ln:.2e}")
    assert diff_ln < 1e-12, f"LayerNorm backward diff too large: {diff_ln}"

    print("\n=== 2. Testing End-to-End PyTorch vs NumPy Model ===")
    # Define PyTorch equivalent of HydroRAGNet
    B, T, D_in, H, K_dim, D_txt = 8, 10, 12, 16, 8, 24
    
    rng = np.random.RandomState(42)
    X_seq = rng.randn(B, T, D_in).astype(np.float64)
    Z_rag = rng.randn(B, D_txt).astype(np.float64)
    
    # Create HydroRAGNet
    net = HydroRAGNet(input_dim=D_in, hidden_dim=H, key_dim=K_dim, text_dim=D_txt, random_state=42)
    # Convert weights to float64 for exact precision check
    W_lstm = net.W_lstm.astype(np.float64)
    U_lstm = net.U_lstm.astype(np.float64)
    b_lstm = net.b_lstm.astype(np.float64)
    W_txt = net.W_txt.astype(np.float64)
    b_txt = net.b_txt.astype(np.float64)
    W_Q = net.W_Q.astype(np.float64)
    W_K = net.W_K.astype(np.float64)
    W_V = net.W_V.astype(np.float64)
    gamma = float(net.gamma)
    W_out = net.W_out.astype(np.float64)
    b_out = net.b_out.astype(np.float64)
    
    # PyTorch Tensors
    t_W_lstm = torch.tensor(W_lstm, dtype=torch.float64, requires_grad=True)
    t_U_lstm = torch.tensor(U_lstm, dtype=torch.float64, requires_grad=True)
    t_b_lstm = torch.tensor(b_lstm, dtype=torch.float64, requires_grad=True)
    t_W_txt = torch.tensor(W_txt, dtype=torch.float64, requires_grad=True)
    t_b_txt = torch.tensor(b_txt, dtype=torch.float64, requires_grad=True)
    t_W_Q = torch.tensor(W_Q, dtype=torch.float64, requires_grad=True)
    t_W_K = torch.tensor(W_K, dtype=torch.float64, requires_grad=True)
    t_W_V = torch.tensor(W_V, dtype=torch.float64, requires_grad=True)
    t_gamma = torch.tensor(gamma, dtype=torch.float64, requires_grad=True)
    t_W_out = torch.tensor(W_out, dtype=torch.float64, requires_grad=True)
    t_b_out = torch.tensor(b_out, dtype=torch.float64, requires_grad=True)
    
    t_X = torch.tensor(X_seq, dtype=torch.float64)
    t_Zrag = torch.tensor(Z_rag, dtype=torch.float64)
    
    # --- PyTorch Forward ---
    # Custom LSTM cells to exactly match gate ordering: [f, i, c_cand, o]
    t_h = torch.zeros(B, H, dtype=torch.float64)
    t_c = torch.zeros(B, H, dtype=torch.float64)
    Z_TS_list = []
    
    for t in range(T):
        xt = t_X[:, t, :]
        gates = xt @ t_W_lstm + t_h @ t_U_lstm + t_b_lstm
        f = torch.sigmoid(gates[:, :H])
        i = torch.sigmoid(gates[:, H:2*H])
        c_cand = torch.tanh(gates[:, 2*H:3*H])
        o = torch.sigmoid(gates[:, 3*H:])
        
        t_c = f * t_c + i * c_cand
        t_h = o * torch.tanh(t_c)
        Z_TS_list.append(t_h)
        
    t_Z_TS = torch.stack(Z_TS_list, dim=1) # [B, T, H]
    t_h_T = t_h
    
    # CM-TAF
    t_Z_RAG_pre = t_Zrag @ t_W_txt + t_b_txt
    t_Z_RAG = torch.relu(t_Z_RAG_pre)
    
    t_Q = t_Z_RAG @ t_W_Q # [B, K_dim]
    t_K = t_Z_TS @ t_W_K # [B, T, K_dim]
    t_scores = torch.sum(t_K * t_Q.unsqueeze(1), dim=-1) / np.sqrt(K_dim) # [B, T]
    t_A = torch.softmax(t_scores, dim=-1) # [B, T]
    
    t_V = t_Z_TS @ t_W_V # [B, T, H]
    t_C = torch.sum(t_A.unsqueeze(-1) * t_V, dim=1) # [B, H]
    
    t_u = t_h_T + t_gamma * t_C
    
    # LayerNorm
    t_mean = torch.mean(t_u, dim=-1, keepdim=True)
    t_var = torch.var(t_u, dim=-1, keepdim=True, unbiased=False)
    t_std = torch.sqrt(t_var + 1e-5)
    t_Z_fused = (t_u - t_mean) / t_std
    
    t_ypred = t_Z_fused @ t_W_out + t_b_out # [B, 1]
    
    # Loss: dummy grad_out
    t_total_grad = torch.randn(B, 1, dtype=torch.float64)
    loss = torch.sum(t_ypred * t_total_grad) / B
    loss.backward()
    
    # --- NumPy Forward ---
    net.W_lstm = W_lstm
    net.U_lstm = U_lstm
    net.b_lstm = b_lstm
    net.W_txt = W_txt
    net.b_txt = b_txt
    net.W_Q = W_Q
    net.W_K = W_K
    net.W_V = W_V
    net.gamma = gamma
    net.W_out = W_out
    net.b_out = b_out
    
    y_np, Z_fused_np, A_np, cache = net._forward(X_seq, Z_rag)
    
    diff_y = np.max(np.abs(y_np - t_ypred.squeeze(-1).detach().numpy()))
    diff_Zfused = np.max(np.abs(Z_fused_np - t_Z_fused.detach().numpy()))
    diff_A = np.max(np.abs(A_np - t_A.detach().numpy()))
    print(f"Forward diffs -> y: {diff_y:.2e}, Z_fused: {diff_Zfused:.2e}, Attention A: {diff_A:.2e}")
    
    # --- NumPy Backward ---
    # Note: loss = sum(t_ypred * t_total_grad) / B
    # d(loss) / d(ypred_b) = total_grad_b / B.
    # HydroRAGNet._backward expects total_grad as the dLoss/dy vector!
    # In HydroRAGNet lines 477-478:
    # dW_out = np.dot(Z_fused.T, grad_out) / B
    # db_out = np.mean(grad_out, axis=0, keepdims=True)
    # So if grad_out = t_total_grad, then dW_out in NumPy is 1/B sum(Z.T * grad_out), which matches loss = 1/B sum(ypred * grad_out)!
    grads_np = net._backward(t_total_grad.squeeze(-1).numpy(), cache)
    
    print("\n--- Comparing Gradients against PyTorch Autograd ---")
    comparisons = [
        ("W_out", grads_np["dW_out"], t_W_out.grad.numpy()),
        ("b_out", grads_np["db_out"], t_b_out.grad.numpy()),
        ("gamma", grads_np["dgamma"], float(t_gamma.grad.numpy())),
        ("W_V", grads_np["dW_V"], t_W_V.grad.numpy()),
        ("W_K", grads_np["dW_K"], t_W_K.grad.numpy()),
        ("W_Q", grads_np["dW_Q"], t_W_Q.grad.numpy()),
        ("W_txt", grads_np["dW_txt"], t_W_txt.grad.numpy()),
        ("b_txt", grads_np["db_txt"], t_b_txt.grad.numpy()),
        ("W_lstm", grads_np["dW_lstm"], t_W_lstm.grad.numpy()),
        ("U_lstm", grads_np["dU_lstm"], t_U_lstm.grad.numpy()),
        ("b_lstm", grads_np["db_lstm"], t_b_lstm.grad.numpy()),
    ]
    
    for name, g_np, g_th in comparisons:
        if np.isscalar(g_np):
            diff = abs(g_np - g_th)
            rel = diff / (abs(g_th) + 1e-12)
        else:
            diff = np.max(np.abs(g_np - g_th))
            rel = diff / (np.max(np.abs(g_th)) + 1e-12)
        status = "EXACT MATCH" if diff < 1e-9 else ("PASS" if rel < 1e-4 else "FAIL")
        print(f"{name:10s} | Max Abs Diff: {diff:.3e} | Rel Diff: {rel:.3e} | Status: {status}")

if __name__ == "__main__":
    test_isolated_components()
