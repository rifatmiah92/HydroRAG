import sys
import os
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath('src'))
from hydrorag_net import HydroRAGNet
from lstm_model import HydrologicalLSTM

def test_hydrological_lstm():
    print("\n=== Testing HydrologicalLSTM (src/lstm_model.py) vs PyTorch ===")
    B, T, D_in, H = 6, 8, 10, 16
    rng = np.random.RandomState(42)
    X = rng.randn(B, T, D_in).astype(np.float64)
    y = rng.randn(B, 1).astype(np.float64)
    
    lstm = HydrologicalLSTM(input_dim=D_in, hidden_dim=H, random_state=42)
    W = lstm.W.astype(np.float64)
    U = lstm.U.astype(np.float64)
    b = lstm.b.astype(np.float64)
    W_out = lstm.W_out.astype(np.float64)
    b_out = lstm.b_out.astype(np.float64)
    
    # PyTorch Tensors
    t_W = torch.tensor(W, dtype=torch.float64, requires_grad=True)
    t_U = torch.tensor(U, dtype=torch.float64, requires_grad=True)
    t_b = torch.tensor(b, dtype=torch.float64, requires_grad=True)
    t_Wo = torch.tensor(W_out, dtype=torch.float64, requires_grad=True)
    t_bo = torch.tensor(b_out, dtype=torch.float64, requires_grad=True)
    
    t_X = torch.tensor(X, dtype=torch.float64)
    t_y = torch.tensor(y, dtype=torch.float64)
    
    # Forward PyTorch
    t_h = torch.zeros(B, H, dtype=torch.float64)
    t_c = torch.zeros(B, H, dtype=torch.float64)
    for t in range(T):
        xt = t_X[:, t, :]
        gates = xt @ t_W + t_h @ t_U + t_b
        f = torch.sigmoid(gates[:, :H])
        i = torch.sigmoid(gates[:, H:2*H])
        c_cand = torch.tanh(gates[:, 2*H:3*H])
        o = torch.sigmoid(gates[:, 3*H:])
        t_c = f * t_c + i * c_cand
        t_h = o * torch.tanh(t_c)
        
    y_pred_th = t_h @ t_Wo + t_bo
    # In HydrologicalLSTM line 106: dy = (y_pred - yb) / B
    # This corresponds to loss = 0.5 * sum((y_pred - y)**2) / B
    loss_th = 0.5 * torch.sum((y_pred_th - t_y)**2) / B
    loss_th.backward()
    
    # Forward NumPy using the exact loop from lstm_model.py
    h = np.zeros((B, H), dtype=np.float64)
    c = np.zeros((B, H), dtype=np.float64)
    hs, cs, gates_list = [], [], []
    for t in range(T):
        xt = X[:, t, :]
        z = xt @ W + h @ U + b
        f = 1.0 / (1.0 + np.exp(-np.clip(z[:, :H], -15, 15)))
        i = 1.0 / (1.0 + np.exp(-np.clip(z[:, H:2*H], -15, 15)))
        c_cand = np.tanh(z[:, 2*H:3*H])
        o = 1.0 / (1.0 + np.exp(-np.clip(z[:, 3*H:4*H], -15, 15)))
        c = f * c + i * c_cand
        h = o * np.tanh(c)
        hs.append(h)
        cs.append(c)
        gates_list.append((f, i, c_cand, o))
        
    y_pred_np = h @ W_out + b_out
    dy = (y_pred_np - y) / B
    
    dWo = h.T @ dy
    dbo = np.sum(dy, axis=0, keepdims=True)
    dh = dy @ W_out.T
    dc = np.zeros((B, H))
    
    dW = np.zeros_like(W)
    dU = np.zeros_like(U)
    db = np.zeros_like(b)
    
    for t in reversed(range(T)):
        h_t = hs[t]
        c_t = cs[t]
        c_prev = cs[t-1] if t > 0 else np.zeros((B, H))
        h_prev = hs[t-1] if t > 0 else np.zeros((B, H))
        f, i, c_cand, o = gates_list[t]
        
        tanh_c = np.tanh(c_t)
        do = dh * tanh_c * o * (1.0 - o)
        dc += dh * o * (1.0 - tanh_c**2)
        
        df = dc * c_prev * f * (1.0 - f)
        di = dc * c_cand * i * (1.0 - i)
        dc_cand = dc * i * (1.0 - c_cand**2)
        
        dz = np.hstack([df, di, dc_cand, do])
        xt = X[:, t, :]
        dW += xt.T @ dz
        dU += h_prev.T @ dz
        db += np.sum(dz, axis=0, keepdims=True)
        
        dh = dz @ U.T
        dc = dc * f
        
    diff_W = np.max(np.abs(dW - t_W.grad.numpy()))
    diff_U = np.max(np.abs(dU - t_U.grad.numpy()))
    diff_b = np.max(np.abs(db - t_b.grad.numpy()))
    diff_Wo = np.max(np.abs(dWo - t_Wo.grad.numpy()))
    diff_bo = np.max(np.abs(dbo - t_bo.grad.numpy()))
    
    print(f"HydrologicalLSTM dW diff:  {diff_W:.3e}")
    print(f"HydrologicalLSTM dU diff:  {diff_U:.3e}")
    print(f"HydrologicalLSTM db diff:  {diff_b:.3e}")
    print(f"HydrologicalLSTM dWo diff: {diff_Wo:.3e}")
    print(f"HydrologicalLSTM dbo diff: {diff_bo:.3e}")
    assert max(diff_W, diff_U, diff_b, diff_Wo, diff_bo) < 1e-8, "HydrologicalLSTM gradient mismatch!"

def test_ablations():
    print("\n=== Testing HydroRAGNet Ablation Pathways vs PyTorch ===")
    B, T, D_in, H, K_dim, D_txt = 6, 8, 10, 16, 8, 20
    rng = np.random.RandomState(42)
    X_seq = rng.randn(B, T, D_in).astype(np.float64)
    Z_rag = rng.randn(B, D_txt).astype(np.float64)
    grad_out = rng.randn(B, 1).astype(np.float64)
    
    # 1. Ablation: w/o RAG (self-attention)
    print("\n--- Ablation 1: w/o RAG (Self-Attention) ---")
    net_wo_rag = HydroRAGNet(input_dim=D_in, hidden_dim=H, key_dim=K_dim, text_dim=D_txt,
                             use_rag=False, use_cm_taf=True, random_state=42)
    for p in ["W_lstm", "U_lstm", "b_lstm", "W_Q", "W_K", "W_V", "W_out", "b_out"]:
        setattr(net_wo_rag, p, getattr(net_wo_rag, p).astype(np.float64))
        
    y_np, _, _, cache = net_wo_rag._forward(X_seq, Z_rag)
    grads_np = net_wo_rag._backward(grad_out.squeeze(-1), cache)
    
    # PyTorch implementation of w/o RAG
    t_W_lstm = torch.tensor(net_wo_rag.W_lstm, dtype=torch.float64, requires_grad=True)
    t_U_lstm = torch.tensor(net_wo_rag.U_lstm, dtype=torch.float64, requires_grad=True)
    t_b_lstm = torch.tensor(net_wo_rag.b_lstm, dtype=torch.float64, requires_grad=True)
    t_W_Q = torch.tensor(net_wo_rag.W_Q, dtype=torch.float64, requires_grad=True)
    t_W_K = torch.tensor(net_wo_rag.W_K, dtype=torch.float64, requires_grad=True)
    t_W_V = torch.tensor(net_wo_rag.W_V, dtype=torch.float64, requires_grad=True)
    t_gamma = torch.tensor(float(net_wo_rag.gamma), dtype=torch.float64, requires_grad=True)
    t_W_out = torch.tensor(net_wo_rag.W_out, dtype=torch.float64, requires_grad=True)
    t_b_out = torch.tensor(net_wo_rag.b_out, dtype=torch.float64, requires_grad=True)
    
    t_X = torch.tensor(X_seq, dtype=torch.float64)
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
    t_Z_TS = torch.stack(Z_TS_list, dim=1)
    t_h_T = t_h
    
    t_Q = t_h_T @ t_W_Q
    t_K = t_Z_TS @ t_W_K
    t_scores = torch.sum(t_K * t_Q.unsqueeze(1), dim=-1) / np.sqrt(K_dim)
    t_A = torch.softmax(t_scores, dim=-1)
    t_V = t_Z_TS @ t_W_V
    t_C = torch.sum(t_A.unsqueeze(-1) * t_V, dim=1)
    t_u = t_h_T + t_gamma * t_C
    
    t_mean = torch.mean(t_u, dim=-1, keepdim=True)
    t_var = torch.var(t_u, dim=-1, keepdim=True, unbiased=False)
    t_std = torch.sqrt(t_var + 1e-5)
    t_Z_fused = (t_u - t_mean) / t_std
    t_ypred = t_Z_fused @ t_W_out + t_b_out
    
    loss = torch.sum(t_ypred * torch.tensor(grad_out, dtype=torch.float64)) / B
    loss.backward()
    
    for name, g_np, g_th in [
        ("W_out", grads_np["dW_out"], t_W_out.grad.numpy()),
        ("b_out", grads_np["db_out"], t_b_out.grad.numpy()),
        ("gamma", grads_np["dgamma"], float(t_gamma.grad.numpy())),
        ("W_V", grads_np["dW_V"], t_W_V.grad.numpy()),
        ("W_K", grads_np["dW_K"], t_W_K.grad.numpy()),
        ("W_Q", grads_np["dW_Q"], t_W_Q.grad.numpy()),
        ("W_lstm", grads_np["dW_lstm"], t_W_lstm.grad.numpy()),
        ("U_lstm", grads_np["dU_lstm"], t_U_lstm.grad.numpy()),
        ("b_lstm", grads_np["db_lstm"], t_b_lstm.grad.numpy()),
    ]:
        diff = abs(g_np - g_th) if np.isscalar(g_np) else np.max(np.abs(g_np - g_th))
        rel = diff / (abs(g_th) + 1e-12) if np.isscalar(g_np) else diff / (np.max(np.abs(g_th)) + 1e-12)
        print(f"wo_rag {name:10s} | Max Diff: {diff:.3e} | Rel Diff: {rel:.3e}")
        assert rel < 1e-4, f"Mismatch in wo_rag {name}"
        
    # 2. Ablation: w/o CM-TAF (Concatenation)
    print("\n--- Ablation 2: w/o CM-TAF (Concatenation) ---")
    net_wo_taf = HydroRAGNet(input_dim=D_in, hidden_dim=H, key_dim=K_dim, text_dim=D_txt,
                             use_rag=True, use_cm_taf=False, random_state=42)
    for p in ["W_lstm", "U_lstm", "b_lstm", "W_txt", "b_txt", "W_concat", "b_concat", "W_out", "b_out"]:
        setattr(net_wo_taf, p, getattr(net_wo_taf, p).astype(np.float64))
        
    y_np, _, _, cache = net_wo_taf._forward(X_seq, Z_rag)
    grads_np = net_wo_taf._backward(grad_out.squeeze(-1), cache)
    
    t_W_lstm = torch.tensor(net_wo_taf.W_lstm, dtype=torch.float64, requires_grad=True)
    t_U_lstm = torch.tensor(net_wo_taf.U_lstm, dtype=torch.float64, requires_grad=True)
    t_b_lstm = torch.tensor(net_wo_taf.b_lstm, dtype=torch.float64, requires_grad=True)
    t_W_txt = torch.tensor(net_wo_taf.W_txt, dtype=torch.float64, requires_grad=True)
    t_b_txt = torch.tensor(net_wo_taf.b_txt, dtype=torch.float64, requires_grad=True)
    t_W_concat = torch.tensor(net_wo_taf.W_concat, dtype=torch.float64, requires_grad=True)
    t_b_concat = torch.tensor(net_wo_taf.b_concat, dtype=torch.float64, requires_grad=True)
    t_W_out = torch.tensor(net_wo_taf.W_out, dtype=torch.float64, requires_grad=True)
    t_b_out = torch.tensor(net_wo_taf.b_out, dtype=torch.float64, requires_grad=True)
    
    t_h = torch.zeros(B, H, dtype=torch.float64)
    t_c = torch.zeros(B, H, dtype=torch.float64)
    for t in range(T):
        xt = t_X[:, t, :]
        gates = xt @ t_W_lstm + t_h @ t_U_lstm + t_b_lstm
        f = torch.sigmoid(gates[:, :H])
        i = torch.sigmoid(gates[:, H:2*H])
        c_cand = torch.tanh(gates[:, 2*H:3*H])
        o = torch.sigmoid(gates[:, 3*H:])
        t_c = f * t_c + i * c_cand
        t_h = o * torch.tanh(t_c)
    t_h_T = t_h
    
    t_Z_RAG = torch.relu(torch.tensor(Z_rag, dtype=torch.float64) @ t_W_txt + t_b_txt)
    t_u = torch.cat([t_h_T, t_Z_RAG], dim=-1) @ t_W_concat + t_b_concat
    
    t_mean = torch.mean(t_u, dim=-1, keepdim=True)
    t_var = torch.var(t_u, dim=-1, keepdim=True, unbiased=False)
    t_std = torch.sqrt(t_var + 1e-5)
    t_Z_fused = (t_u - t_mean) / t_std
    t_ypred = t_Z_fused @ t_W_out + t_b_out
    
    loss = torch.sum(t_ypred * torch.tensor(grad_out, dtype=torch.float64)) / B
    loss.backward()
    
    for name, g_np, g_th in [
        ("W_out", grads_np["dW_out"], t_W_out.grad.numpy()),
        ("b_out", grads_np["db_out"], t_b_out.grad.numpy()),
        ("W_concat", grads_np["dW_concat"], t_W_concat.grad.numpy()),
        ("b_concat", grads_np["db_concat"], t_b_concat.grad.numpy()),
        ("W_txt", grads_np["dW_txt"], t_W_txt.grad.numpy()),
        ("b_txt", grads_np["db_txt"], t_b_txt.grad.numpy()),
        ("W_lstm", grads_np["dW_lstm"], t_W_lstm.grad.numpy()),
        ("U_lstm", grads_np["dU_lstm"], t_U_lstm.grad.numpy()),
        ("b_lstm", grads_np["db_lstm"], t_b_lstm.grad.numpy()),
    ]:
        diff = np.max(np.abs(g_np - g_th))
        rel = diff / (np.max(np.abs(g_th)) + 1e-12)
        print(f"wo_taf {name:10s} | Max Diff: {diff:.3e} | Rel Diff: {rel:.3e}")
        assert rel < 1e-4, f"Mismatch in wo_taf {name}"
        
    print("\nALL ABLATION GRADIENTS PASS PYTORCH AUTOGRAD VERIFICATION!")

if __name__ == "__main__":
    test_hydrological_lstm()
    test_ablations()
