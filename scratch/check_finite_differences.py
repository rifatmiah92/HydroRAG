import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath('src'))
from hydrorag_net import HydroRAGNet

def loss_fn(net, X_seq, Z_rag, y_true):
    preds, _, _, _ = net._forward(X_seq, Z_rag)
    # L = 0.5 * mean((preds - y_true)**2)
    diff = preds - y_true
    loss = 0.5 * np.mean(diff ** 2)
    # Note: dL/d(pred_b) = (pred_b - y_b) / B
    # But in HydroRAGNet._backward(total_grad, cache):
    # dW_out = np.dot(Z_fused.T, grad_out) / B
    # which already divides by B!
    # So total_grad passed to _backward should be: (preds - y_true)
    # Then dW_out will be (1/B) sum(Z.T * (preds - y_true)) = dL/dW_out!
    return loss, preds - y_true

def check_finite_differences():
    print("=== Central Finite Difference Check on HydroRAGNet ===")
    B, T, D_in, H, K_dim, D_txt = 4, 6, 8, 12, 6, 16
    rng = np.random.RandomState(123)
    
    X_seq = rng.randn(B, T, D_in).astype(np.float64)
    Z_rag = rng.randn(B, D_txt).astype(np.float64)
    y_true = rng.randn(B).astype(np.float64)
    
    net = HydroRAGNet(input_dim=D_in, hidden_dim=H, key_dim=K_dim, text_dim=D_txt, random_state=123)
    # Ensure float64
    for p in ["W_lstm", "U_lstm", "b_lstm", "W_txt", "b_txt", "W_Q", "W_K", "W_V", "W_out", "b_out"]:
        setattr(net, p, getattr(net, p).astype(np.float64))
    net.gamma = float(net.gamma)
    
    loss, grad_loss = loss_fn(net, X_seq, Z_rag, y_true)
    _, _, _, cache = net._forward(X_seq, Z_rag)
    analytical_grads = net._backward(grad_loss, cache)
    
    eps = 1e-6
    param_list = [
        ("W_out", "dW_out"),
        ("b_out", "db_out"),
        ("gamma", "dgamma"),
        ("W_V", "dW_V"),
        ("W_K", "dW_K"),
        ("W_Q", "dW_Q"),
        ("W_txt", "dW_txt"),
        ("b_txt", "db_txt"),
        ("W_lstm", "dW_lstm"),
        ("U_lstm", "dU_lstm"),
        ("b_lstm", "db_lstm")
    ]
    
    results = []
    for p_name, g_name in param_list:
        p = getattr(net, p_name)
        g_analytical = analytical_grads[g_name]
        
        if np.isscalar(p):
            # scalar gamma
            net.gamma = p + eps
            l_plus, _ = loss_fn(net, X_seq, Z_rag, y_true)
            net.gamma = p - eps
            l_minus, _ = loss_fn(net, X_seq, Z_rag, y_true)
            net.gamma = p # restore
            
            g_num = (l_plus - l_minus) / (2.0 * eps)
            abs_diff = abs(g_analytical - g_num)
            rel_diff = abs_diff / (abs(g_num) + 1e-12)
            results.append((p_name, abs_diff, rel_diff))
            print(f"{p_name:10s} | Numerical: {g_num:+.6e} | Analytical: {g_analytical:+.6e} | Rel Diff: {rel_diff:.3e}")
        else:
            # check a random sample of elements (or all elements if small)
            num_grad = np.zeros_like(p)
            # Sample up to 10 random indices if large, or all if <= 50
            flat_indices = np.random.choice(p.size, min(p.size, 25), replace=False)
            max_rel_diff = 0.0
            max_abs_diff = 0.0
            
            it = np.nditer(p, flags=['multi_index'])
            count = 0
            while not it.finished:
                idx = it.multi_index
                flat_idx = np.ravel_multi_index(idx, p.shape)
                if flat_idx in flat_indices:
                    orig_val = p[idx]
                    p[idx] = orig_val + eps
                    l_plus, _ = loss_fn(net, X_seq, Z_rag, y_true)
                    p[idx] = orig_val - eps
                    l_minus, _ = loss_fn(net, X_seq, Z_rag, y_true)
                    p[idx] = orig_val # restore
                    
                    g_num_val = (l_plus - l_minus) / (2.0 * eps)
                    g_ana_val = g_analytical[idx]
                    abs_d = abs(g_ana_val - g_num_val)
                    rel_d = abs_d / (abs(g_num_val) + 1e-12)
                    max_abs_diff = max(max_abs_diff, abs_d)
                    max_rel_diff = max(max_rel_diff, rel_d)
                it.iternext()
                
            results.append((p_name, max_abs_diff, max_rel_diff))
            status = "PASS" if max_rel_diff < 1e-4 else "FAIL"
            print(f"{p_name:10s} | Max Abs Diff: {max_abs_diff:.3e} | Max Rel Diff: {max_rel_diff:.3e} | Status: {status}")

if __name__ == "__main__":
    check_finite_differences()
