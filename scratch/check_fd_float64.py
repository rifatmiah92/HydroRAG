import sys
import os
import numpy as np

# Create a float64 copy of HydroRAGNet to test finite differences without float32 truncation
sys.path.insert(0, os.path.abspath('src'))
from hydrorag_net import HydroRAGNet, layer_norm_forward, layer_norm_backward, sigmoid

class HydroRAGNet64(HydroRAGNet):
    def _forward_lstm(self, X_seq):
        B, T, D = X_seq.shape
        H = self.hidden_dim
        dtype = X_seq.dtype
        h = np.zeros((B, H), dtype=dtype)
        c = np.zeros((B, H), dtype=dtype)
        Z_TS = np.zeros((B, T, H), dtype=dtype)
        cache_steps = []
        for t in range(T):
            x_t = X_seq[:, t, :]
            gates = np.dot(x_t, self.W_lstm) + np.dot(h, self.U_lstm) + self.b_lstm
            f = 1.0 / (1.0 + np.exp(-np.clip(gates[:, :H], -15.0, 15.0)))
            i = 1.0 / (1.0 + np.exp(-np.clip(gates[:, H:2*H], -15.0, 15.0)))
            c_cand = np.tanh(gates[:, 2*H:3*H])
            o = 1.0 / (1.0 + np.exp(-np.clip(gates[:, 3*H:], -15.0, 15.0)))
            c_next = f * c + i * c_cand
            tanh_c = np.tanh(c_next)
            h_next = o * tanh_c
            Z_TS[:, t, :] = h_next
            cache_steps.append((x_t, h, c, f, i, c_cand, o, c_next, tanh_c))
            h = h_next
            c = c_next
        return Z_TS, h, cache_steps

    def _backward(self, total_grad, cache):
        B = total_grad.shape[0]
        H = self.hidden_dim
        T = cache["X_seq"].shape[1]
        dtype = cache["X_seq"].dtype
        
        Z_fused = cache["Z_fused"]
        grad_out = total_grad[:, np.newaxis]
        
        dW_out = np.dot(Z_fused.T, grad_out) / B
        db_out = np.mean(grad_out, axis=0, keepdims=True)
        dZ_fused = np.dot(grad_out, self.W_out.T)
        
        dZ_TS = np.zeros_like(cache["Z_TS"], dtype=dtype)
        dh_T = np.zeros((B, H), dtype=dtype)
        
        att = cache["att_cache"]
        Z_RAG_pre, Z_RAG, Q, K, V, scores, A, C, u, mean_ln, var_ln, std_ln = att
        
        du = layer_norm_backward(dZ_fused, (u - mean_ln) / std_ln, std_ln)
        dgamma = float(np.mean(np.sum(du * C, axis=-1)))
        dh_T += du
        dC = du * self.gamma
        
        dV = dC[:, np.newaxis, :] * A[:, :, np.newaxis]
        dA = np.sum(dC[:, np.newaxis, :] * V, axis=-1)
        sum_dA_A = np.sum(dA * A, axis=-1, keepdims=True)
        dscores = A * (dA - sum_dA_A)
        
        scale = 1.0 / np.sqrt(self.key_dim)
        dK = (dscores[:, :, np.newaxis] * Q[:, np.newaxis, :]) * scale
        dQ = np.sum(dscores[:, :, np.newaxis] * K, axis=1) * scale
        
        dW_V = np.sum(np.matmul(cache["Z_TS"].transpose(0, 2, 1), dV), axis=0) / B
        dW_K = np.sum(np.matmul(cache["Z_TS"].transpose(0, 2, 1), dK), axis=0) / B
        dW_Q = np.dot(Z_RAG.T, dQ) / B
        
        dZ_TS += np.matmul(dV, self.W_V.T)
        dZ_TS += np.matmul(dK, self.W_K.T)
        
        dZ_RAG = np.dot(dQ, self.W_Q.T)
        dZ_RAG_pre = dZ_RAG * (Z_RAG_pre > 0.0)
        dW_txt = np.dot(cache["Z_rag_batch"].T, dZ_RAG_pre) / B
        db_txt = np.mean(dZ_RAG_pre, axis=0, keepdims=True)
        
        dZ_TS[:, -1, :] += dh_T
        
        dW_lstm = np.zeros_like(self.W_lstm, dtype=dtype)
        dU_lstm = np.zeros_like(self.U_lstm, dtype=dtype)
        db_lstm = np.zeros_like(self.b_lstm, dtype=dtype)
        
        dh_next = np.zeros((B, H), dtype=dtype)
        dc_next = np.zeros((B, H), dtype=dtype)
        
        lstm_cache = cache["lstm_cache"]
        for t in reversed(range(T)):
            x_t, h_prev, c_prev, f, i, c_cand, o, c_curr, tanh_c = lstm_cache[t]
            dh = dZ_TS[:, t, :] + dh_next
            do = dh * tanh_c * o * (1.0 - o)
            dc = dc_next + dh * o * (1.0 - tanh_c**2)
            df = dc * c_prev * f * (1.0 - f)
            di = dc * c_cand * i * (1.0 - i)
            dc_cand = dc * i * (1.0 - c_cand**2)
            dgates = np.concatenate([df, di, dc_cand, do], axis=-1)
            dW_lstm += np.dot(x_t.T, dgates) / B
            dU_lstm += np.dot(h_prev.T, dgates) / B
            db_lstm += np.mean(dgates, axis=0, keepdims=True)
            dh_next = np.dot(dgates, self.U_lstm.T)
            dc_next = dc * f
            
        return {
            "dW_out": dW_out, "db_out": db_out, "dgamma": dgamma,
            "dW_Q": dW_Q, "dW_K": dW_K, "dW_V": dW_V,
            "dW_txt": dW_txt, "db_txt": db_txt,
            "dW_lstm": dW_lstm, "dU_lstm": dU_lstm, "db_lstm": db_lstm
        }

def loss_fn(net, X_seq, Z_rag, y_true):
    preds, _, _, _ = net._forward(X_seq, Z_rag)
    diff = preds - y_true
    loss = 0.5 * np.mean(diff ** 2)
    return loss, preds - y_true

def check_fd():
    B, T, D_in, H, K_dim, D_txt = 4, 6, 8, 12, 6, 16
    rng = np.random.RandomState(123)
    X_seq = rng.randn(B, T, D_in).astype(np.float64)
    Z_rag = rng.randn(B, D_txt).astype(np.float64)
    y_true = rng.randn(B).astype(np.float64)
    
    net = HydroRAGNet64(input_dim=D_in, hidden_dim=H, key_dim=K_dim, text_dim=D_txt, random_state=123)
    for p in ["W_lstm", "U_lstm", "b_lstm", "W_txt", "b_txt", "W_Q", "W_K", "W_V", "W_out", "b_out"]:
        setattr(net, p, getattr(net, p).astype(np.float64))
    net.gamma = float(net.gamma)
    
    loss, grad_loss = loss_fn(net, X_seq, Z_rag, y_true)
    _, _, _, cache = net._forward(X_seq, Z_rag)
    analytical_grads = net._backward(grad_loss, cache)
    
    eps = 1e-6
    param_list = [
        ("W_out", "dW_out"), ("b_out", "db_out"), ("gamma", "dgamma"),
        ("W_V", "dW_V"), ("W_K", "dW_K"), ("W_Q", "dW_Q"),
        ("W_txt", "dW_txt"), ("b_txt", "db_txt"),
        ("W_lstm", "dW_lstm"), ("U_lstm", "dU_lstm"), ("b_lstm", "db_lstm")
    ]
    
    for p_name, g_name in param_list:
        p = getattr(net, p_name)
        g_analytical = analytical_grads[g_name]
        if np.isscalar(p):
            net.gamma = p + eps
            l_plus, _ = loss_fn(net, X_seq, Z_rag, y_true)
            net.gamma = p - eps
            l_minus, _ = loss_fn(net, X_seq, Z_rag, y_true)
            net.gamma = p
            g_num = (l_plus - l_minus) / (2.0 * eps)
            rel_diff = abs(g_analytical - g_num) / (abs(g_num) + 1e-12)
            print(f"{p_name:10s} | Numerical: {g_num:+.6e} | Analytical: {g_analytical:+.6e} | Rel Diff: {rel_diff:.3e}")
        else:
            flat_indices = np.random.choice(p.size, min(p.size, 20), replace=False)
            max_rel_diff, max_abs_diff = 0.0, 0.0
            it = np.nditer(p, flags=['multi_index'])
            while not it.finished:
                idx = it.multi_index
                flat_idx = np.ravel_multi_index(idx, p.shape)
                if flat_idx in flat_indices:
                    orig_val = p[idx]
                    p[idx] = orig_val + eps
                    l_plus, _ = loss_fn(net, X_seq, Z_rag, y_true)
                    p[idx] = orig_val - eps
                    l_minus, _ = loss_fn(net, X_seq, Z_rag, y_true)
                    p[idx] = orig_val
                    g_num_val = (l_plus - l_minus) / (2.0 * eps)
                    g_ana_val = g_analytical[idx]
                    abs_d = abs(g_ana_val - g_num_val)
                    rel_d = abs_d / (abs(g_num_val) + 1e-12)
                    max_abs_diff = max(max_abs_diff, abs_d)
                    max_rel_diff = max(max_rel_diff, rel_d)
                it.iternext()
            status = "PASS" if max_rel_diff < 1e-4 else "FAIL"
            print(f"{p_name:10s} | Max Abs Diff: {max_abs_diff:.3e} | Max Rel Diff: {max_rel_diff:.3e} | Status: {status}")

if __name__ == "__main__":
    check_fd()
