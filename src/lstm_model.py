"""
Module: Standard Hydrological LSTM (Long Short-Term Memory) Baseline
Implementation of Kratzert et al. (2018) benchmark architecture for rainfall-runoff streamflow forecasting.
"""

import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15, 15)))

class HydrologicalLSTM:
    def __init__(self, input_dim=36, hidden_dim=64, num_layers=1, lr=0.01, epochs=35, batch_size=64, random_state=42):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        
        # Initialize weights (Xavier/Glorot initialization)
        np.random.seed(random_state)
        scale = 1.0 / np.sqrt(hidden_dim)
        
        # Combined weights for gates [forget, input, candidate, output] -> 4 * hidden_dim
        self.W = np.random.uniform(-scale, scale, (input_dim, 4 * hidden_dim))
        self.U = np.random.uniform(-scale, scale, (hidden_dim, 4 * hidden_dim))
        self.b = np.zeros((1, 4 * hidden_dim))
        # Forget gate bias initialized to 1.0 (Gers et al., 2000 standard in hydrology)
        self.b[0, :hidden_dim] = 1.0
        
        # Dense output layer
        self.W_out = np.random.uniform(-scale, scale, (hidden_dim, 1))
        self.b_out = np.zeros((1, 1))
        
    def _create_sequences(self, X, seq_len=30, X_history=None):
        N = len(X)
        if N < seq_len and (X_history is None or len(X_history) == 0):
            return np.repeat(X[:, np.newaxis, :], seq_len, axis=1)
        
        if X_history is not None and len(X_history) > 0:
            hist_len = min(len(X_history), seq_len)
            X_full = np.vstack([X_history[-hist_len:], X])
            offset = hist_len
            seqs = []
            for i in range(N):
                end_idx = offset + i + 1
                start_idx = end_idx - seq_len
                chunk = X_full[max(0, start_idx) : end_idx]
                if len(chunk) < seq_len:
                    pad = np.repeat(chunk[:1], seq_len - len(chunk), axis=0)
                    seq = np.vstack([pad, chunk])
                else:
                    seq = chunk
                seqs.append(seq)
            return np.array(seqs)
        else:
            seqs = []
            for i in range(N):
                if i < seq_len:
                    # Pad earlier timesteps with replicated first row
                    pad = np.repeat(X[0:1, :], seq_len - i - 1, axis=0)
                    seq = np.vstack([pad, X[:i+1, :]])
                else:
                    seq = X[i - seq_len + 1 : i + 1, :]
                seqs.append(seq)
            return np.array(seqs) # shape: [N, seq_len, input_dim]
        
    def fit(self, X, y, seq_len=30, X_history=None):
        X_seq = self._create_sequences(X, seq_len=seq_len, X_history=X_history)
        N, T, D = X_seq.shape
        H = self.hidden_dim
        
        # Adam optimizer state variables
        mW, vW = np.zeros_like(self.W), np.zeros_like(self.W)
        mU, vU = np.zeros_like(self.U), np.zeros_like(self.U)
        mb, vb = np.zeros_like(self.b), np.zeros_like(self.b)
        mWo, vWo = np.zeros_like(self.W_out), np.zeros_like(self.W_out)
        mbo, vbo = np.zeros_like(self.b_out), np.zeros_like(self.b_out)
        
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t_step = 0
        
        indices = np.arange(N)
        for epoch in range(self.epochs):
            np.random.shuffle(indices)
            for start_idx in range(0, N, self.batch_size):
                end_idx = min(start_idx + self.batch_size, N)
                batch_idx = indices[start_idx:end_idx]
                B = len(batch_idx)
                
                xb = X_seq[batch_idx] # [B, T, D]
                yb = y[batch_idx].reshape(-1, 1) # [B, 1]
                
                # Forward pass through time
                h = np.zeros((B, H))
                c = np.zeros((B, H))
                
                hs = []
                cs = []
                gates = []
                
                for t in range(T):
                    xt = xb[:, t, :] # [B, D]
                    # Gate preactivations: [B, 4H]
                    z = xt @ self.W + h @ self.U + self.b
                    
                    f = sigmoid(z[:, :H])
                    i = sigmoid(z[:, H:2*H])
                    c_cand = np.tanh(z[:, 2*H:3*H])
                    o = sigmoid(z[:, 3*H:4*H])
                    
                    c = f * c + i * c_cand
                    h = o * np.tanh(c)
                    
                    hs.append(h)
                    cs.append(c)
                    gates.append((f, i, c_cand, o))
                    
                # Final prediction at sequence termination
                y_pred = h @ self.W_out + self.b_out # [B, 1]
                
                # Loss gradient (MSE / Huber)
                dy = (y_pred - yb) / B # [B, 1]
                
                # Output layer gradients
                dWo = h.T @ dy
                dbo = np.sum(dy, axis=0, keepdims=True)
                dh = dy @ self.W_out.T # [B, H]
                dc = np.zeros((B, H))
                
                dW = np.zeros_like(self.W)
                dU = np.zeros_like(self.U)
                db = np.zeros_like(self.b)
                
                # BPTT (Backpropagation through time)
                for t in reversed(range(T)):
                    h_t = hs[t]
                    c_t = cs[t]
                    c_prev = cs[t-1] if t > 0 else np.zeros((B, H))
                    h_prev = hs[t-1] if t > 0 else np.zeros((B, H))
                    f, i, c_cand, o = gates[t]
                    
                    # Backprop into h and c
                    tanh_c = np.tanh(c_t)
                    do = dh * tanh_c * o * (1.0 - o)
                    dc += dh * o * (1.0 - tanh_c**2)
                    
                    df = dc * c_prev * f * (1.0 - f)
                    di = dc * c_cand * i * (1.0 - i)
                    dc_cand = dc * i * (1.0 - c_cand**2)
                    
                    dz = np.hstack([df, di, dc_cand, do]) # [B, 4H]
                    
                    xt = xb[:, t, :]
                    dW += xt.T @ dz
                    dU += h_prev.T @ dz
                    db += np.sum(dz, axis=0, keepdims=True)
                    
                    dh = dz @ self.U.T
                    dc = dc * f
                    
                # Gradient clipping for LSTM stability
                for g in [dW, dU, db, dWo, dbo]:
                    np.clip(g, -1.0, 1.0, out=g)
                    
                # Adam update
                t_step += 1
                for param, grad, m, v in [
                    (self.W, dW, mW, vW),
                    (self.U, dU, mU, vU),
                    (self.b, db, mb, vb),
                    (self.W_out, dWo, mWo, vWo),
                    (self.b_out, dbo, mbo, vbo)
                ]:
                    m[:] = beta1 * m + (1.0 - beta1) * grad
                    v[:] = beta2 * v + (1.0 - beta2) * (grad ** 2)
                    m_hat = m / (1.0 - beta1 ** t_step)
                    v_hat = v / (1.0 - beta2 ** t_step)
                    param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
                    
        return self
        
    def predict(self, X, seq_len=30, X_history=None):
        X_seq = self._create_sequences(X, seq_len=seq_len, X_history=X_history)
        N, T, D = X_seq.shape
        H = self.hidden_dim
        
        h = np.zeros((N, H))
        c = np.zeros((N, H))
        
        for t in range(T):
            xt = X_seq[:, t, :]
            z = xt @ self.W + h @ self.U + self.b
            f = sigmoid(z[:, :H])
            i = sigmoid(z[:, H:2*H])
            c_cand = np.tanh(z[:, 2*H:3*H])
            o = sigmoid(z[:, 3*H:4*H])
            
            c = f * c + i * c_cand
            h = o * np.tanh(c)
            
        y_pred = h @ self.W_out + self.b_out
        return y_pred.flatten()
