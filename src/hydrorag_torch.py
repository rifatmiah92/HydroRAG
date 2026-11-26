"""
Module: HydroRAG PyTorch Reference Implementation
Production-grade, fully differentiable PyTorch neural network architecture for HydroRAG.
Supports:
  1. Complete causal LSTM sequence encoding.
  2. Cross-Modal Temporal Attention Fusion (CM-TAF).
  3. All standard ablation configurations (wo_rag, wo_cm_taf, wo_pinn, pure_lstm).
  4. Composite loss: Smooth Huber + Physics-informed precipitation monotonicity (PINN) + Peak weighting.
  5. Bidirectional weight import/export with NumPy HydroRAGNet.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.situational_retriever import SituationalTextRetriever

class HydroRAGTorch(nn.Module):
    """
    Verified PyTorch Neural Network implementation of HydroRAG.
    """
    def __init__(self, input_dim=40, hidden_dim=64, key_dim=32, text_dim=384,
                 lr=0.01, epochs=25, batch_size=64, random_state=42,
                 use_rag=True, use_cm_taf=True, use_pinn=True,
                 rag_mode="hybrid",
                 lambda_precip=0.20, lambda_peak=0.15, huber_delta=0.25,
                 device=None):
        super(HydroRAGTorch, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.key_dim = key_dim
        self.text_dim = text_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        
        self.use_rag = use_rag
        self.use_cm_taf = use_cm_taf
        self.use_pinn = use_pinn
        self.rag_mode = rag_mode
        self.lambda_precip = lambda_precip
        self.lambda_peak = lambda_peak
        self.huber_delta = huber_delta
        
        self.device = device if device is not None else torch.device("cpu")
        
        torch.manual_seed(random_state)
        scale_lstm = 1.0 / math.sqrt(hidden_dim)
        
        # 1. LSTM Recurrent Weights [forget, input, candidate, output] -> 4 * hidden_dim
        self.W_lstm = nn.Parameter(torch.empty(input_dim, 4 * hidden_dim))
        self.U_lstm = nn.Parameter(torch.empty(hidden_dim, 4 * hidden_dim))
        self.b_lstm = nn.Parameter(torch.zeros(1, 4 * hidden_dim))
        
        nn.init.uniform_(self.W_lstm, -scale_lstm, scale_lstm)
        nn.init.uniform_(self.U_lstm, -scale_lstm, scale_lstm)
        with torch.no_grad():
            self.b_lstm[0, :hidden_dim] = 1.0  # Forget gate bias = 1.0
            
        # 2. Text projection head (Z_RAG in R^{B x hidden_dim})
        scale_txt = 1.0 / math.sqrt(text_dim)
        self.W_txt = nn.Parameter(torch.empty(text_dim, hidden_dim))
        self.b_txt = nn.Parameter(torch.zeros(1, hidden_dim))
        nn.init.uniform_(self.W_txt, -scale_txt, scale_txt)
        
        # 3. CM-TAF Cross-Modal Temporal Attention Projections
        scale_att = 1.0 / math.sqrt(key_dim)
        self.W_Q = nn.Parameter(torch.empty(hidden_dim, key_dim))
        self.W_K = nn.Parameter(torch.empty(hidden_dim, key_dim))
        self.W_V = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        nn.init.uniform_(self.W_Q, -scale_att, scale_att)
        nn.init.uniform_(self.W_K, -scale_att, scale_att)
        nn.init.uniform_(self.W_V, -scale_att, scale_att)
        
        # Linear projection for naive concatenation ablation
        self.W_concat = nn.Parameter(torch.empty(2 * hidden_dim, hidden_dim))
        self.b_concat = nn.Parameter(torch.zeros(1, hidden_dim))
        nn.init.uniform_(self.W_concat, -scale_lstm, scale_lstm)
        
        # 4. Gated residual scalar gamma
        self.gamma = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        
        # 5. LayerNorm without affine parameters (to match manual implementation exactly)
        self.layer_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-5)
        
        # 6. Output Readout
        scale_out = 1.0 / math.sqrt(hidden_dim)
        self.W_out = nn.Parameter(torch.empty(hidden_dim, 1))
        self.b_out = nn.Parameter(torch.zeros(1, 1))
        nn.init.uniform_(self.W_out, -scale_out, scale_out)
        
        self.last_attention_weights = None
        self.to(self.device)

    def forward_lstm(self, X_seq):
        """
        Unrolls LSTM recurrence over T timesteps using explicit gate activations.
        Matches exact gate ordering: [f, i, c_cand, o].
        """
        B, T, D = X_seq.shape
        H = self.hidden_dim
        
        h = torch.zeros(B, H, dtype=X_seq.dtype, device=X_seq.device)
        c = torch.zeros(B, H, dtype=X_seq.dtype, device=X_seq.device)
        
        Z_TS_list = []
        for t in range(T):
            xt = X_seq[:, t, :]
            gates = xt @ self.W_lstm + h @ self.U_lstm + self.b_lstm
            f = torch.sigmoid(gates[:, :H])
            i = torch.sigmoid(gates[:, H:2*H])
            c_cand = torch.tanh(gates[:, 2*H:3*H])
            o = torch.sigmoid(gates[:, 3*H:])
            
            c = f * c + i * c_cand
            h = o * torch.tanh(c)
            Z_TS_list.append(h)
            
        Z_TS = torch.stack(Z_TS_list, dim=1) # [B, T, H]
        h_T = h
        return Z_TS, h_T

    def forward(self, X_seq, Z_rag_batch):
        """
        Forward pass through LSTM + CM-TAF / Ablations + LayerNorm + Readout.
        """
        B, T = X_seq.shape[0], X_seq.shape[1]
        Z_TS, h_T = self.forward_lstm(X_seq)
        
        if self.use_rag and self.use_cm_taf:
            # Full Multimodal CM-TAF
            Z_RAG_pre = Z_rag_batch @ self.W_txt + self.b_txt
            Z_RAG = torch.relu(Z_RAG_pre)
            
            Q = Z_RAG @ self.W_Q # [B, key_dim]
            K = Z_TS @ self.W_K # [B, T, key_dim]
            scores = torch.sum(K * Q.unsqueeze(1), dim=-1) / math.sqrt(self.key_dim) # [B, T]
            
            A = torch.softmax(scores, dim=-1) # [B, T]
            self.last_attention_weights = A.detach().cpu().numpy()
            
            V = Z_TS @ self.W_V # [B, T, H]
            C = torch.sum(A.unsqueeze(-1) * V, dim=1) # [B, H]
            
            u = h_T + self.gamma * C
            Z_fused = self.layer_norm(u)
            
        elif (not self.use_rag) and self.use_cm_taf:
            # w/o RAG: Temporal telemetry self-attention
            Q = h_T @ self.W_Q # [B, key_dim]
            K = Z_TS @ self.W_K # [B, T, key_dim]
            scores = torch.sum(K * Q.unsqueeze(1), dim=-1) / math.sqrt(self.key_dim)
            
            A = torch.softmax(scores, dim=-1)
            self.last_attention_weights = A.detach().cpu().numpy()
            
            V = Z_TS @ self.W_V
            C = torch.sum(A.unsqueeze(-1) * V, dim=1)
            
            u = h_T + self.gamma * C
            Z_fused = self.layer_norm(u)
            
        elif self.use_rag and (not self.use_cm_taf):
            # w/o CM-TAF: Naive feature concatenation
            Z_RAG_pre = Z_rag_batch @ self.W_txt + self.b_txt
            Z_RAG = torch.relu(Z_RAG_pre)
            
            concat_input = torch.cat([h_T, Z_RAG], dim=-1) # [B, 2H]
            u = concat_input @ self.W_concat + self.b_concat
            Z_fused = self.layer_norm(u)
            
            self.last_attention_weights = np.ones((B, T), dtype=np.float32) / T
            
        else:
            # Pure LSTM baseline
            u = h_T
            Z_fused = self.layer_norm(u)
            self.last_attention_weights = np.ones((B, T), dtype=np.float32) / T
            
        y_pred = Z_fused @ self.W_out + self.b_out # [B, 1]
        return y_pred.squeeze(-1)

    def compute_composite_loss(self, y_pred, y_true, p_batch, y_85):
        """
        Computes composite loss:
          L = L_Huber + lambda_precip * L_PINN + lambda_peak * L_Peak
        """
        err = y_pred - y_true
        abs_err = torch.abs(err)
        delta = self.huber_delta
        
        # 1. Huber loss
        huber_loss = torch.where(abs_err <= delta, 0.5 * (err ** 2), delta * (abs_err - 0.5 * delta))
        loss = torch.mean(huber_loss)
        
        # 2. Physics precipitation monotonicity loss
        if self.use_pinn:
            # Condition: Precipitation > 25 mm/d and predicted stage < observed stage
            pinn_mask = (p_batch > 25.0) & (y_pred < y_true)
            if torch.any(pinn_mask):
                pinn_penalty = (y_true - y_pred) ** 2 * (p_batch / 50.0)
                loss = loss + self.lambda_precip * torch.mean(torch.where(pinn_mask, pinn_penalty, torch.zeros_like(pinn_penalty)))
                
        # 3. Peak crest loss weighting
        peak_mask = y_true > y_85
        if torch.any(peak_mask):
            peak_loss = err ** 2
            loss = loss + self.lambda_peak * torch.mean(torch.where(peak_mask, peak_loss, torch.zeros_like(peak_loss)))
            
        return loss

    def _create_sequences(self, X, seq_len=30, X_history=None):
        N, D = X.shape
        X_seq = np.zeros((N, seq_len, D), dtype=np.float32)
        if X_history is not None and len(X_history) > 0:
            hist_len = min(len(X_history), seq_len)
            X_full = np.vstack([X_history[-hist_len:], X])
            offset = hist_len
            for i in range(N):
                end_idx = offset + i + 1
                start_idx = end_idx - seq_len
                chunk = X_full[max(0, start_idx) : end_idx]
                if len(chunk) < seq_len:
                    pad = np.repeat(chunk[:1], seq_len - len(chunk), axis=0)
                    X_seq[i] = np.vstack([pad, chunk])
                else:
                    X_seq[i] = chunk
        else:
            for i in range(N):
                start = max(0, i - seq_len + 1)
                chunk = X[start : i + 1]
                pad_len = seq_len - len(chunk)
                if pad_len > 0:
                    pad = np.repeat(chunk[:1], pad_len, axis=0)
                    X_seq[i] = np.vstack([pad, chunk])
                else:
                    X_seq[i] = chunk
        return X_seq

    def fit(self, X, y, dates, basin_name, precip_series=None, seq_len=30, X_history=None):
        """
        Trains model using Adam optimizer.
        """
        retriever = SituationalTextRetriever(mode=self.rag_mode, emb_dim=self.text_dim)
        X_seq = self._create_sequences(X, seq_len=seq_len, X_history=X_history)
        N = len(X)
        
        Z_rag_all = np.zeros((N, self.text_dim), dtype=np.float32)
        if self.use_rag:
            for idx in range(N):
                dt = dates[idx] if idx < len(dates) else "2023-01-01"
                Z_rag_all[idx] = retriever.retrieve_context(dt, basin_name)
                
        y_arr = np.array(y, dtype=np.float32)
        p_arr = np.array(precip_series, dtype=np.float32) if precip_series is not None else np.zeros(N, dtype=np.float32)
        y_85 = float(np.quantile(y_arr, 0.85))
        
        optimizer = optim.Adam(self.parameters(), lr=self.lr, betas=(0.9, 0.999), eps=1e-8)
        
        rng = np.random.RandomState(self.random_state)
        self.train()
        
        for epoch in range(self.epochs):
            perm = rng.permutation(N)
            for start in range(0, N, self.batch_size):
                b_idx = perm[start : start + self.batch_size]
                if len(b_idx) < 4:
                    continue
                    
                X_b = torch.tensor(X_seq[b_idx], dtype=torch.float32, device=self.device)
                Z_b = torch.tensor(Z_rag_all[b_idx], dtype=torch.float32, device=self.device)
                y_b = torch.tensor(y_arr[b_idx], dtype=torch.float32, device=self.device)
                p_b = torch.tensor(p_arr[b_idx], dtype=torch.float32, device=self.device)
                
                optimizer.zero_grad()
                preds = self.forward(X_b, Z_b)
                loss = self.compute_composite_loss(preds, y_b, p_b, y_85)
                loss.backward()
                
                # Gradient clipping to match NumPy implementation
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
                optimizer.step()
                
        return self

    def predict(self, X, dates=None, basin_name="general", seq_len=30, X_history=None, Z_rag_override=None):
        """
        Generates stage forecasts.
        """
        X_seq = self._create_sequences(X, seq_len=seq_len, X_history=X_history)
        N = len(X)
        
        if Z_rag_override is not None:
            Z_rag_all = np.array(Z_rag_override, dtype=np.float32)
        else:
            retriever = SituationalTextRetriever(mode=self.rag_mode, emb_dim=self.text_dim)
            Z_rag_all = np.zeros((N, self.text_dim), dtype=np.float32)
            if self.use_rag:
                for idx in range(N):
                    dt = dates[idx] if (dates is not None and idx < len(dates)) else "2023-01-01"
                    Z_rag_all[idx] = retriever.retrieve_context(dt, basin_name)
                
        self.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X_seq, dtype=torch.float32, device=self.device)
            Z_tensor = torch.tensor(Z_rag_all, dtype=torch.float32, device=self.device)
            preds = self.forward(X_tensor, Z_tensor)
            
        return preds.cpu().numpy()

    def get_attention_weights(self, X_sample, dates=None, basin_name="general"):
        self.predict(X_sample, dates=dates, basin_name=basin_name)
        return self.last_attention_weights

    def load_from_numpy(self, np_model):
        """Copies weights from NumPy HydroRAGNet instance."""
        with torch.no_grad():
            self.W_lstm.copy_(torch.from_numpy(np_model.W_lstm))
            self.U_lstm.copy_(torch.from_numpy(np_model.U_lstm))
            self.b_lstm.copy_(torch.from_numpy(np_model.b_lstm))
            
            self.W_txt.copy_(torch.from_numpy(np_model.W_txt))
            self.b_txt.copy_(torch.from_numpy(np_model.b_txt))
            
            self.W_Q.copy_(torch.from_numpy(np_model.W_Q))
            self.W_K.copy_(torch.from_numpy(np_model.W_K))
            self.W_V.copy_(torch.from_numpy(np_model.W_V))
            
            self.W_concat.copy_(torch.from_numpy(np_model.W_concat))
            self.b_concat.copy_(torch.from_numpy(np_model.b_concat))
            
            self.gamma.copy_(torch.tensor(float(np_model.gamma)))
            
            self.W_out.copy_(torch.from_numpy(np_model.W_out))
            self.b_out.copy_(torch.from_numpy(np_model.b_out))

    def export_to_numpy(self, np_model):
        """Copies weights to NumPy HydroRAGNet instance."""
        with torch.no_grad():
            np_model.W_lstm = self.W_lstm.cpu().numpy().copy()
            np_model.U_lstm = self.U_lstm.cpu().numpy().copy()
            np_model.b_lstm = self.b_lstm.cpu().numpy().copy()
            
            np_model.W_txt = self.W_txt.cpu().numpy().copy()
            np_model.b_txt = self.b_txt.cpu().numpy().copy()
            
            np_model.W_Q = self.W_Q.cpu().numpy().copy()
            np_model.W_K = self.W_K.cpu().numpy().copy()
            np_model.W_V = self.W_V.cpu().numpy().copy()
            
            np_model.W_concat = self.W_concat.cpu().numpy().copy()
            np_model.b_concat = self.b_concat.cpu().numpy().copy()
            
            np_model.gamma = float(self.gamma.cpu().numpy())
            
            np_model.W_out = self.W_out.cpu().numpy().copy()
            np_model.b_out = self.b_out.cpu().numpy().copy()
