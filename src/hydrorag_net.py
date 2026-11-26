"""
Module: HydroRAG Neural Network Architecture
Rigorous end-to-end implementation of the multimodal, retrieval-augmented,
physics-informed hydrological forecasting architecture:
  1. Situational Text Retrieval with TF-IDF / BM25 term weighting and date filtering.
  2. LSTM Sequence Encoder with complete Backpropagation Through Time (BPTT).
  3. Cross-Modal Temporal Attention Fusion (CM-TAF) with fully learned projections:
     Q = Z_RAG W_Q,  K = Z_TS W_K,  V = Z_TS W_V
     A = softmax(Q K^T / sqrt(d_k)) in R^{B x T}
     C = sum_t (A_t V_t) in R^{B x d_h}
     Z_fused = LayerNorm(h_T + gamma * C)
  4. End-to-end analytical gradient propagation with Adam optimizer for ALL parameters:
     {W_lstm, U_lstm, b_lstm, W_txt, b_txt, W_Q, W_K, W_V, gamma, W_out, b_out}.
  5. Distinct, mathematically verified ablation pathways.
"""

import os
import re
import numpy as np
import pandas as pd

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))

def layer_norm_forward(x, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    std = np.sqrt(var + eps)
    x_norm = (x - mean) / std
    return x_norm, mean, var, std

def layer_norm_backward(dout, x_norm, std):
    N, D = dout.shape
    dx_norm = dout
    dvar = np.sum(dx_norm * x_norm * -0.5 / (std**2), axis=-1, keepdims=True)
    dmean = np.sum(dx_norm * -1.0 / std, axis=-1, keepdims=True)
    dx = (dx_norm / std) + (dvar * 2.0 * x_norm * std / D) + (dmean / D)
    return dx

class SituationalTextRetriever:
    """
    Causal, Hybrid Dense-Sparse Situational Disaster Bulletin Retrieval Engine.
    Implements Equations (1)-(3) of the HydroRAG architecture.
    """
    def __init__(self,
                 bulletin_csv="datasets/disaster_text_rag/global_flood_disaster_bulletins.csv",
                 bulletin_embeddings_npy="datasets/disaster_text_rag/disaster_bulletin_embeddings_minilm_384.npy",
                 query_embeddings_npy="datasets/disaster_text_rag/disaster_query_embeddings_minilm_384.npy",
                 emb_dim=384,
                 bm25_k1=1.5,
                 bm25_b=0.75,
                 lambda_r=0.40,
                 top_k=3,
                 mode="hybrid"):
        self.emb_dim = emb_dim
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.lambda_r = lambda_r
        self.top_k = top_k
        self.mode = mode
        
        self.bulletins = []
        self.bulletin_embeddings = None
        self.query_embeddings = None
        self.audit_log = []
        
        # Resolve relative paths
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        def resolve(p):
            if os.path.isabs(p):
                return p
            p_base = os.path.join(base_dir, p)
            if os.path.exists(p_base):
                return p_base
            return p

        b_csv = resolve(bulletin_csv)
        b_npy = resolve(bulletin_embeddings_npy)
        q_npy = resolve(query_embeddings_npy)
        
        # 1. Load bulletins
        if os.path.exists(b_csv):
            df = pd.read_csv(b_csv)
            for idx, r in df.iterrows():
                self.bulletins.append({
                    "index": int(idx),
                    "id": str(r["id"]),
                    "date": pd.to_datetime(r["date"]),
                    "region": str(r["region"]).lower(),
                    "basin": str(r["basin"]).lower(),
                    "text": str(r["summary_text"]),
                    "tokens": self._tokenize(str(r["summary_text"]))
                })
                
        # 2. Load 384-dimensional pretrained dense embeddings
        if os.path.exists(b_npy):
            self.bulletin_embeddings = np.load(b_npy).astype(np.float32)
            norms = np.linalg.norm(self.bulletin_embeddings, axis=1, keepdims=True)
            norms[norms < 1e-6] = 1.0
            self.bulletin_embeddings /= norms
            self.emb_dim = self.bulletin_embeddings.shape[1]
        else:
            self.bulletin_embeddings = np.zeros((len(self.bulletins), self.emb_dim), dtype=np.float32)

        # 3. Load precomputed query embeddings
        if os.path.exists(q_npy):
            self.query_embeddings = np.load(q_npy).astype(np.float32)
        else:
            self.query_embeddings = None

        self.basin_query_map = {
            "ohio": 0,
            "colorado": 1,
            "rhine": 2,
            "brahmaputra": 3,
            "parana": 4,
            "general": 5
        }

    @staticmethod
    def _tokenize(text):
        """Lowercase alphabetic tokenizer."""
        return re.findall(r'[a-zA-Z]+', text.lower())

    def _matches_basin(self, doc_basin, basin_name):
        b_low = basin_name.lower()
        d_low = doc_basin.lower()
        for key in ['brahmaputra', 'rhine', 'parana', 'ohio', 'colorado']:
            if key in b_low and key in d_low:
                return True
        return False

    def _get_query_embedding(self, basin_name):
        """Retrieves authentic 384-dimensional query embedding for the forecast basin."""
        b_low = basin_name.lower()
        idx = 5  # default general
        for k, i in self.basin_query_map.items():
            if k in b_low:
                idx = i
                break
        if self.query_embeddings is not None and idx < len(self.query_embeddings):
            return self.query_embeddings[idx]
        v = np.ones(self.emb_dim, dtype=np.float32)
        return v / np.linalg.norm(v)

    def _compute_bm25_scores(self, query_tokens, candidate_docs):
        """
        Computes Okapi BM25 scores strictly over the candidate documents
        available at forecast time (zero future IDF leakage).
        """
        N = len(candidate_docs)
        if N == 0:
            return np.array([])

        doc_lens = np.array([len(d["tokens"]) for d in candidate_docs], dtype=np.float32)
        avgdl = float(np.mean(doc_lens)) if N > 0 else 1.0

        df_counts = {}
        for d in candidate_docs:
            unique_words = set(d["tokens"])
            for w in unique_words:
                df_counts[w] = df_counts.get(w, 0) + 1

        scores = np.zeros(N, dtype=np.float32)
        k1 = self.bm25_k1
        b = self.bm25_b

        for q_term in query_tokens:
            if q_term not in df_counts:
                continue
            n_q = df_counts[q_term]
            idf = np.log((N - n_q + 0.5) / (n_q + 0.5) + 1.0)
            
            for i, d in enumerate(candidate_docs):
                f_qd = float(d["tokens"].count(q_term))
                if f_qd > 0:
                    numerator = f_qd * (k1 + 1.0)
                    denominator = f_qd + k1 * (1.0 - b + b * (doc_lens[i] / (avgdl + 1e-6)))
                    scores[i] += idf * (numerator / denominator)

        return scores

    def retrieve_context(self, current_date, basin_name, log_retrieval=False):
        """
        Retrieves and computes hybrid dense-sparse situational context vector Z_RAG
        under strict causal timestamp filtering (timestamp < current_date).
        """
        if self.mode == "none":
            return np.zeros(self.emb_dim, dtype=np.float32)

        curr_dt = pd.to_datetime(current_date)
        
        # 1. Causal Timestamp Filter (Equation 2)
        valid = [b for b in self.bulletins if b["date"] < curr_dt and self._matches_basin(b["basin"], basin_name)]
        if not valid:
            valid = [b for b in self.bulletins if b["date"] < curr_dt]
            
        if not valid:
            if log_retrieval:
                self.audit_log.append({
                    "date": str(current_date),
                    "basin": basin_name,
                    "retrieved_count": 0,
                    "documents": []
                })
            return np.zeros(self.emb_dim, dtype=np.float32)

        # 2. Situational Query Formulation
        query_text = f"flood warning surge river stage crest danger precipitation {basin_name}"
        query_tokens = self._tokenize(query_text)
        q_emb = self._get_query_embedding(basin_name)

        # 3. Dense Cosine Similarities
        valid_indices = [d["index"] for d in valid]
        doc_embs = self.bulletin_embeddings[valid_indices]
        dense_scores = np.dot(doc_embs, q_emb)
        dense_norm = np.clip((dense_scores + 1.0) / 2.0, 0.0, 1.0)

        # 4. Sparse Okapi BM25 Scores
        bm25_raw = self._compute_bm25_scores(query_tokens, valid)
        if len(bm25_raw) > 0 and bm25_raw.max() > 0:
            bm25_norm = bm25_raw / (bm25_raw.max() + 1e-6)
        else:
            bm25_norm = np.zeros(len(valid), dtype=np.float32)

        # 5. Hybrid Scoring & Mode Selection (Equation 1)
        if self.mode == "bm25":
            final_scores = bm25_norm
        elif self.mode == "dense":
            final_scores = dense_norm
        elif self.mode == "recency":
            final_scores = np.linspace(0.1, 1.0, len(valid), dtype=np.float32)
        else:  # "hybrid"
            final_scores = self.lambda_r * bm25_norm + (1.0 - self.lambda_r) * dense_norm

        # 6. Top-K Selection
        k = min(self.top_k, len(valid))
        top_indices = np.argsort(-final_scores)[:k]
        
        selected_docs = [valid[i] for i in top_indices]
        selected_embs = doc_embs[top_indices]
        selected_scores = final_scores[top_indices]

        # 7. Latent Context Projection (Equation 3 aggregation)
        if len(selected_embs) > 0:
            context_vec = np.mean(selected_embs, axis=0)
            norm = np.linalg.norm(context_vec)
            if norm > 1e-6:
                context_vec /= norm
        else:
            context_vec = np.zeros(self.emb_dim, dtype=np.float32)

        # 8. Audit Logging
        if log_retrieval:
            doc_logs = []
            for i, doc in enumerate(selected_docs):
                doc_logs.append({
                    "id": doc["id"],
                    "date": doc["date"].strftime("%Y-%m-%d"),
                    "basin": doc["basin"],
                    "bm25_score": round(float(bm25_norm[top_indices[i]]), 4),
                    "dense_score": round(float(dense_norm[top_indices[i]]), 4),
                    "hybrid_score": round(float(selected_scores[i]), 4),
                    "text": doc["text"][:120] + "..."
                })
            self.audit_log.append({
                "date": str(current_date),
                "basin": basin_name,
                "retrieved_count": len(selected_docs),
                "documents": doc_logs
            })

        return context_vec.astype(np.float32)

class HydroRAGNet:
    """
    True HydroRAG Deep Learning Model:
    Complete LSTM Sequence Encoder + CM-TAF Cross-Modal Temporal Attention + Physics Regularizer.
    All parameters are end-to-end differentiable and updated via Adam optimizer.
    """
    def __init__(self, input_dim=40, hidden_dim=64, key_dim=32, text_dim=384,
                 lr=0.01, epochs=25, batch_size=64, random_state=42,
                 use_rag=True, use_cm_taf=True, use_pinn=True,
                 rag_mode="hybrid",
                 lambda_precip=0.20, lambda_peak=0.15, huber_delta=0.25):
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
        
        self.rng = np.random.RandomState(random_state)
        rng = self.rng
        scale_lstm = 1.0 / np.sqrt(hidden_dim)
        
        # 1. LSTM Recurrent Weights [forget, input, candidate, output] -> 4 * hidden_dim
        self.W_lstm = rng.uniform(-scale_lstm, scale_lstm, (input_dim, 4 * hidden_dim)).astype(np.float32)
        self.U_lstm = rng.uniform(-scale_lstm, scale_lstm, (hidden_dim, 4 * hidden_dim)).astype(np.float32)
        self.b_lstm = np.zeros((1, 4 * hidden_dim), dtype=np.float32)
        self.b_lstm[0, :hidden_dim] = 1.0 # Forget gate bias = 1.0
        
        # 2. Text projection head (Z_RAG in R^{B x hidden_dim})
        scale_txt = 1.0 / np.sqrt(text_dim)
        self.W_txt = rng.uniform(-scale_txt, scale_txt, (text_dim, hidden_dim)).astype(np.float32)
        self.b_txt = np.zeros((1, hidden_dim), dtype=np.float32)
        
        # 3. CM-TAF Cross-Modal Temporal Attention Projections
        scale_att = 1.0 / np.sqrt(key_dim)
        self.W_Q = rng.uniform(-scale_att, scale_att, (hidden_dim, key_dim)).astype(np.float32)
        self.W_K = rng.uniform(-scale_att, scale_att, (hidden_dim, key_dim)).astype(np.float32)
        self.W_V = rng.uniform(-scale_att, scale_att, (hidden_dim, hidden_dim)).astype(np.float32)
        
        # Linear projection for naive concatenation ablation
        self.W_concat = rng.uniform(-scale_lstm, scale_lstm, (2 * hidden_dim, hidden_dim)).astype(np.float32)
        self.b_concat = np.zeros((1, hidden_dim), dtype=np.float32)
        
        # 4. Gated residual scalar gamma
        self.gamma = float(0.15)
        
        # 5. Output readout
        scale_out = 1.0 / np.sqrt(hidden_dim)
        self.W_out = rng.uniform(-scale_out, scale_out, (hidden_dim, 1)).astype(np.float32)
        self.b_out = np.zeros((1, 1), dtype=np.float32)
        
        self.last_attention_weights = None
        
        # Adam Optimizer Moment States
        self.m = {}
        self.v = {}
        self.t_step = 0

    def _create_sequences(self, X, seq_len=30, X_history=None):
        """
        Creates sliding window sequences of length seq_len for recurrent input.
        If X_history is provided (antecedent historical data immediately preceding X),
        uses genuine preceding observations to form the warm-up windows rather than
        repetition/padding, strictly preventing artificial discontinuity and future leakage.
        """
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

    def _forward_lstm(self, X_seq):
        """Standard LSTM forward pass across T timesteps."""
        B, T, D = X_seq.shape
        H = self.hidden_dim
        dtype = X_seq.dtype
        
        h = np.zeros((B, H), dtype=dtype)
        c = np.zeros((B, H), dtype=dtype)
        
        Z_TS = np.zeros((B, T, H), dtype=dtype)
        cache_steps = []
        
        for t in range(T):
            x_t = X_seq[:, t, :] # [B, D]
            gates = np.dot(x_t, self.W_lstm) + np.dot(h, self.U_lstm) + self.b_lstm # [B, 4H]
            
            f = sigmoid(gates[:, :H])
            i = sigmoid(gates[:, H:2*H])
            c_cand = np.tanh(gates[:, 2*H:3*H])
            o = sigmoid(gates[:, 3*H:])
            
            c_next = f * c + i * c_cand
            tanh_c = np.tanh(c_next)
            h_next = o * tanh_c
            
            Z_TS[:, t, :] = h_next
            cache_steps.append((x_t, h, c, f, i, c_cand, o, c_next, tanh_c))
            
            h = h_next
            c = c_next
            
        return Z_TS, h, cache_steps

    def _forward(self, X_seq, Z_rag_batch):
        """Complete forward pass with full intermediate caching for backpropagation."""
        B, T, H = X_seq.shape[0], X_seq.shape[1], self.hidden_dim
        Z_TS, h_T, lstm_cache = self._forward_lstm(X_seq)
        
        att_cache = None
        concat_cache = None
        
        if self.use_rag and self.use_cm_taf:
            # Full multimodal cross-modal temporal attention
            Z_RAG_pre = np.dot(Z_rag_batch, self.W_txt) + self.b_txt
            Z_RAG = np.maximum(0.0, Z_RAG_pre) # ReLU projection
            
            Q = np.dot(Z_RAG, self.W_Q) # [B, key_dim]
            K = np.matmul(Z_TS, self.W_K) # [B, T, key_dim]
            scores = np.sum(K * Q[:, np.newaxis, :], axis=-1) / np.sqrt(self.key_dim) # [B, T]
            
            scores_exp = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            A = scores_exp / np.sum(scores_exp, axis=-1, keepdims=True) # [B, T]
            self.last_attention_weights = A
            
            V = np.matmul(Z_TS, self.W_V) # [B, T, H]
            C = np.sum(A[:, :, np.newaxis] * V, axis=1) # [B, H]
            
            u = h_T + self.gamma * C
            Z_fused, mean_ln, var_ln, std_ln = layer_norm_forward(u)
            
            att_cache = (Z_RAG_pre, Z_RAG, Q, K, V, scores, A, C, u, mean_ln, var_ln, std_ln)
            
        elif (not self.use_rag) and self.use_cm_taf:
            # w/o RAG: Self-attention over temporal telemetry alone (Q from h_T)
            Q = np.dot(h_T, self.W_Q) # [B, key_dim]
            K = np.matmul(Z_TS, self.W_K) # [B, T, key_dim]
            scores = np.sum(K * Q[:, np.newaxis, :], axis=-1) / np.sqrt(self.key_dim)
            
            scores_exp = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            A = scores_exp / np.sum(scores_exp, axis=-1, keepdims=True)
            self.last_attention_weights = A
            
            V = np.matmul(Z_TS, self.W_V)
            C = np.sum(A[:, :, np.newaxis] * V, axis=1)
            
            u = h_T + self.gamma * C
            Z_fused, mean_ln, var_ln, std_ln = layer_norm_forward(u)
            att_cache = ("self_att", None, Q, K, V, scores, A, C, u, mean_ln, var_ln, std_ln)
            
        elif self.use_rag and (not self.use_cm_taf):
            # w/o CM-TAF: Naive linear concatenation of text embedding and LSTM output
            Z_RAG_pre = np.dot(Z_rag_batch, self.W_txt) + self.b_txt
            Z_RAG = np.maximum(0.0, Z_RAG_pre)
            
            concat_input = np.concatenate([h_T, Z_RAG], axis=-1) # [B, 2H]
            u = np.dot(concat_input, self.W_concat) + self.b_concat
            Z_fused, mean_ln, var_ln, std_ln = layer_norm_forward(u)
            
            self.last_attention_weights = np.ones((B, T), dtype=np.float32) / T
            concat_cache = (Z_RAG_pre, Z_RAG, concat_input, u, mean_ln, var_ln, std_ln)
            
        else:
            # Pure LSTM baseline ablation
            u = h_T
            Z_fused, mean_ln, var_ln, std_ln = layer_norm_forward(u)
            self.last_attention_weights = np.ones((B, T), dtype=np.float32) / T
            att_cache = ("none", None, None, None, None, None, None, None, u, mean_ln, var_ln, std_ln)
            
        y_pred = np.dot(Z_fused, self.W_out) + self.b_out
        
        cache = {
            "X_seq": X_seq, "Z_TS": Z_TS, "h_T": h_T, "lstm_cache": lstm_cache,
            "att_cache": att_cache, "concat_cache": concat_cache,
            "Z_fused": Z_fused, "y_pred": y_pred, "Z_rag_batch": Z_rag_batch
        }
        return y_pred.flatten(), Z_fused, self.last_attention_weights, cache

    def _backward(self, total_grad, cache):
        """
        Complete analytical backpropagation for all model parameters.
        Computes exact gradients for W_out, b_out, gamma, W_Q, W_K, W_V, W_txt, b_txt, W_lstm, U_lstm, b_lstm.
        """
        B = total_grad.shape[0]
        H = self.hidden_dim
        T = cache["X_seq"].shape[1]
        
        Z_fused = cache["Z_fused"]
        grad_out = total_grad[:, np.newaxis] # [B, 1]
        
        # 1. Output Readout Gradients
        dW_out = np.dot(Z_fused.T, grad_out) / B
        db_out = np.mean(grad_out, axis=0, keepdims=True)
        dZ_fused = np.dot(grad_out, self.W_out.T) # [B, H]
        
        dtype = cache["X_seq"].dtype
        dZ_TS = np.zeros_like(cache["Z_TS"], dtype=dtype) # [B, T, H]
        dh_T = np.zeros((B, H), dtype=dtype)
        
        dW_Q = np.zeros_like(self.W_Q)
        dW_K = np.zeros_like(self.W_K)
        dW_V = np.zeros_like(self.W_V)
        dW_txt = np.zeros_like(self.W_txt)
        db_txt = np.zeros_like(self.b_txt)
        dW_concat = np.zeros_like(self.W_concat)
        db_concat = np.zeros_like(self.b_concat)
        dgamma = 0.0
        
        if self.use_rag and self.use_cm_taf:
            att = cache["att_cache"]
            Z_RAG_pre, Z_RAG, Q, K, V, scores, A, C, u, mean_ln, var_ln, std_ln = att
            
            du = layer_norm_backward(dZ_fused, (u - mean_ln) / std_ln, std_ln)
            dgamma = float(np.mean(np.sum(du * C, axis=-1)))
            dh_T += du
            dC = du * self.gamma
            
            dV = dC[:, np.newaxis, :] * A[:, :, np.newaxis]
            dA = np.sum(dC[:, np.newaxis, :] * V, axis=-1)
            
            sum_dA_A = np.sum(dA * A, axis=-1, keepdims=True)
            dscores = A * (dA - sum_dA_A) # [B, T]
            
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
            
        elif (not self.use_rag) and self.use_cm_taf:
            att = cache["att_cache"]
            _, _, Q, K, V, scores, A, C, u, mean_ln, var_ln, std_ln = att
            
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
            dW_Q = np.dot(cache["h_T"].T, dQ) / B
            
            dh_T += np.dot(dQ, self.W_Q.T)
            dZ_TS += np.matmul(dV, self.W_V.T) + np.matmul(dK, self.W_K.T)
            
        elif self.use_rag and (not self.use_cm_taf):
            concat = cache["concat_cache"]
            Z_RAG_pre, Z_RAG, concat_input, u, mean_ln, var_ln, std_ln = concat
            
            du = layer_norm_backward(dZ_fused, (u - mean_ln) / std_ln, std_ln)
            dW_concat = np.dot(concat_input.T, du) / B
            db_concat = np.mean(du, axis=0, keepdims=True)
            
            dconcat = np.dot(du, self.W_concat.T)
            dh_T += dconcat[:, :H]
            dZ_RAG = dconcat[:, H:]
            
            dZ_RAG_pre = dZ_RAG * (Z_RAG_pre > 0.0)
            dW_txt = np.dot(cache["Z_rag_batch"].T, dZ_RAG_pre) / B
            db_txt = np.mean(dZ_RAG_pre, axis=0, keepdims=True)
            
        else:
            att = cache["att_cache"]
            _, _, _, _, _, _, _, _, u, mean_ln, var_ln, std_ln = att
            du = layer_norm_backward(dZ_fused, (u - mean_ln) / std_ln, std_ln)
            dh_T += du

        # Add dh_T gradient to the final timestep T-1 of dZ_TS
        dZ_TS[:, -1, :] += dh_T
        
        # 2. Complete LSTM Backpropagation Through Time (BPTT)
        dW_lstm = np.zeros_like(self.W_lstm)
        dU_lstm = np.zeros_like(self.U_lstm)
        db_lstm = np.zeros_like(self.b_lstm)
        
        dh_next = np.zeros((B, H), dtype=dtype)
        dc_next = np.zeros((B, H), dtype=dtype)
        
        lstm_cache = cache["lstm_cache"]
        
        for t in reversed(range(T)):
            x_t, h_prev, c_prev, f, i, c_cand, o, c_curr, tanh_c = lstm_cache[t]
            
            dh = dZ_TS[:, t, :] + dh_next
            
            # Gate gradients
            do = dh * tanh_c * o * (1.0 - o)
            dc = dc_next + dh * o * (1.0 - tanh_c**2)
            
            df = dc * c_prev * f * (1.0 - f)
            di = dc * c_cand * i * (1.0 - i)
            dc_cand = dc * i * (1.0 - c_cand**2)
            
            dgates = np.concatenate([df, di, dc_cand, do], axis=-1) # [B, 4H]
            
            dW_lstm += np.dot(x_t.T, dgates) / B
            dU_lstm += np.dot(h_prev.T, dgates) / B
            db_lstm += np.mean(dgates, axis=0, keepdims=True)
            
            dh_next = np.dot(dgates, self.U_lstm.T)
            dc_next = dc * f
            
        grads = {
            "dW_out": dW_out, "db_out": db_out, "dgamma": dgamma,
            "dW_Q": dW_Q, "dW_K": dW_K, "dW_V": dW_V,
            "dW_txt": dW_txt, "db_txt": db_txt,
            "dW_concat": dW_concat, "db_concat": db_concat,
            "dW_lstm": dW_lstm, "dU_lstm": dU_lstm, "db_lstm": db_lstm
        }
        return grads

    def _adam_update(self, param, grad, name, lr=0.005, beta1=0.9, beta2=0.999, eps=1e-8):
        """Standard Adam parameter update rule."""
        if name not in self.m:
            self.m[name] = np.zeros_like(param)
            self.v[name] = np.zeros_like(param)
            
        self.m[name] = beta1 * self.m[name] + (1.0 - beta1) * grad
        self.v[name] = beta2 * self.v[name] + (1.0 - beta2) * (grad ** 2)
        
        m_hat = self.m[name] / (1.0 - beta1 ** self.t_step)
        v_hat = self.v[name] / (1.0 - beta2 ** self.t_step)
        
        return param - lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(self, X, y, dates, basin_name, precip_series=None, seq_len=30, X_history=None):
        """Trains all network layers end-to-end via composite Huber + PINN loss using Adam."""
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
        
        self.t_step = 0
        for epoch in range(self.epochs):
            perm = self.rng.permutation(N)
            for start in range(0, N, self.batch_size):
                b_idx = perm[start : start + self.batch_size]
                if len(b_idx) < 4:
                    continue
                    
                self.t_step += 1
                X_b = X_seq[b_idx]
                Z_b = Z_rag_all[b_idx]
                y_b = y_arr[b_idx]
                p_b = p_arr[b_idx]
                
                preds, Z_fused, _, cache = self._forward(X_b, Z_b)
                err = preds - y_b
                
                # 1. Huber loss gradient
                delta = self.huber_delta
                grad_huber = np.where(np.abs(err) <= delta, err, delta * np.sign(err))
                
                # 2. Hydrology-inspired rainfall underprediction penalty gradient
                # Derivative of L_precip = (y - pred)^2 * (P / 50.0) for P > 25 and pred < y
                grad_pinn = np.zeros_like(err)
                if self.use_pinn:
                    for k in range(len(b_idx)):
                        if p_b[k] > 25.0 and preds[k] < y_b[k]:
                            grad_pinn[k] = -2.0 * (y_b[k] - preds[k]) * (p_b[k] / 50.0)
                            
                # 3. Peak-weighted crest error gradient
                # Derivative of L_peak = (pred - y)^2 for y > y_85
                grad_peak = np.where(y_b > y_85, 2.0 * err, 0.0)
                
                total_grad = grad_huber + self.lambda_precip * grad_pinn + self.lambda_peak * grad_peak
                total_grad = np.clip(total_grad, -5.0, 5.0)
                
                grads = self._backward(total_grad, cache)
                
                lr = self.lr
                self.W_out = self._adam_update(self.W_out, np.clip(grads["dW_out"], -2.0, 2.0), "W_out", lr=lr)
                self.b_out = self._adam_update(self.b_out, np.clip(grads["db_out"], -2.0, 2.0), "b_out", lr=lr)
                
                if self.use_cm_taf:
                    gamma_arr = np.array([self.gamma], dtype=np.float32)
                    gamma_grad = np.array([grads["dgamma"]], dtype=np.float32)
                    self.gamma = float(self._adam_update(gamma_arr, np.clip(gamma_grad, -2.0, 2.0), "gamma", lr=lr)[0])
                    
                    self.W_Q = self._adam_update(self.W_Q, np.clip(grads["dW_Q"], -2.0, 2.0), "W_Q", lr=lr)
                    self.W_K = self._adam_update(self.W_K, np.clip(grads["dW_K"], -2.0, 2.0), "W_K", lr=lr)
                    self.W_V = self._adam_update(self.W_V, np.clip(grads["dW_V"], -2.0, 2.0), "W_V", lr=lr)
                    
                if self.use_rag:
                    self.W_txt = self._adam_update(self.W_txt, np.clip(grads["dW_txt"], -2.0, 2.0), "W_txt", lr=lr)
                    self.b_txt = self._adam_update(self.b_txt, np.clip(grads["db_txt"], -2.0, 2.0), "b_txt", lr=lr)
                    
                if self.use_rag and (not self.use_cm_taf):
                    self.W_concat = self._adam_update(self.W_concat, np.clip(grads["dW_concat"], -2.0, 2.0), "W_concat", lr=lr)
                    self.b_concat = self._adam_update(self.b_concat, np.clip(grads["db_concat"], -2.0, 2.0), "b_concat", lr=lr)
                    
                self.W_lstm = self._adam_update(self.W_lstm, np.clip(grads["dW_lstm"], -2.0, 2.0), "W_lstm", lr=lr)
                self.U_lstm = self._adam_update(self.U_lstm, np.clip(grads["dU_lstm"], -2.0, 2.0), "U_lstm", lr=lr)
                self.b_lstm = self._adam_update(self.b_lstm, np.clip(grads["db_lstm"], -2.0, 2.0), "b_lstm", lr=lr)

    def predict(self, X, dates=None, basin_name="general", seq_len=30, X_history=None):
        """Generates continuous stage forecasts on test partition."""
        retriever = SituationalTextRetriever(mode=self.rag_mode, emb_dim=self.text_dim)
        X_seq = self._create_sequences(X, seq_len=seq_len, X_history=X_history)
        N = len(X)
        
        Z_rag_all = np.zeros((N, self.text_dim), dtype=np.float32)
        if self.use_rag:
            for idx in range(N):
                dt = dates[idx] if (dates is not None and idx < len(dates)) else "2023-01-01"
                Z_rag_all[idx] = retriever.retrieve_context(dt, basin_name)
                
        preds, _, self.last_attention_weights, _ = self._forward(X_seq, Z_rag_all)
        return preds

    def get_attention_weights(self, X_sample, dates=None, basin_name="general"):
        """Extracts genuine cross-modal temporal attention weights A in R^{B x T}."""
        self.predict(X_sample, dates=dates, basin_name=basin_name)
        return self.last_attention_weights
