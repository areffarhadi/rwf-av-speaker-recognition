"""Bimodal MHFA baseline (model classes). Trained with training/train_bimodal.py."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadFactorizedAttention(nn.Module):
    """Multi-Head Factorized Attention (MHFA) - uses low-rank factorization for efficiency and better embedding preservation"""
    def __init__(self, embed_dim, num_heads=8, rank_factor=4, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.rank = max(embed_dim // rank_factor, self.head_dim)  # Low-rank factorization
        
        # Shared key and value projections (factorized) - reused across heads
        self.k_proj = nn.Linear(embed_dim, self.rank)
        self.v_proj = nn.Linear(embed_dim, self.rank)
        
        # Head-specific query projections and head-specific projections from shared K/V
        self.q_projs = nn.ModuleList([nn.Linear(embed_dim, self.head_dim) for _ in range(num_heads)])
        self.k_head_projs = nn.ModuleList([nn.Linear(self.rank, self.head_dim) for _ in range(num_heads)])
        self.v_head_projs = nn.ModuleList([nn.Linear(self.rank, self.head_dim) for _ in range(num_heads)])
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size = x.size(0)
        if x.dim() == 2:
            x = x.unsqueeze(1)  # Add sequence dimension
        
        seq_len = x.size(1)
        x_residual = x  # Preserve original for residual connection
        
        # Shared key and value (factorized) - computed once
        k_shared = self.k_proj(x)  # (batch, seq_len, rank)
        v_shared = self.v_proj(x)  # (batch, seq_len, rank)
        
        # Head-specific processing
        head_outputs = []
        for i in range(self.num_heads):
            # Head-specific query
            q = self.q_projs[i](x)  # (batch, seq_len, head_dim)
            
            # Project shared K and V to head dimension
            k_head = self.k_head_projs[i](k_shared)  # (batch, seq_len, head_dim)
            v_head = self.v_head_projs[i](v_shared)  # (batch, seq_len, head_dim)
            
            # Compute attention scores: Q @ K^T
            attn_scores = torch.matmul(q, k_head.transpose(-2, -1)) / (self.head_dim ** 0.5)
            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            # Apply attention to values
            head_out = torch.matmul(attn_weights, v_head)  # (batch, seq_len, head_dim)
            head_outputs.append(head_out)
        
        # Concatenate all heads
        out = torch.cat(head_outputs, dim=-1)  # (batch, seq_len, embed_dim)
        out = self.out_proj(out)
        
        # Residual connection and normalization - preserves original information
        x = x_residual + self.dropout(out)
        x = self.norm(x)
        
        if x.size(1) == 1:
            x = x.squeeze(1)
        return x


class SelfAttention(nn.Module):
    """Simplified self-attention for compatibility - can be replaced with MHFA"""
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out, _ = self.attn(x, x, x)
        x = x + out
        x = self.norm(x)
        if x.size(1) == 1:
            x = x.squeeze(1)
        return x


class GesturePathway(nn.Module):
    """Lightweight pathway with MHFA to preserve embeddings better"""
    def __init__(self, in_dim=768, out_dim=256):
        super().__init__()
        # Project input to output dimension if needed
        self.input_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        # Lighter processing - single layer with residual
        self.layer1 = nn.Linear(out_dim, out_dim)
        self.norm1 = nn.LayerNorm(out_dim)
        # Use MHFA instead of standard attention
        self.attn = MultiHeadFactorizedAttention(out_dim, num_heads=8, rank_factor=4, dropout=0.1)
        self.dropout = nn.Dropout(0.1)  # Reduced dropout
        self.act = nn.GELU()
        # Add identity weight to make transformation closer to identity
        self.identity_weight = nn.Parameter(torch.tensor(0.3))  # Start with 30% identity, 70% transformation
        self.conf_net = nn.Sequential(
            nn.Linear(out_dim, 64), nn.GELU(), nn.Dropout(0.05),  # Lighter confidence network
            nn.Linear(64, 1), nn.Sigmoid()
        )
        self.conf_scale = nn.Parameter(torch.tensor([1.0]))
    def forward(self, x):
        # Project to output dimension if needed
        x = self.input_proj(x)
        x_residual = x  # Preserve original
        x1 = self.layer1(x)
        x1 = self.norm1(x1)
        x1 = self.act(x1)
        x1 = self.dropout(x1)
        x1 = x_residual + x1  # Residual connection
        x2 = self.attn(x1)  # MHFA attention
        # Add identity connection to preserve original information better
        identity_weight = torch.sigmoid(self.identity_weight)  # Constrain to [0, 1]
        x2 = identity_weight * x_residual + (1 - identity_weight) * x2
        raw_conf = self.conf_net(x2)
        conf = torch.pow(raw_conf, self.conf_scale)
        return x2, conf


class VoicePathway(nn.Module):
    """Lightweight pathway with MHFA to preserve embeddings better"""
    def __init__(self, in_dim=256):
        super().__init__()
        # Lighter processing - single layer with residual
        self.layer1 = nn.Linear(in_dim, in_dim)
        self.norm1 = nn.LayerNorm(in_dim)
        # Use MHFA instead of standard attention
        self.attn = MultiHeadFactorizedAttention(in_dim, num_heads=8, rank_factor=4, dropout=0.1)
        self.dropout = nn.Dropout(0.1)  # Reduced dropout
        self.act = nn.GELU()
        # Add identity weight to make transformation closer to identity
        self.identity_weight = nn.Parameter(torch.tensor(0.3))  # Start with 30% identity, 70% transformation
        self.conf_net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(0.05),  # Lighter confidence network
            nn.Linear(64, 1), nn.Sigmoid()
        )
        self.conf_scale = nn.Parameter(torch.tensor([1.0]))
    def forward(self, x):
        x_residual = x  # Preserve original
        x1 = self.layer1(x)
        x1 = self.norm1(x1)
        x1 = self.act(x1)
        x1 = self.dropout(x1)
        x1 = x_residual + x1  # Residual connection
        x2 = self.attn(x1)  # MHFA attention
        # Add identity connection to preserve original information better
        identity_weight = torch.sigmoid(self.identity_weight)  # Constrain to [0, 1]
        x2 = identity_weight * x_residual + (1 - identity_weight) * x2
        raw_conf = self.conf_net(x2)
        conf = torch.pow(raw_conf, self.conf_scale)
        return x2, conf


class BimodalCrossAttention(nn.Module):
    def __init__(self, gesture_dim=256, voice_dim=256):
        super().__init__()
        self.voice2gesture = nn.Linear(voice_dim, gesture_dim)
        self.gesture2voice = nn.Linear(gesture_dim, voice_dim)
        self.gesture_attn = nn.MultiheadAttention(gesture_dim, num_heads=4, batch_first=True)
        self.voice_attn = nn.MultiheadAttention(voice_dim, num_heads=4, batch_first=True)
        self.gesture_norm = nn.LayerNorm(gesture_dim)
        self.voice_norm = nn.LayerNorm(voice_dim)
    def forward(self, gesture, voice):
        v_ = self.voice2gesture(voice).unsqueeze(1)
        gesture_query = gesture.unsqueeze(1)
        gesture_attn_out, _ = self.gesture_attn(gesture_query, v_, v_)
        gesture_out = self.gesture_norm(gesture_query + gesture_attn_out).squeeze(1)
        g_ = self.gesture2voice(gesture).unsqueeze(1)
        voice_query = voice.unsqueeze(1)
        voice_attn_out, _ = self.voice_attn(voice_query, g_, g_)
        voice_out = self.voice_norm(voice_query + voice_attn_out).squeeze(1)
        return gesture_out, voice_out


class BimodalSpeakerClassifier(nn.Module):
    def __init__(self, num_speakers, gesture_input_dim=768, gesture_embed_dim=256):
        super().__init__()
        # Add input normalization for gesture features (helps with feature scale consistency)
        # Only use BatchNorm if dimension matches, otherwise skip
        self.gesture_input_dim = gesture_input_dim
        self.gesture_embed_dim = gesture_embed_dim
        if gesture_input_dim == gesture_embed_dim:
            self.gesture_input_norm = nn.BatchNorm1d(gesture_input_dim)
        else:
            self.gesture_input_norm = None
        self.gesture_path = GesturePathway(in_dim=gesture_input_dim, out_dim=gesture_embed_dim)
        self.voice_path = VoicePathway(in_dim=256)
        self.cross_att = BimodalCrossAttention(gesture_dim=gesture_embed_dim, voice_dim=256)
        self.gesture_classifier = nn.Linear(gesture_embed_dim, num_speakers)
        self.voice_classifier = nn.Linear(256, num_speakers)
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)
        self.fusion_gate = nn.Sequential(
            nn.Linear(gesture_embed_dim+256, gesture_embed_dim+256), nn.GELU(),
            nn.Linear(gesture_embed_dim+256, gesture_embed_dim+256), nn.Sigmoid()
        )
        self.fusion_classifier = nn.Sequential(
            nn.Linear(gesture_embed_dim+256, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, num_speakers)
        )

        # LIGHTWEIGHT embedding heads to preserve information - minimal transformation
        # Keep same dimensions as pathway outputs
        self.gesture_embedding_dim = gesture_embed_dim  # Gesture pathway output dimension
        self.voice_embedding_dim = 256  # Same as voice pathway output
        self.fused_embedding_dim = 512  # Common dimension for ensemble
        
        # VERY LIGHT embedding heads - closer to identity to preserve original information
        # Gesture: minimal transformation with identity connection
        # Project original input to embedding dimension for identity connection
        self.gesture_orig_proj = nn.Linear(gesture_input_dim, gesture_embed_dim) if gesture_input_dim != gesture_embed_dim else nn.Identity()
        self.gesture_embed_proj = nn.Linear(gesture_embed_dim, gesture_embed_dim)
        self.gesture_embed_norm = nn.LayerNorm(gesture_embed_dim)
        self.gesture_embed_alpha = nn.Parameter(torch.tensor(0.2))  # 20% transformation, 80% identity
        # Voice: minimal transformation with identity connection
        self.voice_embed_proj = nn.Linear(256, 256)
        self.voice_embed_norm = nn.LayerNorm(256)
        self.voice_embed_alpha = nn.Parameter(torch.tensor(0.2))  # 20% transformation, 80% identity
        # Fused: lightweight projection to common space
        self.fused_embed_head = nn.Sequential(
            nn.Linear(gesture_embed_dim+256, 512),  # Project to common dimension
            nn.LayerNorm(512)  # Normalization
        )
        # Separate classifiers for each modality embedding (for angular margin loss)
        self.gesture_embed_classifier = nn.Linear(self.gesture_embedding_dim, num_speakers, bias=False)
        self.voice_embed_classifier = nn.Linear(self.voice_embedding_dim, num_speakers, bias=False)
        self.embed_classifier = nn.Linear(self.fused_embedding_dim, num_speakers, bias=False)
        
        # Projection layers to align gesture/voice embeddings to common space for ensemble
        self.gesture_to_common = nn.Linear(self.gesture_embedding_dim, self.fused_embedding_dim)
        self.voice_to_common = nn.Linear(self.voice_embedding_dim, self.fused_embedding_dim)

    def forward_gesture_only(self, gesture_in):
        # Ensure gesture_in has correct shape: (batch, features)
        if gesture_in.dim() == 1:
            gesture_in = gesture_in.unsqueeze(0)
        # Apply normalization only if dimension matches and norm is available
        if self.gesture_input_norm is not None and gesture_in.size(1) == self.gesture_input_dim:
            gesture_in = self.gesture_input_norm(gesture_in)
        gesture_proc, _ = self.gesture_path(gesture_in)
        gesture_logits = self.gesture_classifier(gesture_proc) / self.temperature
        return gesture_logits

    def forward_voice_only(self, voice_in):
        voice_proc, _ = self.voice_path(voice_in)
        voice_logits = self.voice_classifier(voice_proc) / self.temperature
        return voice_logits

    def forward(self, gesture_in, voice_in):
        # Ensure gesture_in has correct shape: (batch, features)
        if gesture_in.dim() == 1:
            gesture_in = gesture_in.unsqueeze(0)
        # Apply normalization only if dimension matches and norm is available
        if self.gesture_input_norm is not None and gesture_in.size(1) == self.gesture_input_dim:
            gesture_in = self.gesture_input_norm(gesture_in)
        gesture_proc, gesture_conf = self.gesture_path(gesture_in)
        voice_proc, voice_conf = self.voice_path(voice_in)
        gesture_x, voice_x = self.cross_att(gesture_proc, voice_proc)
        gesture_logits = self.gesture_classifier(gesture_proc) / self.temperature
        voice_logits = self.voice_classifier(voice_proc) / self.temperature
        eps = 1e-6
        gw = gesture_conf**2
        vw = voice_conf**2
        sum_w = gw + vw + eps
        gw_ = gw / sum_w
        vw_ = vw / sum_w
        conf_weighted = (gw_ * gesture_logits + vw_ * voice_logits)
        fused = torch.cat([gesture_x, voice_x], dim=1)
        gate = self.fusion_gate(fused)
        gated = fused * gate
        # Train fusion via the fused embedding so it's modality-loss robust
        fused_embedding = F.normalize(self.fused_embed_head(gated), p=2, dim=1)
        fusion_logits = self.embed_classifier(fused_embedding) / self.temperature
        base_ensemble = (conf_weighted + fusion_logits) / 2.0
        return {
            'gesture_logits': gesture_logits,
            'voice_logits': voice_logits,
            'confidence_weighted_logits': conf_weighted,
            'fusion_logits': fusion_logits,
            'base_ensemble_logits': base_ensemble,
            'ensemble_logits': base_ensemble,
            'gesture_conf': gesture_conf,
            'voice_conf': voice_conf
        }

    def extract_embeddings(self, gesture_in=None, voice_in=None):
        """Return L2-normalized embeddings for gesture, voice, and confidence-weighted ensemble.
        Uses lightweight processing to preserve original information better.
        Any missing modality can be passed as None. Ensemble embedding adapts based on confidence.
        """
        if gesture_in is None and voice_in is None:
            raise ValueError("At least one modality (gesture or voice) must be provided.")

        gesture_proc, gesture_conf = (None, None)
        voice_proc, voice_conf = (None, None)
        gesture_orig_norm = None
        voice_orig_norm = None

        if gesture_in is not None:
            # Ensure gesture_in has correct shape: (batch, features)
            if gesture_in.dim() == 1:
                gesture_in = gesture_in.unsqueeze(0)  # Add batch dimension if missing
            # Store normalized original for preservation
            gesture_orig_norm = F.normalize(gesture_in, p=2, dim=1)
            # Apply normalization only if dimension matches and norm is available
            if self.gesture_input_norm is not None and gesture_in.size(1) == self.gesture_input_dim:
                gesture_in = self.gesture_input_norm(gesture_in)
            gesture_proc, gesture_conf = self.gesture_path(gesture_in)
        if voice_in is not None:
            # Store normalized original for preservation
            voice_orig_norm = F.normalize(voice_in, p=2, dim=1)
            voice_proc, voice_conf = self.voice_path(voice_in)

        # Compute per-modality embeddings with MINIMAL transformation (closer to identity)
        gesture_embed = None
        voice_embed = None
        if gesture_proc is not None:
            # Lightweight embedding - preserves information with identity connection
            gesture_transformed = self.gesture_embed_norm(self.gesture_embed_proj(gesture_proc))
            gesture_transformed = F.normalize(gesture_transformed, p=2, dim=1)
            alpha = torch.sigmoid(self.gesture_embed_alpha)  # Constrain to [0, 1]
            # Project original normalized input to embedding dimension for identity connection
            gesture_orig_projected = self.gesture_orig_proj(gesture_orig_norm)
            gesture_orig_projected = F.normalize(gesture_orig_projected, p=2, dim=1)
            # Blend original normalized input (projected) with transformed output
            gesture_embed = alpha * gesture_orig_projected + (1 - alpha) * gesture_transformed
            gesture_embed = F.normalize(gesture_embed, p=2, dim=1)
        if voice_proc is not None:
            # Lightweight embedding - preserves information with identity connection
            voice_transformed = self.voice_embed_norm(self.voice_embed_proj(voice_proc))
            voice_transformed = F.normalize(voice_transformed, p=2, dim=1)
            alpha = torch.sigmoid(self.voice_embed_alpha)  # Constrain to [0, 1]
            # Blend original normalized input with transformed output
            voice_embed = alpha * voice_orig_norm + (1 - alpha) * voice_transformed
            voice_embed = F.normalize(voice_embed, p=2, dim=1)

        # Build confidence-weighted ensemble embedding with MINIMAL processing
        eps = 1e-6
        if gesture_proc is not None and voice_proc is not None:
            # Both modalities available: use lightweight fusion
            gw = (gesture_conf**2).clamp_min(eps)
            vw = (voice_conf**2).clamp_min(eps)
            sum_w = gw + vw
            gw_ = gw / sum_w  # Normalized gesture weight
            vw_ = vw / sum_w  # Normalized voice weight
            
            # Project embeddings to common dimension (512) - lightweight projection
            gesture_embed_common = F.normalize(self.gesture_to_common(gesture_embed), p=2, dim=1)
            voice_embed_common = F.normalize(self.voice_to_common(voice_embed), p=2, dim=1)
            
            # Confidence-weighted embedding ensemble - simple weighted sum
            conf_weighted_embed = gw_ * gesture_embed_common + vw_ * voice_embed_common
            
            # Lightweight cross-attention fusion (deep learned fusion)
            gesture_x, voice_x = self.cross_att(gesture_proc, voice_proc)
            fused_feat = torch.cat([gesture_x, voice_x], dim=1)
            # Use lightweight fusion head
            deep_fused_embed = F.normalize(self.fused_embed_head(fused_feat), p=2, dim=1)
            
            # Final ensemble: weighted combination (can adjust ratio)
            # Use more weight on confidence-weighted to preserve original information
            ensemble_embed = F.normalize((0.8 * conf_weighted_embed + 0.2 * deep_fused_embed), p=2, dim=1)
            
            # Return fusion embedding separately
            fusion_embed = deep_fused_embed
            
        elif gesture_proc is not None:
            # Only gesture available: project to common space
            ensemble_embed = F.normalize(self.gesture_to_common(gesture_embed), p=2, dim=1)
            fusion_embed = None  # Fusion requires both modalities
        else:
            # Only voice available: project to common space
            ensemble_embed = F.normalize(self.voice_to_common(voice_embed), p=2, dim=1)
            fusion_embed = None  # Fusion requires both modalities

        return {
            'gesture_embedding': gesture_embed,
            'voice_embedding': voice_embed,
            'fusion_embedding': fusion_embed,  # Deep learned fusion embedding
            'ensemble_embedding': ensemble_embed,  # Hybrid ensemble (80% conf-weighted + 20% fusion)
            'gesture_confidence': gesture_conf,
            'voice_confidence': voice_conf
        }
