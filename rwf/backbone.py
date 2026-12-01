"""Trimodal MHFA backbone. Inputs are frozen encoder embeddings: face 512-d (AdaFace), voice 256-d (ResNet293), and gesture 768-d
(TimeSformer). "gesture" is the internal name of the upper-body video modality (U). An absent modality is passed as None.

    extract_embeddings(face, voice, gesture)  L2-normalised embeddings of every modality combination that is available
    forward_subset(face, voice, gesture)      speaker logits and confidences for any modality subset (training)"""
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
        self.rank = max(embed_dim // rank_factor, self.head_dim)
        
        self.k_proj = nn.Linear(embed_dim, self.rank)
        self.v_proj = nn.Linear(embed_dim, self.rank)
        
        self.q_projs = nn.ModuleList([nn.Linear(embed_dim, self.head_dim) for _ in range(num_heads)])
        self.k_head_projs = nn.ModuleList([nn.Linear(self.rank, self.head_dim) for _ in range(num_heads)])
        self.v_head_projs = nn.ModuleList([nn.Linear(self.rank, self.head_dim) for _ in range(num_heads)])
        
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size = x.size(0)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        
        seq_len = x.size(1)
        x_residual = x
        
        k_shared = self.k_proj(x)
        v_shared = self.v_proj(x)
        
        head_outputs = []
        for i in range(self.num_heads):
            q = self.q_projs[i](x)
            k_head = self.k_head_projs[i](k_shared)
            v_head = self.v_head_projs[i](v_shared)
            
            attn_scores = torch.matmul(q, k_head.transpose(-2, -1)) / (self.head_dim ** 0.5)
            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            head_out = torch.matmul(attn_weights, v_head)
            head_outputs.append(head_out)
        
        out = torch.cat(head_outputs, dim=-1)
        out = self.out_proj(out)
        
        x = x_residual + self.dropout(out)
        x = self.norm(x)
        
        if x.size(1) == 1:
            x = x.squeeze(1)
        return x

class FacePathway(nn.Module):
    """Lightweight pathway with MHFA to preserve embeddings better"""
    def __init__(self, in_dim=512):
        super().__init__()
        self.layer1 = nn.Linear(in_dim, in_dim)
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = MultiHeadFactorizedAttention(in_dim, num_heads=8, rank_factor=4, dropout=0.1)
        self.dropout = nn.Dropout(0.1)
        self.act = nn.GELU()
        self.identity_weight = nn.Parameter(torch.tensor(0.3))
        self.conf_net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(0.05),
            nn.Linear(64, 1), nn.Sigmoid()
        )
        self.conf_scale = nn.Parameter(torch.tensor([1.0]))
    def forward(self, x):
        x_residual = x
        x1 = self.layer1(x)
        x1 = self.norm1(x1)
        x1 = self.act(x1)
        x1 = self.dropout(x1)
        x1 = x_residual + x1
        x2 = self.attn(x1)
        identity_weight = torch.sigmoid(self.identity_weight)
        x2 = identity_weight * x_residual + (1 - identity_weight) * x2
        raw_conf = self.conf_net(x2)
        conf = torch.pow(raw_conf, self.conf_scale)
        return x2, conf

class VoicePathway(nn.Module):
    """Lightweight pathway with MHFA to preserve embeddings better"""
    def __init__(self, in_dim=256):
        super().__init__()
        self.layer1 = nn.Linear(in_dim, in_dim)
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = MultiHeadFactorizedAttention(in_dim, num_heads=8, rank_factor=4, dropout=0.1)
        self.dropout = nn.Dropout(0.1)
        self.act = nn.GELU()
        self.identity_weight = nn.Parameter(torch.tensor(0.3))
        self.conf_net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(0.05),
            nn.Linear(64, 1), nn.Sigmoid()
        )
        self.conf_scale = nn.Parameter(torch.tensor([1.0]))
    def forward(self, x):
        x_residual = x
        x1 = self.layer1(x)
        x1 = self.norm1(x1)
        x1 = self.act(x1)
        x1 = self.dropout(x1)
        x1 = x_residual + x1
        x2 = self.attn(x1)
        identity_weight = torch.sigmoid(self.identity_weight)
        x2 = identity_weight * x_residual + (1 - identity_weight) * x2
        raw_conf = self.conf_net(x2)
        conf = torch.pow(raw_conf, self.conf_scale)
        return x2, conf

class GesturePathway(nn.Module):
    """Lightweight pathway for gesture modality (auxiliary, reduced to 128-dim)"""
    def __init__(self, in_dim=256, out_dim=128):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.layer1 = nn.Linear(out_dim, out_dim)
        self.norm1 = nn.LayerNorm(out_dim)
        self.attn = MultiHeadFactorizedAttention(out_dim, num_heads=4, rank_factor=4, dropout=0.1)
        self.dropout = nn.Dropout(0.1)
        self.act = nn.GELU()
        self.identity_weight = nn.Parameter(torch.tensor(0.3))
        self.conf_net = nn.Sequential(
            nn.Linear(out_dim, 32), nn.GELU(), nn.Dropout(0.05),
            nn.Linear(32, 1), nn.Sigmoid()
        )
        self.conf_scale = nn.Parameter(torch.tensor([1.0]))
    def forward(self, x):
        x = self.input_proj(x)
        x_residual = x
        x1 = self.layer1(x)
        x1 = self.norm1(x1)
        x1 = self.act(x1)
        x1 = self.dropout(x1)
        x1 = x_residual + x1
        x2 = self.attn(x1)
        identity_weight = torch.sigmoid(self.identity_weight)
        x2 = identity_weight * x_residual + (1 - identity_weight) * x2
        raw_conf = self.conf_net(x2)
        conf = torch.pow(raw_conf, self.conf_scale)
        return x2, conf

class BimodalCrossAttention(nn.Module):
    """Cross-attention between face and voice (primary modalities)"""
    def __init__(self, face_dim=512, voice_dim=256):
        super().__init__()
        self.voice2face = nn.Linear(voice_dim, face_dim)
        self.face2voice = nn.Linear(face_dim, voice_dim)
        self.face_attn = nn.MultiheadAttention(face_dim, num_heads=4, batch_first=True)
        self.voice_attn = nn.MultiheadAttention(voice_dim, num_heads=4, batch_first=True)
        self.face_norm = nn.LayerNorm(face_dim)
        self.voice_norm = nn.LayerNorm(voice_dim)
    def forward(self, face, voice):
        v_ = self.voice2face(voice).unsqueeze(1)
        face_query = face.unsqueeze(1)
        face_attn_out, _ = self.face_attn(face_query, v_, v_)
        face_out = self.face_norm(face_query + face_attn_out).squeeze(1)
        f_ = self.face2voice(face).unsqueeze(1)
        voice_query = voice.unsqueeze(1)
        voice_attn_out, _ = self.voice_attn(voice_query, f_, f_)
        voice_out = self.voice_norm(voice_query + voice_attn_out).squeeze(1)
        return face_out, voice_out

class TrimodalSpeakerClassifier(nn.Module):
    def __init__(self, num_speakers, gesture_input_dim=768, gesture_embed_dim=128, subset_heads=False):
        super().__init__()
        # Input normalization
        self.face_input_norm = nn.BatchNorm1d(512)
        
        # Modality pathways
        self.face_path = FacePathway(in_dim=512)
        self.voice_path = VoicePathway(in_dim=256)
        self.gesture_path = GesturePathway(in_dim=gesture_input_dim, out_dim=gesture_embed_dim)
        
        # Primary cross-attention: face and voice (like bimodal system)
        self.face_voice_cross_att = BimodalCrossAttention(face_dim=512, voice_dim=256)
        
        # Classifiers for each modality
        self.face_classifier = nn.Linear(512, num_speakers)
        self.voice_classifier = nn.Linear(256, num_speakers)
        self.gesture_classifier = nn.Linear(gesture_embed_dim, num_speakers)
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)
        
        # Face+Voice fusion (primary, like bimodal system)
        self.fv_fusion_gate = nn.Sequential(
            nn.Linear(512+256, 512+256), nn.GELU(),
            nn.Linear(512+256, 512+256), nn.Sigmoid()
        )
        self.fv_fusion_head = nn.Sequential(
            nn.Linear(512+256, 512),
            nn.LayerNorm(512)
        )
        
        # Gesture enhancement module (lightweight addition to face+voice)
        self.gesture_enhance = nn.Sequential(
            nn.Linear(gesture_embed_dim, 256), nn.GELU(),
            nn.Linear(256, 512)
        )
        self.gesture_gate = nn.Sequential(
            nn.Linear(512, 512),
            nn.Sigmoid()
        )
        
        # Additional fusion heads for other bimodal combinations
        # Face+Gesture fusion
        self.fg_fusion_gate = nn.Sequential(
            nn.Linear(512+gesture_embed_dim, 512+gesture_embed_dim), nn.GELU(),
            nn.Linear(512+gesture_embed_dim, 512+gesture_embed_dim), nn.Sigmoid()
        )
        self.fg_fusion_head = nn.Sequential(
            nn.Linear(512+gesture_embed_dim, 512),
            nn.LayerNorm(512)
        )
        
        # Voice+Gesture fusion
        self.vg_fusion_gate = nn.Sequential(
            nn.Linear(256+gesture_embed_dim, 256+gesture_embed_dim), nn.GELU(),
            nn.Linear(256+gesture_embed_dim, 256+gesture_embed_dim), nn.Sigmoid()
        )
        self.vg_fusion_head = nn.Sequential(
            nn.Linear(256+gesture_embed_dim, 512),
            nn.LayerNorm(512)
        )
        
        # LIGHTWEIGHT embedding heads
        self.face_embedding_dim = 512
        self.voice_embedding_dim = 256
        self.gesture_embedding_dim = gesture_embed_dim
        self.fused_embedding_dim = 512
        
        # Embedding projections (minimal transformation)
        self.face_embed_proj = nn.Linear(512, 512)
        self.face_embed_norm = nn.LayerNorm(512)
        self.face_embed_alpha = nn.Parameter(torch.tensor(0.2))
        
        self.voice_embed_proj = nn.Linear(256, 256)
        self.voice_embed_norm = nn.LayerNorm(256)
        self.voice_embed_alpha = nn.Parameter(torch.tensor(0.2))
        
        self.gesture_embed_proj = nn.Linear(gesture_embed_dim, gesture_embed_dim)
        self.gesture_embed_norm = nn.LayerNorm(gesture_embed_dim)
        self.gesture_embed_alpha = nn.Parameter(torch.tensor(0.2))
        
        # Embedding classifiers for metric learning
        self.face_embed_classifier = nn.Linear(self.face_embedding_dim, num_speakers, bias=False)
        self.voice_embed_classifier = nn.Linear(self.voice_embedding_dim, num_speakers, bias=False)
        self.gesture_embed_classifier = nn.Linear(self.gesture_embedding_dim, num_speakers, bias=False)
        self.embed_classifier = nn.Linear(self.fused_embedding_dim, num_speakers, bias=False)
        
        # Projection layers to common space
        self.face_to_common = nn.Linear(self.face_embedding_dim, self.fused_embedding_dim)
        self.voice_to_common = nn.Linear(self.voice_embedding_dim, self.fused_embedding_dim)
        self.gesture_to_common = nn.Linear(self.gesture_embedding_dim, self.fused_embedding_dim)
        # Loss-only AAM class weights, one per modality subset (used by training/train_backbone.py, never at inference).
        if subset_heads:
            c = self.fused_embedding_dim
            dims = {'F': 512, 'V': 256, 'G': gesture_embed_dim, 'FV': c, 'FG': c, 'VG': c, 'FVG': c}
            self.subset_aam_heads = nn.ModuleDict({k: nn.Linear(d, num_speakers, bias=False) for k, d in dims.items()})

    def forward_face_only(self, face_in):
        if face_in.dim() == 1:
            face_in = face_in.unsqueeze(0)
        if face_in.size(1) == 512:
            face_in = self.face_input_norm(face_in)
        face_proc, _ = self.face_path(face_in)
        face_logits = self.face_classifier(face_proc) / self.temperature
        return face_logits

    def forward_voice_only(self, voice_in):
        voice_proc, _ = self.voice_path(voice_in)
        voice_logits = self.voice_classifier(voice_proc) / self.temperature
        return voice_logits

    def forward_gesture_only(self, gesture_in):
        gesture_proc, _ = self.gesture_path(gesture_in)
        gesture_logits = self.gesture_classifier(gesture_proc) / self.temperature
        return gesture_logits

    def forward(self, face_in, voice_in, gesture_in):
        if face_in.dim() == 1:
            face_in = face_in.unsqueeze(0)
        if face_in.size(1) == 512:
            face_in = self.face_input_norm(face_in)
        
        face_proc, face_conf = self.face_path(face_in)
        voice_proc, voice_conf = self.voice_path(voice_in)
        
        # Detect if gesture is dropped
        gesture_dropped = (gesture_in.abs().sum() < 1e-6).item() if gesture_in is not None else True
        
        # Primary: Face+Voice cross-attention (robust foundation)
        face_x, voice_x = self.face_voice_cross_att(face_proc, voice_proc)
        
        # Face+Voice fusion (primary)
        fv_fused = torch.cat([face_x, voice_x], dim=1)
        fv_gate = self.fv_fusion_gate(fv_fused)
        fv_gated = fv_fused * fv_gate
        fv_fusion_embed = self.fv_fusion_head(fv_gated)
        
        # Gesture processing (auxiliary enhancement)
        if gesture_dropped:
            gesture_proc = torch.zeros(face_proc.size(0), self.gesture_embedding_dim, device=face_proc.device)
            gesture_conf = torch.zeros(face_proc.size(0), 1, device=face_proc.device)
            final_fusion_embed = fv_fusion_embed  # Use only face+voice
        else:
            gesture_proc, gesture_conf = self.gesture_path(gesture_in)
            # Gesture enhancement (additive, gated contribution)
            gesture_enhanced = self.gesture_enhance(gesture_proc)
            gesture_gating = self.gesture_gate(gesture_enhanced)
            # Gesture contributes based on its confidence and gating
            gesture_contribution = gesture_gating * gesture_enhanced * gesture_conf
            final_fusion_embed = fv_fusion_embed + 0.3 * gesture_contribution  # 30% max contribution
        
        # Normalize final fusion
        final_fusion_embed = F.normalize(final_fusion_embed, p=2, dim=1)
        
        # Logits from each modality
        face_logits = self.face_classifier(face_proc) / self.temperature
        voice_logits = self.voice_classifier(voice_proc) / self.temperature
        gesture_logits = self.gesture_classifier(gesture_proc) / self.temperature
        
        # Confidence-weighted logits (gesture gets lower base weight)
        eps = 1e-6
        fw = face_conf**2
        vw = voice_conf**2
        gw = (gesture_conf**2) * 0.2  # Gesture weighted lower (auxiliary)
        sum_w = fw + vw + gw + eps
        fw_ = fw / sum_w
        vw_ = vw / sum_w
        gw_ = gw / sum_w
        conf_weighted = (fw_ * face_logits + vw_ * voice_logits + gw_ * gesture_logits)
        
        # Fusion logits
        fusion_logits = self.embed_classifier(final_fusion_embed) / self.temperature
        
        # Ensemble (60% fusion + 40% conf-weighted, emphasizing learned fusion)
        base_ensemble = (0.6 * fusion_logits + 0.4 * conf_weighted)
        
        return {
            'face_logits': face_logits,
            'voice_logits': voice_logits,
            'gesture_logits': gesture_logits,
            'confidence_weighted_logits': conf_weighted,
            'fusion_logits': fusion_logits,
            'base_ensemble_logits': base_ensemble,
            'ensemble_logits': base_ensemble,
            'face_conf': face_conf,
            'voice_conf': voice_conf,
            'gesture_conf': gesture_conf
        }

    def forward_subset(self, face_in=None, voice_in=None, gesture_in=None):
        """Classification outputs for any modality subset. An absent modality is None and its pathway is skipped (as at
        test time); outputs that need it are None. With all three present it equals forward()."""
        face_proc = voice_proc = gesture_proc = None
        face_conf = voice_conf = gesture_conf = None
        if face_in is not None:
            if face_in.dim() == 1:
                face_in = face_in.unsqueeze(0)
            if face_in.size(1) == 512:
                face_in = self.face_input_norm(face_in)
            face_proc, face_conf = self.face_path(face_in)
        if voice_in is not None:
            voice_proc, voice_conf = self.voice_path(voice_in)
        final_fusion_embed = None
        fv_fusion_embed = None
        if face_proc is not None and voice_proc is not None:
            face_x, voice_x = self.face_voice_cross_att(face_proc, voice_proc)
            fv_fused = torch.cat([face_x, voice_x], dim=1)
            fv_gate = self.fv_fusion_gate(fv_fused)
            fv_gated = fv_fused * fv_gate
            fv_fusion_embed = self.fv_fusion_head(fv_gated)
        if gesture_in is not None:
            gesture_proc, gesture_conf = self.gesture_path(gesture_in)
        if fv_fusion_embed is not None:
            if gesture_proc is not None:
                gesture_enhanced = self.gesture_enhance(gesture_proc)
                gesture_gating = self.gesture_gate(gesture_enhanced)
                gesture_contribution = gesture_gating * gesture_enhanced * gesture_conf
                final_fusion_embed = fv_fusion_embed + 0.3 * gesture_contribution
            else:
                final_fusion_embed = fv_fusion_embed
            final_fusion_embed = F.normalize(final_fusion_embed, p=2, dim=1)
        face_logits = self.face_classifier(face_proc) / self.temperature if face_proc is not None else None
        voice_logits = self.voice_classifier(voice_proc) / self.temperature if voice_proc is not None else None
        gesture_logits = self.gesture_classifier(gesture_proc) / self.temperature if gesture_proc is not None else None
        eps = 1e-6
        ws, ls = [], []
        if face_logits is not None:
            ws.append(face_conf**2); ls.append(face_logits)
        if voice_logits is not None:
            ws.append(voice_conf**2); ls.append(voice_logits)
        if gesture_logits is not None:
            ws.append((gesture_conf**2) * 0.2); ls.append(gesture_logits)
        sum_w = sum(ws) + eps
        conf_weighted = sum((w / sum_w) * l for w, l in zip(ws, ls))
        fusion_logits = self.embed_classifier(final_fusion_embed) / self.temperature if final_fusion_embed is not None else None
        if fusion_logits is not None:
            base_ensemble = (0.6 * fusion_logits + 0.4 * conf_weighted)
        else:
            base_ensemble = conf_weighted
        return {
            'face_logits': face_logits, 'voice_logits': voice_logits, 'gesture_logits': gesture_logits,
            'confidence_weighted_logits': conf_weighted, 'fusion_logits': fusion_logits,
            'base_ensemble_logits': base_ensemble, 'ensemble_logits': base_ensemble,
            'face_conf': face_conf, 'voice_conf': voice_conf, 'gesture_conf': gesture_conf
        }

    def extract_embeddings(self, face_in=None, voice_in=None, gesture_in=None):
        """Return L2-normalized embeddings optimized for verification.
        Gesture is treated as auxiliary enhancement to face+voice.
        """
        if face_in is None and voice_in is None and gesture_in is None:
            raise ValueError("At least one modality must be provided.")

        face_proc, face_conf = (None, None)
        voice_proc, voice_conf = (None, None)
        gesture_proc, gesture_conf = (None, None)
        face_orig_norm = None
        voice_orig_norm = None
        gesture_orig_norm = None

        if face_in is not None:
            if face_in.dim() == 1:
                face_in = face_in.unsqueeze(0)
            face_orig_norm = F.normalize(face_in, p=2, dim=1)
            if face_in.size(1) == 512:
                face_in = self.face_input_norm(face_in)
            face_proc, face_conf = self.face_path(face_in)
            
        if voice_in is not None:
            voice_orig_norm = F.normalize(voice_in, p=2, dim=1)
            voice_proc, voice_conf = self.voice_path(voice_in)
            
        if gesture_in is not None:
            gesture_orig_norm = F.normalize(gesture_in, p=2, dim=1)
            gesture_proc, gesture_conf = self.gesture_path(gesture_in)
            # Project normalized original to match gesture pathway output
            if hasattr(self.gesture_path, 'input_proj') and not isinstance(self.gesture_path.input_proj, nn.Identity):
                gesture_orig_norm = F.normalize(self.gesture_path.input_proj(gesture_orig_norm), p=2, dim=1)

        # Compute per-modality embeddings
        face_embed = None
        voice_embed = None
        gesture_embed = None
        
        if face_proc is not None:
            face_transformed = self.face_embed_norm(self.face_embed_proj(face_proc))
            face_transformed = F.normalize(face_transformed, p=2, dim=1)
            alpha = torch.sigmoid(self.face_embed_alpha)
            face_embed = alpha * face_orig_norm + (1 - alpha) * face_transformed
            face_embed = F.normalize(face_embed, p=2, dim=1)
            
        if voice_proc is not None:
            voice_transformed = self.voice_embed_norm(self.voice_embed_proj(voice_proc))
            voice_transformed = F.normalize(voice_transformed, p=2, dim=1)
            alpha = torch.sigmoid(self.voice_embed_alpha)
            voice_embed = alpha * voice_orig_norm + (1 - alpha) * voice_transformed
            voice_embed = F.normalize(voice_embed, p=2, dim=1)
            
        if gesture_proc is not None:
            gesture_transformed = self.gesture_embed_norm(self.gesture_embed_proj(gesture_proc))
            gesture_transformed = F.normalize(gesture_transformed, p=2, dim=1)
            alpha = torch.sigmoid(self.gesture_embed_alpha)
            gesture_embed = alpha * gesture_orig_norm + (1 - alpha) * gesture_transformed
            gesture_embed = F.normalize(gesture_embed, p=2, dim=1)

        # Build confidence-weighted ensemble (following bimodal pattern with gesture as auxiliary)
        eps = 1e-6
        
        # Core embeddings for different modality combinations
        face_voice_embed = None
        face_gesture_embed = None
        voice_gesture_embed = None
        trimodal_embed = None
        fusion_embed = None
        ensemble_embed = None
        
        # Face + Voice (primary, robust fusion like bimodal)
        if face_proc is not None and voice_proc is not None:
            fw = (face_conf**2).clamp_min(eps)
            vw = (voice_conf**2).clamp_min(eps)
            sum_w = fw + vw
            fw_ = fw / sum_w
            vw_ = vw / sum_w
            
            face_embed_common = F.normalize(self.face_to_common(face_embed), p=2, dim=1)
            voice_embed_common = F.normalize(self.voice_to_common(voice_embed), p=2, dim=1)
            
            # Confidence-weighted face+voice (used for trimodal mixing)
            fv_conf_weighted = fw_ * face_embed_common + vw_ * voice_embed_common
            
            # Face+Voice cross-attention fusion 
            face_x, voice_x = self.face_voice_cross_att(face_proc, voice_proc)
            fv_fused_feat = torch.cat([face_x, voice_x], dim=1)
            # no gate here: the two attended streams are fused directly
            fv_deep_fused = F.normalize(self.fv_fusion_head(fv_fused_feat), p=2, dim=1)
            
            # Face+Voice embedding (deep fusion, no confidence mixing)
            face_voice_embed = fv_deep_fused
            
            # If gesture is available, enhance the fusion
            if gesture_proc is not None:
                gesture_enhanced = self.gesture_enhance(gesture_proc)
                gesture_gating = self.gesture_gate(gesture_enhanced)
                gesture_contribution = gesture_gating * gesture_enhanced * gesture_conf
                trimodal_fused = fv_deep_fused + 0.3 * F.normalize(gesture_contribution, p=2, dim=1)
                trimodal_fused = F.normalize(trimodal_fused, p=2, dim=1)
                
                # Trimodal confidence weighting (gesture has lower weight)
                gw = (gesture_conf**2).clamp_min(eps) * 0.15  # 15% weight for gesture
                gesture_embed_common = F.normalize(self.gesture_to_common(gesture_embed), p=2, dim=1)
                total_w = fw + vw + gw + eps
                trimodal_conf_weighted = ((fw/total_w) * face_embed_common + 
                                         (vw/total_w) * voice_embed_common +
                                         (gw/total_w) * gesture_embed_common)
                
                # Trimodal ensemble (75% conf-weighted + 25% deep fusion)
                trimodal_embed = F.normalize((0.75 * trimodal_conf_weighted + 0.25 * trimodal_fused), p=2, dim=1)
                fusion_embed = trimodal_fused
                ensemble_embed = trimodal_embed
            else:
                # No gesture: use face+voice deep fusion as both fusion and ensemble
                # without upper body the face+voice fusion is used
                fusion_embed = fv_deep_fused
                ensemble_embed = fv_deep_fused
                
        elif face_proc is not None:
            # Only face
            ensemble_embed = F.normalize(self.face_to_common(face_embed), p=2, dim=1)
            fusion_embed = None
            
        elif voice_proc is not None:
            # Only voice
            ensemble_embed = F.normalize(self.voice_to_common(voice_embed), p=2, dim=1)
            fusion_embed = None
            
        else:
            # Only gesture
            ensemble_embed = F.normalize(self.gesture_to_common(gesture_embed), p=2, dim=1)
            fusion_embed = None
        
        # Face+Gesture (learned fusion with cross-modal interaction)
        if face_proc is not None and gesture_proc is not None:
            # Confidence weighting
            fg_fw = (face_conf**2).clamp_min(eps)
            fg_gw = (gesture_conf**2).clamp_min(eps) * 0.3
            fg_sum_w = fg_fw + fg_gw + eps
            fg_conf_weighted = F.normalize(
                (fg_fw/fg_sum_w) * F.normalize(self.face_to_common(face_embed), p=2, dim=1) +
                (fg_gw/fg_sum_w) * F.normalize(self.gesture_to_common(gesture_embed), p=2, dim=1),
                p=2, dim=1
            )
            # Learned fusion
            fg_fused_feat = torch.cat([face_proc, gesture_proc], dim=1)
            fg_gate = self.fg_fusion_gate(fg_fused_feat)
            fg_gated = fg_fused_feat * fg_gate
            fg_deep_fused = F.normalize(self.fg_fusion_head(fg_gated), p=2, dim=1)
            # Combine (70% conf-weighted + 30% deep for auxiliary gesture)
            face_gesture_embed = F.normalize((0.7 * fg_conf_weighted + 0.3 * fg_deep_fused), p=2, dim=1)
        
        # Voice+Gesture (learned fusion with cross-modal interaction)
        if voice_proc is not None and gesture_proc is not None:
            # Confidence weighting
            vg_vw = (voice_conf**2).clamp_min(eps)
            vg_gw = (gesture_conf**2).clamp_min(eps) * 0.3
            vg_sum_w = vg_vw + vg_gw + eps
            vg_conf_weighted = F.normalize(
                (vg_vw/vg_sum_w) * F.normalize(self.voice_to_common(voice_embed), p=2, dim=1) +
                (vg_gw/vg_sum_w) * F.normalize(self.gesture_to_common(gesture_embed), p=2, dim=1),
                p=2, dim=1
            )
            # Learned fusion
            vg_fused_feat = torch.cat([voice_proc, gesture_proc], dim=1)
            vg_gate = self.vg_fusion_gate(vg_fused_feat)
            vg_gated = vg_fused_feat * vg_gate
            vg_deep_fused = F.normalize(self.vg_fusion_head(vg_gated), p=2, dim=1)
            # Combine (70% conf-weighted + 30% deep for auxiliary gesture)
            voice_gesture_embed = F.normalize((0.7 * vg_conf_weighted + 0.3 * vg_deep_fused), p=2, dim=1)
        
        return {
            'face_embedding': face_embed,
            'voice_embedding': voice_embed,
            'gesture_embedding': gesture_embed,
            'fusion_embedding': fusion_embed,
            'ensemble_embedding': ensemble_embed,
            'face_voice_embedding': face_voice_embed,
            'face_gesture_embedding': face_gesture_embed,
            'voice_gesture_embedding': voice_gesture_embed,
            'trimodal_embedding': trimodal_embed,
            'face_confidence': face_conf,
            'voice_confidence': voice_conf,
            'gesture_confidence': gesture_conf
        }
