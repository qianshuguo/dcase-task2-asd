"""
Spatial-aware frozen-embedding anomaly detectors for DCASE 2026 Task 2.

The core idea is borrowed from strong DCASE 2025 systems: use generic/frozen
pre-trained audio encoders and memory-bank distance scoring, but adapt it to the
2026 near/far two-channel setting by extracting multiple spatial views.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dcase2026_data import DCASEClip, load_audio_stereo, make_spatial_views, group_key


# -----------------------------------------------------------------------------
# Frozen mono encoders
# -----------------------------------------------------------------------------
class FrozenBEATsEncoder(nn.Module):
    """Mean-pooled frozen Microsoft BEATs encoder for mono waveforms."""

    def __init__(self, model_name: str = "./BEATs_iter3_plus.pt", device: str | torch.device = "cuda"):
        super().__init__()
        from BEATs import BEATs, BEATsConfig

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_name, map_location="cpu")
        cfg = BEATsConfig(checkpoint["cfg"])

        self.model = BEATs(cfg)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad = False

    def _prepare(self, waveforms) -> torch.Tensor:
        if not isinstance(waveforms, torch.Tensor):
            waveforms = torch.tensor(np.asarray(waveforms), dtype=torch.float32)
        x = waveforms.detach().float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() != 2:
            raise ValueError(f"FrozenBEATsEncoder expects mono [B, L], got {tuple(x.shape)}")
        return x.to(self.device)

    @torch.inference_mode()
    def forward(self, waveforms) -> torch.Tensor:
        x = self._prepare(waveforms)
        padding_mask = torch.zeros(x.shape, dtype=torch.bool, device=self.device)
        features, frame_padding_mask = self.model.extract_features(x, padding_mask=padding_mask)

        if frame_padding_mask is not None:
            valid_mask = ~frame_padding_mask
            pooled = (features * valid_mask.unsqueeze(-1)).sum(dim=1) / valid_mask.sum(dim=1, keepdim=True).clamp_min(1e-9)
        else:
            pooled = features.mean(dim=1)
        return pooled.float()


class FrozenPANNsEncoder(nn.Module):
    """Frozen PANNs Cnn14 encoder for mono waveforms."""

    def __init__(
        self,
        checkpoint_path: str = "./Cnn14_mAP=0.431.pth",
        input_sample_rate: int = 16000,
        pann_sample_rate: int = 32000,
        device: str | torch.device = "cuda",
        window_size: int = 1024,
        hop_size: int = 320,
        mel_bins: int = 64,
        fmin: int = 50,
        fmax: int = 14000,
        classes_num: int = 527,
        normalize_output: bool = True,
    ):
        super().__init__()
        from panns_models import Cnn14

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.input_sample_rate = input_sample_rate
        self.pann_sample_rate = pann_sample_rate
        self.normalize_output = normalize_output

        self.model = Cnn14(
            sample_rate=pann_sample_rate,
            window_size=window_size,
            hop_size=hop_size,
            mel_bins=mel_bins,
            fmin=fmin,
            fmax=fmax,
            classes_num=classes_num,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
        state_dict = {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad = False

        self.resampler = None
        if input_sample_rate != pann_sample_rate:
            try:
                import torchaudio
                self.resampler = torchaudio.transforms.Resample(input_sample_rate, pann_sample_rate).to(self.device)
            except Exception:
                self.resampler = None

    def _prepare(self, waveforms) -> torch.Tensor:
        if not isinstance(waveforms, torch.Tensor):
            waveforms = torch.tensor(np.asarray(waveforms), dtype=torch.float32)
        x = waveforms.detach().float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() != 2:
            raise ValueError(f"FrozenPANNsEncoder expects mono [B, L], got {tuple(x.shape)}")
        return x.to(self.device)

    def _resample_if_needed(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_sample_rate == self.pann_sample_rate:
            return x
        if self.resampler is not None:
            return self.resampler(x)
        scale = self.pann_sample_rate / self.input_sample_rate
        target_len = int(round(x.shape[-1] * scale))
        return F.interpolate(x.unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)

    @torch.inference_mode()
    def forward(self, waveforms) -> torch.Tensor:
        x = self._prepare(waveforms)
        x = self._resample_if_needed(x)
        out = self.model(x)
        if not isinstance(out, dict) or "embedding" not in out:
            raise RuntimeError("Unsupported PANNs output. Expected dict with key 'embedding'.")
        emb = out["embedding"].float()
        return F.normalize(emb, p=2, dim=-1) if self.normalize_output else emb


# -----------------------------------------------------------------------------
# Spatial wrapper
# -----------------------------------------------------------------------------
class SpatialMultiViewEncoder(nn.Module):
    """Turn any mono frozen encoder into a near/far-aware encoder.

    We do not modify the pre-trained first layer.  Instead, we pass four mono
    views through the same mono encoder: near, far, near-far, and near+far/2.
    Then we concatenate all view embeddings plus |near_emb - far_emb|.
    """

    def __init__(self, mono_encoder: nn.Module, views: Sequence[str] = ("near", "far", "diff", "sum"), normalize_output: bool = True):
        super().__init__()
        self.mono_encoder = mono_encoder
        self.views = tuple(views)
        self.normalize_output = normalize_output

    @torch.inference_mode()
    def forward(self, stereo_or_mono) -> torch.Tensor:
        stereo = stereo_or_mono.detach().cpu().numpy() if isinstance(stereo_or_mono, torch.Tensor) else np.asarray(stereo_or_mono, dtype=np.float32)
        mono_views = make_spatial_views(stereo, views=self.views)
        # Encode views in one mini-batch for speed.
        max_len = max(v.shape[-1] for v in mono_views)
        batch = torch.zeros(len(mono_views), max_len, dtype=torch.float32)
        for i, v in enumerate(mono_views):
            batch[i, : v.shape[-1]] = torch.from_numpy(np.asarray(v, dtype=np.float32))
        emb = self.mono_encoder(batch)
        pieces = [emb[i : i + 1] for i in range(emb.shape[0])]
        if "near" in self.views and "far" in self.views:
            near_idx = self.views.index("near")
            far_idx = self.views.index("far")
            pieces.append(torch.abs(emb[near_idx : near_idx + 1] - emb[far_idx : far_idx + 1]))
        out = torch.cat(pieces, dim=-1)
        return F.normalize(out, p=2, dim=-1) if self.normalize_output else out


# -----------------------------------------------------------------------------
# Memory-bank scoring with domain-wise local density normalization
# -----------------------------------------------------------------------------
def _pairwise_dist(x: torch.Tensor, y: torch.Tensor, metric: str = "cosine") -> torch.Tensor:
    if metric == "cosine":
        x = F.normalize(x, p=2, dim=1)
        y = F.normalize(y, p=2, dim=1)
        return 1.0 - x @ y.T
    if metric == "euclidean":
        return torch.cdist(x, y, p=2)
    raise ValueError(f"Unsupported metric: {metric}")


def _safe_std(x: torch.Tensor) -> torch.Tensor:
    if x.numel() <= 1:
        return torch.tensor(1.0, dtype=x.dtype)
    return x.std(unbiased=False).clamp_min(1e-8)


@dataclass
class BankStats:
    mean: float
    std: float


class DomainWiseLDKNNDetector:
    """One detector per machine/section using source and target normal banks.

    Score = min(domain-wise locally-density-normalized KNN score).  This is
    safer than using test-set normalization and matches the spirit of GenRep-like
    DCASE 2025 systems.
    """

    def __init__(
        self,
        encoder: nn.Module,
        target_sr: int = 16000,
        metric: str = "cosine",
        query_k: int = 5,
        density_k_source: int = 16,
        density_k_target: int = 9,
        device: str | torch.device = "cuda",
    ):
        self.encoder = encoder
        self.target_sr = target_sr
        self.metric = metric
        self.query_k = query_k
        self.density_k_source = density_k_source
        self.density_k_target = density_k_target
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.banks: Dict[Tuple[str, str, str], torch.Tensor] = {}
        self.densities: Dict[Tuple[str, str, str], torch.Tensor] = {}
        self.group_stats: Dict[Tuple[str, str], BankStats] = {}

    @torch.inference_mode()
    def encode_clip(self, clip: DCASEClip) -> torch.Tensor:
        stereo = load_audio_stereo(clip.path, target_sr=self.target_sr)
        emb = self.encoder(stereo).detach().cpu().float()
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
        return F.normalize(emb, p=2, dim=1)

    @torch.inference_mode()
    def encode_clips(self, clips: Sequence[DCASEClip]) -> torch.Tensor:
        embs = [self.encode_clip(c) for c in clips]
        return torch.cat(embs, dim=0) if embs else torch.empty(0, 1)

    def _density_for_bank(self, bank: torch.Tensor, density_k: int) -> torch.Tensor:
        if bank.shape[0] <= 1:
            return torch.ones(bank.shape[0], dtype=torch.float32)
        d = _pairwise_dist(bank, bank, metric=self.metric)
        d.fill_diagonal_(float("inf"))
        k = min(density_k, bank.shape[0] - 1)
        vals, _ = torch.topk(d, k=k, largest=False, dim=1)
        return vals.mean(dim=1).clamp_min(1e-8)

    def fit(self, train_clips: Sequence[DCASEClip]) -> "DomainWiseLDKNNDetector":
        grouped: Dict[Tuple[str, str, str], List[DCASEClip]] = defaultdict(list)
        for c in train_clips:
            domain = c.domain or "source"
            grouped[(c.machine_type, c.section, domain)].append(c)

        for key, clips in grouped.items():
            bank = self.encode_clips(clips)
            if bank.shape[0] == 0:
                continue
            self.banks[key] = bank
            density_k = self.density_k_target if key[2] == "target" else self.density_k_source
            self.densities[key] = self._density_for_bank(bank, density_k=density_k)
            print(f"Fitted {key}: {len(clips)} clips, dim={bank.shape[1]}")

        self._fit_group_standardizers()
        return self

    def _raw_score_against_bank(self, query: torch.Tensor, bank_key: Tuple[str, str, str]) -> torch.Tensor:
        bank = self.banks[bank_key]
        density = self.densities[bank_key]
        d = _pairwise_dist(query, bank, metric=self.metric)  # [B, N]
        if self.query_k <= 1:
            normalized = d / density.unsqueeze(0)
            return normalized.min(dim=1).values
        k = min(self.query_k, bank.shape[0])
        # Use density-normalized distance before selecting neighbors.
        normalized = d / density.unsqueeze(0)
        vals, _ = torch.topk(normalized, k=k, largest=False, dim=1)
        return vals.mean(dim=1)

    def _score_embedding_raw(self, emb: torch.Tensor, machine_type: str, section: str) -> torch.Tensor:
        candidate_scores = []
        for domain in ("source", "target"):
            key = (machine_type, section, domain)
            if key in self.banks:
                candidate_scores.append(self._raw_score_against_bank(emb, key))
        if not candidate_scores:
            # Last resort: use any bank matching machine type, then any global bank.
            fallback_keys = [k for k in self.banks if k[0] == machine_type] or list(self.banks.keys())
            if not fallback_keys:
                raise RuntimeError("Detector has no fitted banks.")
            candidate_scores = [self._raw_score_against_bank(emb, k) for k in fallback_keys]
        return torch.stack(candidate_scores, dim=0).min(dim=0).values

    def _fit_group_standardizers(self) -> None:
        """Training-only score standardization, never test labels/statistics."""
        for machine, section in sorted({(k[0], k[1]) for k in self.banks}):
            raw_scores = []
            for domain in ("source", "target"):
                key = (machine, section, domain)
                if key not in self.banks:
                    continue
                bank = self.banks[key]
                if bank.shape[0] <= 1:
                    continue
                # Approximate leave-one-out by scoring bank samples against all banks.
                s = self._score_embedding_raw(bank, machine, section)
                raw_scores.append(s)
            if raw_scores:
                scores = torch.cat(raw_scores)
                self.group_stats[(machine, section)] = BankStats(mean=float(scores.mean()), std=float(_safe_std(scores)))
            else:
                self.group_stats[(machine, section)] = BankStats(mean=0.0, std=1.0)

    @torch.inference_mode()
    def score_clips(self, clips: Sequence[DCASEClip], standardize: bool = True) -> np.ndarray:
        out = []
        for c in clips:
            emb = self.encode_clip(c)
            raw = self._score_embedding_raw(emb, c.machine_type, c.section).item()
            if standardize:
                stats = self.group_stats.get((c.machine_type, c.section), BankStats(0.0, 1.0))
                raw = (raw - stats.mean) / max(stats.std, 1e-8)
            out.append(float(raw))
        return np.asarray(out, dtype=np.float64)


class DomainWiseClusteredLDKNNDetector(DomainWiseLDKNNDetector):
    """Domain-wise LDKNN with unsupervised normal-mode clustering.

    Instead of one large source/target memory bank per machine section,
    this splits each normal bank into K clusters and scores against the closest
    cluster. This can help when normal data contains multiple operating modes.
    """

    DEFAULT_CLUSTER_MODES = 3

    def __init__(self, *args, cluster_modes: Optional[int] = None, min_cluster_size: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        self.cluster_modes = int(cluster_modes or self.DEFAULT_CLUSTER_MODES)
        self.min_cluster_size = int(min_cluster_size)

    def fit(self, train_clips: Sequence[DCASEClip]) -> "DomainWiseClusteredLDKNNDetector":
        from collections import defaultdict
        from sklearn.cluster import MiniBatchKMeans

        grouped = defaultdict(list)
        for c in train_clips:
            grouped[(c.machine_type, c.section, c.domain)].append(c)

        self.banks.clear()
        self.densities.clear()
        self.group_stats.clear()

        for key, clips in sorted(grouped.items()):
            machine, section, domain = key
            bank = self.encode_clips(clips)

            if bank.shape[0] == 0:
                continue

            n = bank.shape[0]
            max_reasonable_clusters = max(1, n // max(1, self.min_cluster_size))
            k = min(self.cluster_modes, max_reasonable_clusters)

            # Important: source has many normal clips, target has only a few.
            # Cluster source normal modes, but keep target as one stable bank.
            if domain == "target":
                k = 1

            if k <= 1:
                cluster_key = (machine, section, f"{domain}_c0")
                self.banks[cluster_key] = bank
                density_k = self.density_k_target if domain == "target" else self.density_k_source
                self.densities[cluster_key] = self._density_for_bank(bank, density_k=density_k)
                print(f"Fitted {cluster_key}: {len(clips)} clips, dim={bank.shape[1]}")
                continue

            X = bank.detach().cpu().numpy()
            kmeans = MiniBatchKMeans(
                n_clusters=k,
                random_state=0,
                n_init=10,
                batch_size=min(256, n),
            )
            labels = kmeans.fit_predict(X)

            for i in range(k):
                idx = np.where(labels == i)[0]
                if len(idx) == 0:
                    continue

                sub_bank = bank[torch.as_tensor(idx, dtype=torch.long)]
                cluster_key = (machine, section, f"{domain}_c{i}")
                self.banks[cluster_key] = sub_bank

                density_k = self.density_k_target if domain == "target" else self.density_k_source
                self.densities[cluster_key] = self._density_for_bank(sub_bank, density_k=density_k)

                print(
                    f"Fitted {cluster_key}: {sub_bank.shape[0]} / {len(clips)} clips, "
                    f"dim={sub_bank.shape[1]}"
                )

        self._fit_group_stats()
        return self

    def _score_embedding_raw(self, emb: torch.Tensor, machine_type: str, section: str) -> torch.Tensor:
        candidate_scores = []

        # Any cluster belonging to the same machine and section is valid.
        for key in sorted(self.banks):
            if key[0] == machine_type and key[1] == section:
                candidate_scores.append(self._raw_score_against_bank(emb, key))

        if not candidate_scores:
            fallback_keys = [k for k in self.banks if k[0] == machine_type] or list(self.banks.keys())
            if not fallback_keys:
                raise RuntimeError("Detector has no fitted banks.")
            candidate_scores = [self._raw_score_against_bank(emb, k) for k in fallback_keys]

        return torch.stack(candidate_scores, dim=0).min(dim=0).values

    def _fit_group_stats(self):
        """Training-only score standardization using clustered banks."""
        for machine, section in sorted({(k[0], k[1]) for k in self.banks}):
            raw_scores = []

            for key, bank in self.banks.items():
                if key[0] != machine or key[1] != section:
                    continue
                if bank.shape[0] <= 1:
                    continue

                s = self._score_embedding_raw(bank, machine, section)
                raw_scores.append(s)

            if raw_scores:
                scores = torch.cat(raw_scores)
                self.group_stats[(machine, section)] = BankStats(
                    mean=float(scores.mean()),
                    std=float(_safe_std(scores)),
                )



class FrozenEATEncoder(nn.Module):
    """Frozen EAT encoder using Hugging Face remote-code model and Kaldi fbank input."""

    def __init__(
        self,
        model_name: str = "worstchan/EAT-base_epoch30_finetune_AS2M",
        sample_rate: int = 16000,
        target_length: int = 1024,
        norm_mean: float = -4.268,
        norm_std: float = 4.569,
        device: str | torch.device = "cuda",
        normalize_output: bool = True,
    ):
        super().__init__()

        import torch.nn as _nn
        from transformers import AutoModel

        # Workaround for newer Transformers expecting all_tied_weights_keys.
        if not hasattr(_nn.Module, "_eat_original_getattr"):
            _nn.Module._eat_original_getattr = _nn.Module.__getattr__

            def _eat_patched_getattr(self, name):
                if name == "all_tied_weights_keys":
                    return {}
                return _nn.Module._eat_original_getattr(self, name)

            _nn.Module.__getattr__ = _eat_patched_getattr

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sample_rate = sample_rate
        self.target_length = target_length
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.normalize_output = normalize_output

        print(f"Loading frozen EAT model: {model_name}")
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
        ).eval().to(self.device)

        for param in self.model.parameters():
            param.requires_grad = False

    def _wav_to_mel(self, wav: torch.Tensor) -> torch.Tensor:
        import torchaudio

        wav = wav.float().to(self.device)
        wav = wav - wav.mean()

        mel = torchaudio.compliance.kaldi.fbank(
            wav.unsqueeze(0),
            htk_compat=True,
            sample_frequency=self.sample_rate,
            use_energy=False,
            window_type="hanning",
            num_mel_bins=128,
            dither=0.0,
            frame_shift=10,
        )

        n_frames = mel.shape[0]
        if n_frames < self.target_length:
            pad = torch.zeros(
                self.target_length - n_frames,
                mel.shape[1],
                device=mel.device,
                dtype=mel.dtype,
            )
            mel = torch.cat([mel, pad], dim=0)
        else:
            mel = mel[: self.target_length, :]

        mel = (mel - self.norm_mean) / (self.norm_std * 2)
        return mel

    @torch.inference_mode()
    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        if not isinstance(waveforms, torch.Tensor):
            waveforms = torch.as_tensor(waveforms, dtype=torch.float32)

        x = waveforms.detach().float()

        if x.dim() == 1:
            x = x.unsqueeze(0)

        if x.dim() != 2:
            raise ValueError(f"EAT expects waveform shape [T] or [B,T], got {tuple(x.shape)}")

        mels = torch.stack([self._wav_to_mel(x[i]) for i in range(x.shape[0])], dim=0)
        mels = mels.unsqueeze(1)  # [B, 1, T, F]

        feat = self.model.extract_features(mels)

        if isinstance(feat, (tuple, list)):
            feat = feat[0]

        feat = feat.float()

        if feat.dim() == 3:
            emb = feat.mean(dim=1)
        elif feat.dim() == 4:
            emb = feat.flatten(start_dim=1)
        else:
            emb = feat

        if self.normalize_output:
            emb = F.normalize(emb, p=2, dim=-1)

        return emb



class FrozenCEDEncoder(nn.Module):
    """
    Frozen CED encoder using penultimate classifier input as embedding.

    This is closer to the CED paper's transfer setup than using final 527 AudioSet logits.
    """

    def __init__(
        self,
        model_name: str = "mispeech/ced-base",
        sample_rate: int = 16000,
        device: str | torch.device = "cuda",
        normalize_output: bool = True,
    ):
        super().__init__()

        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sample_rate = sample_rate
        self.normalize_output = normalize_output
        self._ced_penultimate = None

        print(f"Loading frozen CED model: {model_name}")

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        self.model = AutoModelForAudioClassification.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        self.model.eval().to(self.device)

        for param in self.model.parameters():
            param.requires_grad = False

        # Capture the input to the final AudioSet classifier layer.
        # This should be the penultimate CED representation.
        def _capture_penultimate(module, module_inputs, module_output):
            if module_inputs and isinstance(module_inputs[0], torch.Tensor):
                self._ced_penultimate = module_inputs[0].detach()

        candidates = []
        for m in self.model.modules():
            if isinstance(m, nn.Linear) and getattr(m, "out_features", None) == 527:
                candidates.append(m)

        self._ced_hook = None
        if candidates:
            final_linear = candidates[-1]
            self._ced_hook = final_linear.register_forward_hook(_capture_penultimate)
            print(
                f"CED penultimate hook attached: "
                f"in_features={final_linear.in_features}, out_features={final_linear.out_features}"
            )
        else:
            print("WARNING: Could not find final 527-class Linear layer. Falling back to logits.")

    @torch.inference_mode()
    def forward(self, waveforms):
        if isinstance(waveforms, torch.Tensor):
            x = waveforms.detach().cpu().float()
            if x.dim() == 1:
                wavs = [x.numpy()]
            elif x.dim() == 2:
                wavs = [x[i].numpy() for i in range(x.shape[0])]
            else:
                raise ValueError(f"CED expects waveform shape [T] or [B,T], got {tuple(x.shape)}")
        else:
            arr = np.asarray(waveforms, dtype=np.float32)
            if arr.ndim == 1:
                wavs = [arr]
            elif arr.ndim == 2:
                wavs = [arr[i] for i in range(arr.shape[0])]
            else:
                raise ValueError(f"CED expects waveform shape [T] or [B,T], got {arr.shape}")

        inputs = self.feature_extractor(
            wavs,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        self._ced_penultimate = None
        output = self.model(**inputs)

        emb = self._ced_penultimate

        if emb is None:
            # Fallback, but this is the weaker representation.
            emb = output.logits.float()
        else:
            emb = emb.float()
            if emb.dim() == 3:
                emb = emb.mean(dim=1)
            elif emb.dim() > 3:
                emb = emb.flatten(start_dim=1)

        if self.normalize_output:
            emb = F.normalize(emb, p=2, dim=-1)

        return emb


class FusedAnomalySystem:
    """Average standardized scores from several detectors."""

    def __init__(self, detectors: Dict[str, DomainWiseLDKNNDetector], weights: Optional[Dict[str, float]] = None):
        self.detectors = detectors
        if weights is None:
            weights = {name: 1.0 for name in detectors}
        total = sum(float(v) for v in weights.values()) or 1.0
        self.weights = {k: float(v) / total for k, v in weights.items() if k in detectors}

    def fit(self, train_clips: Sequence[DCASEClip]) -> "FusedAnomalySystem":
        for name, det in self.detectors.items():
            print(f"\n=== Fitting detector: {name} ===")
            det.fit(train_clips)
        return self

    def score_clips(self, clips: Sequence[DCASEClip]) -> np.ndarray:
        fused = np.zeros(len(clips), dtype=np.float64)
        for name, det in self.detectors.items():
            w = self.weights.get(name, 0.0)
            if w == 0.0:
                continue
            print(f"Scoring with {name} (weight={w:.3f})")
            fused += w * det.score_clips(clips, standardize=True)
        return fused
