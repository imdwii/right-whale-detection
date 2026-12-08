
import torch
import torch.nn as nn
import torchaudio.transforms as T

class LogSpecPreprocessor(nn.Module):
    def __init__(self, n_fft: int = 256, hop_length: int = 32):
        super().__init__()
        self.spec = T.Spectrogram(n_fft=n_fft, hop_length=hop_length, power=2.0)
        # Apply 2 light frequency masks (<= 39 Hz each) and 1 short time mask (<= 384 ms)
        self.freq_mask_1 = T.FrequencyMasking(freq_mask_param=10, iid_masks=True)
        self.freq_mask_2 = T.FrequencyMasking(freq_mask_param=8, iid_masks=True)
        self.time_mask = T.TimeMasking(time_mask_param=12, iid_masks=True)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        # Waveforms: (B, 3000) -> S: (B, 129, 94)
        S = self.spec(waveforms)
        S_db = 10.0 * torch.log10(S + 1e-10)

        # Per-frequency-bin z-score normalization across time (dim=-1)
        # Suppresses stationary horizontal tonals (80/110/120/155 Hz) and equalizes A/B/C gain
        mean = S_db.mean(dim=-1, keepdim=True)
        std = S_db.std(dim=-1, keepdim=True) + 1e-6
        S_norm = (S_db - mean) / std

        # Add channel dim: (B, 1, 129, 94)
        S_norm = S_norm.unsqueeze(1)

        # Run SpecAugment only when training
        if self.training:
            S_norm = self.freq_mask_1(S_norm)
            S_norm = self.freq_mask_2(S_norm)
            S_norm = self.time_mask(S_norm)

        return S_norm