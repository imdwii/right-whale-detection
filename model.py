import torch
import torch.nn as nn
import torchaudio.transforms as T
from torchvision.models import resnet18

class LogSpecPreprocessor(nn.Module):
    def __init__(
        self, 
        n_fft: int = 256, 
        hop_length: int = 32, 
        freq_mask_param: int = 10,
        time_mask_param: int = 12,
        use_frame_median: bool = True,
    ):
        super().__init__()
        self.spec = T.Spectrogram(n_fft=n_fft, hop_length=hop_length, power=2.0)
        self.freq_mask_1 = T.FrequencyMasking(freq_mask_param=freq_mask_param, iid_masks=True)
        self.freq_mask_2 = T.FrequencyMasking(freq_mask_param=max(2, freq_mask_param - 2), iid_masks=True)
        self.time_mask = T.TimeMasking(time_mask_param=time_mask_param, iid_masks=True)
        self.use_frame_median = use_frame_median

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        # Waveforms: (B, 3000) -> S: (B, 129, 94)
        S = self.spec(waveforms)
        S_db = 10.0 * torch.log10(S + 1e-10)

        # Per-frequency-bin z-score normalization across time (dim=-1)
        # Suppresses stationary horizontal tonals (80/110/120/155 Hz) and equalizes A/B/C gain
        mean = S_db.mean(dim=-1, keepdim=True)
        std = S_db.std(dim=-1, keepdim=True) + 1e-6
        S_norm = (S_db - mean) / std

        if self.use_frame_median:
            frame_median = S_norm.median(dim=1, keepdim=True).values
            S_norm = S_norm - frame_median

        # Add channel dim: (B, 1, 129, 94)
        S_norm = S_norm.unsqueeze(1)

        # Run SpecAugment only when training
        if self.training:
            S_norm = self.freq_mask_1(S_norm)
            S_norm = self.freq_mask_2(S_norm)
            S_norm = self.time_mask(S_norm)

        return S_norm

class NARWResNet18(nn.Module):
    def __init__(self, dropout: float = 0.3):
        super().__init__()
        backbone = resnet18(weights=None)
        # Replace 7x7 stride-2 ImageNet stem with 3x3 stride-1 conv for 1-channel 129x94 spectrograms
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    class CNN2D(nn.Module):
        def __init__(
            self,
            in_channels: int = 1,
            conv_channels: list[int] = (16, 32, 64),
            kernel_size: int = 3,
            pool_size: int = 2,
            adaptive_pool_size: int = 4,
            hidden_dim: int = 128,
            dropout: float = 0.3,
            use_batch_norm: bool = True,
        ):
            super().__init__()

            layers = []
            current_channels = in_channels

            # Build convolutional layers
            for out_channels in conv_channels:

                layers.append(
                    nn.Conv2d(
                        in_channels=current_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        padding="same"
                    )
                )

                if use_batch_norm:
                    layers.append(nn.BatchNorm2d(out_channels))

                layers.append(nn.ReLU())
                layers.append(nn.MaxPool2d(pool_size))

                current_channels = out_channels

            # Standardize final feature map dimensions
            layers.append(
                nn.AdaptiveAvgPool2d(
                    (adaptive_pool_size, adaptive_pool_size)
                )
            )

            self.features = nn.Sequential(*layers)

            # Calculate flattened feature size
            flattened_size = (
                current_channels * adaptive_pool_size ** 2
            )

            # Classification layers
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(flattened_size, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.features(x)
            x = self.classifier(x)

            return x