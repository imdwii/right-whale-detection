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

class NARWAST(nn.Module):
    """Lightweight Audio Spectrogram Transformer for (B, 1, F, T) spectrograms."""
    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 4,
        patch_size: int = 16,
        patch_stride: int = 12,
        dropout: float = 0.2,
        max_patches: int = 512,
    ):
        super().__init__()
        self.patch_embed = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_stride,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, 1),
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, F, T) -> (B, embed_dim, F_p, T_p)
        patches = self.patch_embed(x)
        # Flatten spatial patch grid -> (B, N_patches, embed_dim)
        tokens = patches.flatten(2).transpose(1, 2)
        B, N, _ = tokens.shape

        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)
        tokens = self.pos_drop(tokens + self.pos_embed[:, : N + 1, :])

        encoded = self.encoder(tokens)
        cls_out = self.norm(encoded[:, 0])
        return self.head(cls_out)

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

class CRNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        conv_channels=(16, 32, 64),
        kernel_size: int = 3,
        freq_pool_size: int = 4,
        gru_hidden_size: int = 64,
        gru_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.3,
        use_batch_norm: bool = True,
    ):
        super().__init__()

        layers = []
        current_channels = in_channels

        # Convolutional feature extraction
        for i, out_channels in enumerate(conv_channels):

            layers.append(
                nn.Conv2d(
                    current_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    padding="same",
                )
            )

            if use_batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))

            layers.append(nn.ReLU())

            # Preserve more of the time dimension
            if i < 2:
                layers.append(nn.MaxPool2d((2, 2)))
            else:
                layers.append(nn.MaxPool2d((2, 1)))

            current_channels = out_channels

        self.features = nn.Sequential(*layers)

        # Reduce frequency dimension while preserving time
        self.freq_pool = nn.AdaptiveAvgPool2d(
            (freq_pool_size, None)
        )

        # Calculate input feature size for GRU
        gru_input_size = current_channels * freq_pool_size

        # Recurrent temporal feature extraction
        self.gru = nn.GRU(
            input_size=gru_input_size,
            hidden_size=gru_hidden_size,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        gru_output_size = gru_hidden_size * (
            2 if bidirectional else 1
        )

        # Binary classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_output_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # Extract convolutional features
        x = self.features(x)

        # Reduce frequency dimension
        x = self.freq_pool(x)

        # (B, C, F, T)
        B, C, F, T = x.shape

        # Convert feature maps into time sequences
        # (B, C, F, T) -> (B, T, C, F)
        x = x.permute(0, 3, 1, 2)

        # (B, T, C * F)
        x = x.reshape(B, T, C * F)

        # Learn temporal relationships
        x, _ = self.gru(x)

        # Average features across time
        x = x.mean(dim=1)

        # Return binary classification logit
        return self.classifier(x)

MODEL_REGISTRY = {
    "resnet18": lambda cfg: NARWResNet18(dropout=getattr(cfg, "dropout", 0.3)),
    "ast": lambda cfg: NARWAST(
        embed_dim=getattr(cfg, "ast_embed_dim", 192),
        num_heads=getattr(cfg, "ast_num_heads", 4),
        num_layers=getattr(cfg, "ast_num_layers", 4),
        patch_size=getattr(cfg, "ast_patch_size", 16),
        patch_stride=getattr(cfg, "ast_patch_stride", 12),
        dropout=getattr(cfg, "dropout", 0.2),
    ),
    "cnn2d": lambda cfg: CNN2D(
        in_channels=getattr(cfg, "in_channels", 1),
        conv_channels=getattr(cfg, "conv_channels", [16, 32, 64]),
        kernel_size=getattr(cfg, "kernel_size", 3),
        pool_size=getattr(cfg, "pool_size", 2),
        adaptive_pool_size=getattr(cfg, "adaptive_pool_size", 4),
        hidden_dim=getattr(cfg, "hidden_dim", 128),
        dropout=getattr(cfg, "dropout", 0.3),
        use_batch_norm=getattr(cfg, "use_batch_norm", True),
    ),
    "crnn": lambda cfg: CRNN(
        in_channels=getattr(cfg, "in_channels", 1),
        conv_channels=getattr(cfg, "conv_channels", (16, 32, 64)),
        kernel_size=getattr(cfg, "kernel_size", 3),
        freq_pool_size=getattr(cfg, "freq_pool_size", 4),
        gru_hidden_size=getattr(cfg, "gru_hidden_size", 64),
        gru_layers=getattr(cfg, "gru_layers", 1),
        bidirectional=getattr(cfg, "bidirectional", True),
        dropout=getattr(cfg, "dropout", 0.3),
        use_batch_norm=getattr(cfg, "use_batch_norm", True),
    ),
}

def build_model(cfg) -> nn.Module:
    arch = getattr(cfg, "model_arch", "resnet18").lower()
    if arch not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_arch='{arch}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[arch](cfg)
