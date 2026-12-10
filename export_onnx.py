from pathlib import Path
from types import SimpleNamespace
import types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import LogSpecPreprocessor, build_model

class Conv1dPowerSpectrogram(nn.Module):
    """
    Exact real-valued ONNX-compatible replacement for torchaudio.transforms.Spectrogram(power=2.0).
    Uses fixed cosine and sine Conv1d filterbanks with center=True reflect padding.
    """

    def __init__(self, n_fft: int, hop_length: int, window: torch.Tensor):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.pad = n_fft // 2

        n_bins = n_fft // 2 + 1
        k = torch.arange(n_bins, dtype=torch.float32).unsqueeze(1)  # (F, 1)
        n = torch.arange(n_fft, dtype=torch.float32).unsqueeze(0)   # (1, N)
        angles = -2.0 * np.pi * k * n / n_fft

        win = window.detach().cpu().float().unsqueeze(0)
        cos_basis = (torch.cos(angles) * win).unsqueeze(1)  # (F, 1, N)
        sin_basis = (torch.sin(angles) * win).unsqueeze(1)  # (F, 1, N)

        self.register_buffer("cos_basis", cos_basis)
        self.register_buffer("sin_basis", sin_basis)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        x = F.pad(waveform.unsqueeze(1), (self.pad, self.pad), mode="reflect")
        re = F.conv1d(x, self.cos_basis, stride=self.hop_length)
        im = F.conv1d(x, self.sin_basis, stride=self.hop_length)
        return re.pow(2) + im.pow(2)

def make_onnx_safe_preprocessor(pre: LogSpecPreprocessor) -> LogSpecPreprocessor:
    # Swap torchaudio Spectrogram with pure-Conv1d real-valued power spectrogram
    n_fft = pre.spec.n_fft
    hop_length = pre.spec.hop_length
    pre.spec = Conv1dPowerSpectrogram(n_fft=n_fft, hop_length=hop_length, window=pre.spec.window)

    # Patch both torch.median and torch.Tensor.median during forward trace
    orig_forward = pre.forward

    def onnx_forward(self, waveform: torch.Tensor) -> torch.Tensor:
        real_fn_median = torch.median
        real_tensor_median = torch.Tensor.median

        def sort_median(input_t: torch.Tensor, dim: int = -1, keepdim: bool = False):
            sorted_vals, _ = torch.sort(input_t, dim=dim)
            mid = input_t.shape[dim] // 2
            med = sorted_vals.select(dim, mid)
            if keepdim:
                med = med.unsqueeze(dim)
            return SimpleNamespace(values=med, indices=None)

        torch.median = sort_median
        torch.Tensor.median = sort_median
        try:
            return orig_forward(waveform)
        finally:
            torch.median = real_fn_median
            torch.Tensor.median = real_tensor_median

    pre.forward = types.MethodType(onnx_forward, pre)
    return pre

class EndToEndDetector(nn.Module):
    def __init__(self, preprocessor: nn.Module, classifier: nn.Module):
        super().__init__()
        self.preprocessor = preprocessor
        self.classifier = classifier

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        spec = self.preprocessor(waveform)
        logits = self.classifier(spec).squeeze(-1)
        return torch.sigmoid(logits)

def export_checkpoint(ckpt_path: Path, out_onnx_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt.get("config", {}))
    cfg_dict.setdefault("model_arch", "resnet18")
    cfg = SimpleNamespace(**cfg_dict)

    # Compute exact reference output from the original unmodified preprocessor
    ref_pre = LogSpecPreprocessor(
        n_fft=256,
        hop_length=getattr(cfg, "hop_length", 32),
        use_frame_median=getattr(cfg, "use_frame_median", True),
    )
    ref_pre.load_state_dict(ckpt["preprocessor_state_dict"])
    ref_pre.eval()

    onnx_pre = LogSpecPreprocessor(
        n_fft=256,
        hop_length=getattr(cfg, "hop_length", 32),
        use_frame_median=getattr(cfg, "use_frame_median", True),
    )
    onnx_pre.load_state_dict(ckpt["preprocessor_state_dict"])
    onnx_pre.eval()
    onnx_pre = make_onnx_safe_preprocessor(onnx_pre)

    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ref_wrapper = EndToEndDetector(ref_pre, model).eval()
    onnx_wrapper = EndToEndDetector(onnx_pre, model).eval()

    dummy_input = torch.randn(1, 3000, dtype=torch.float32)
    with torch.no_grad():
        ref_prob = ref_wrapper(dummy_input).item()
        onnx_prob = onnx_wrapper(dummy_input).item()

    assert abs(ref_prob - onnx_prob) < 1e-4, f"Parity mismatch: {ref_prob} vs {onnx_prob}"

    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        onnx_wrapper,
        dummy_input,
        str(out_onnx_path),
        input_names=["waveform"],
        output_names=["probability"],
        dynamic_axes={"waveform": {0: "batch"}, "probability": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(
        f"Exported {out_onnx_path} ({out_onnx_path.stat().st_size / 1e6:.2f} MB) | "
        f"PyTorch={ref_prob:.5f}, ONNX-wrapper={onnx_prob:.5f}"
    )

if __name__ == "__main__":
    export_checkpoint(Path("checkpoints/best_resnet18.pt"), Path("models/resnet18.onnx"))
    export_checkpoint(Path("checkpoints/best_ast.pt"), Path("models/ast.onnx"))