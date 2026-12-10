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
    n_fft = pre.spec.n_fft
    hop_length = pre.spec.hop_length
    pre.spec = Conv1dPowerSpectrogram(n_fft=n_fft, hop_length=hop_length, window=pre.spec.window)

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

def _adaptive_to_fixed_avgpool(in_hw: tuple[int, int], out_hw: tuple[int | None, int | None]) -> nn.AvgPool2d:
    """
    Converts AdaptiveAvgPool2d(out_hw) for a known 2D input shape (H_in, W_in) into an
    equivalent fixed AvgPool2d(kernel_size, stride) supported by ONNX opset 17.
    """
    h_in, w_in = in_hw
    h_out = h_in if out_hw[0] is None else out_hw[0]
    w_out = w_in if out_hw[1] is None else out_hw[1]

    stride_h = h_in // h_out
    stride_w = w_in // w_out
    kernel_h = h_in - (h_out - 1) * stride_h
    kernel_w = w_in - (w_out - 1) * stride_w
    return nn.AvgPool2d(kernel_size=(kernel_h, kernel_w), stride=(stride_h, stride_w))

def make_onnx_safe_model(model: nn.Module, sample_spec: torch.Tensor) -> nn.Module:
    """
    Replaces every nn.AdaptiveAvgPool2d inside `model` with an exact fixed nn.AvgPool2d
    calculated from the concrete 3.0s spectrogram dimensions so ONNX opset 17 exports cleanly.
    """
    replacements: dict[str, nn.Module] = {}
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.AdaptiveAvgPool2d):
            out_size = mod.output_size if isinstance(mod.output_size, tuple) else (mod.output_size, mod.output_size)

            def make_hook(mod_name: str, target_hw: tuple[int | None, int | None]):
                def hook(_m, inputs, _outputs):
                    _, _, h_in, w_in = inputs[0].shape
                    replacements[mod_name] = _adaptive_to_fixed_avgpool((int(h_in), int(w_in)), target_hw)
                return hook

            hooks.append(mod.register_forward_hook(make_hook(name, out_size)))

    with torch.no_grad():
        model(sample_spec)

    for h in hooks:
        h.remove()

    for mod_name, fixed_pool in replacements.items():
        parts = mod_name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], fixed_pool)

    return model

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

    arch = cfg_dict.get("model_arch") or cfg_dict.get("model")
    if arch is None:
        stem = ckpt_path.stem.lower()
        for candidate in ("crnn", "cnn2d", "ast", "resnet18"):
            if candidate in stem:
                arch = candidate
                break
        else:
            arch = "resnet18"
    cfg_dict["model_arch"] = arch
    cfg = SimpleNamespace(**cfg_dict)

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

    dummy_input = torch.randn(1, 3000, dtype=torch.float32)
    with torch.no_grad():
        sample_spec = onnx_pre(dummy_input)
        ref_prob = EndToEndDetector(ref_pre, model).eval()(dummy_input).item()

    onnx_model = make_onnx_safe_model(model, sample_spec)
    onnx_wrapper = EndToEndDetector(onnx_pre, onnx_model).eval()

    with torch.no_grad():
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
    export_checkpoint(Path("checkpoints/best_cnn2d_fdiicmu1.pt"), Path("models/cnn2d.onnx"))
    export_checkpoint(Path("checkpoints/best_crnn_g5e37224.pt"), Path("models/crnn.onnx"))
