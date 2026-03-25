"""
model_loader.py
Loads any of the 8 model architectures from a .pkl / .pth file.
Tries state-dict, full-model-torch, and raw-pickle strategies.
Shows per-strategy errors so failures are diagnosable.
"""
import os
import pickle
import torch

# Import from src.models if available, else fall back to advanced_models
try:
    from src.models import MODEL_REGISTRY, TCN
except ImportError:
    try:
        from models import MODEL_REGISTRY, TCN
    except ImportError:
        from src.advanced_models import TCN
        MODEL_REGISTRY = {'TCN': TCN}


def _detect_input_size(state_dict: dict, fallback: int) -> int:
    """Infer input_size from the first weight tensor in the state dict."""
    for key, val in state_dict.items():
        if not isinstance(val, torch.Tensor) or val.dim() < 2:
            continue
        # Conv1d: weight shape (out_ch, in_ch, kernel)  → in_ch is dim 1
        # Linear: weight shape (out, in)               → in is dim 1
        return int(val.shape[1])
    return fallback


def _infer_class_from_filename(path: str):
    name = os.path.basename(path).replace(".pkl", "").replace(".pth", "")
    # Try exact match first, then partial
    for key, cls in MODEL_REGISTRY.items():
        if key.lower() == name.lower():
            return cls
    for key, cls in MODEL_REGISTRY.items():
        if key.lower() in name.lower():
            return cls
    return TCN   # default to TCN (the saved model in the repo)


def load_model(model_path: str, input_size: int = 30,
               device: torch.device = None):
    """
    Returns (model, model_class_name) or raises RuntimeError with diagnostics.
    Tries 4 strategies in order:
      1. torch.load → state dict  (saved via torch.save(model.state_dict(), …))
      2. torch.load → full Module (saved via torch.save(model, …))
      3. pickle.load → state dict (saved via pickle.dump(model.state_dict(), …))
      4. pickle.load → full Module
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    ModelClass = _infer_class_from_filename(model_path)
    errors = []

    # ── Strategy 1: torch.load → state dict ────────────────────────────────
    try:
        obj = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(obj, dict):
            detected = _detect_input_size(obj, input_size)
            model = ModelClass(input_size=detected).to(device)
            model.load_state_dict(obj)
            model.eval()
            return model, ModelClass.__name__
    except Exception as e:
        errors.append(f"Strategy 1 (torch.load→state_dict): {e}")

    # ── Strategy 2: torch.load → full nn.Module ─────────────────────────
    try:
        obj = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(obj, torch.nn.Module):
            obj = obj.to(device)
            obj.eval()
            return obj, type(obj).__name__
    except Exception as e:
        errors.append(f"Strategy 2 (torch.load→Module): {e}")

    # ── Strategy 3: pickle.load → state dict ────────────────────────────
    try:
        with open(model_path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict):
            detected = _detect_input_size(obj, input_size)
            model = ModelClass(input_size=detected).to(device)
            model.load_state_dict(obj)
            model.eval()
            return model, ModelClass.__name__
        errors.append(
            f"Strategy 3 (pickle→state_dict): pickle content is "
            f"{type(obj).__name__}, not dict"
        )
    except Exception as e:
        errors.append(f"Strategy 3 (pickle→state_dict): {e}")

    # ── Strategy 4: pickle.load → full nn.Module ────────────────────────
    try:
        with open(model_path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, torch.nn.Module):
            obj = obj.to(device)
            obj.eval()
            return obj, type(obj).__name__
        errors.append(
            f"Strategy 4 (pickle→Module): content is "
            f"{type(obj).__name__}, not nn.Module"
        )
    except Exception as e:
        errors.append(f"Strategy 4 (pickle→Module): {e}")

    # All strategies failed — report all errors
    error_detail = "\n  ".join(errors)
    raise RuntimeError(
        f"Could not load '{os.path.basename(model_path)}' "
        f"(tried input_size={input_size}, arch={ModelClass.__name__}).\n"
        f"Per-strategy errors:\n  {error_detail}\n\n"
        f"Tip: If your .pkl was saved as pickle.dump(model.state_dict(), f), "
        f"make sure the feature count matches input_size={input_size} and the "
        f"filename contains the architecture name (e.g. TCN.pkl, PINN_GRU.pth)."
    )
