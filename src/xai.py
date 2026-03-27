import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


class RULExplainer:
    def __init__(self, model, device, scaler=None):
        self.model = model
        self.device = device
        self.scaler = scaler if scaler else StandardScaler()

    def _to_tensor(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        return x.to(self.device)

    def predict(self, x):
        with torch.no_grad():
            x = self._to_tensor(x)
            out = self.model(x).cpu().numpy().flatten()
            return np.clip(out, 0, 1)

    def integrated_gradients(self, x, n_steps=20):
        self.model.eval()
        
        if isinstance(x, np.ndarray):
            x_tensor = torch.tensor(x, dtype=torch.float32)
        else:
            x_tensor = x
        
        if x_tensor.dim() == 2:
            x_tensor = x_tensor.unsqueeze(0)
        
        x_tensor = x_tensor.clone().detach().to(self.device).requires_grad_(True)
        baseline = torch.zeros_like(x_tensor)
        
        ig_values = []
        
        for step in range(n_steps):
            alpha = step / (n_steps - 1) if n_steps > 1 else 0
            interpolated = baseline + alpha * (x_tensor - baseline)
            interpolated = interpolated.detach().requires_grad_(True)
            
            out = self.model(interpolated)
            if isinstance(out, tuple):
                out = out[0]
            
            out = out.sum()
            self.model.zero_grad()
            
            out.backward()
            
            grad = interpolated.grad.detach()
            ig_values.append(grad.cpu().numpy())
        
        ig_values = np.array(ig_values)
        x_np = x_tensor.detach().cpu().numpy()
        baseline_np = baseline.detach().cpu().numpy()
        
        attributions = np.mean(ig_values, axis=0) * (x_np - baseline_np)
        
        return attributions.squeeze(0), 0.0

    def feature_perturbation(self, x, feature_idx, pert_range=(-2, 2)):
        x_np = x.copy()
        if x_np.ndim == 3:
            x_flat = x_np.reshape(x_np.shape[0], -1)
        else:
            x_flat = x_np
        
        original_val = x_flat[0, feature_idx]
        scores = []
        
        for pert_val in np.linspace(pert_range[0], pert_range[1], 20):
            x_pert = x_flat.copy()
            x_pert[0, feature_idx] = pert_val
            
            if x.ndim == 3:
                n_timesteps = 20
                n_features = x_flat.shape[1] // n_timesteps
                x_pert_3d = x_pert.reshape(1, n_timesteps, n_features)
                pred = self.predict(x_pert_3d)
            else:
                pred = self.predict(x_pert)
            scores.append(pred[0])
        return scores, original_val

    def shap_explanation(self, x, background_size=20):
        self.model.eval()
        
        x_input = x.astype(np.float64)
        if x_input.ndim == 2:
            x_input = x_input.reshape(1, x_input.shape[0], x_input.shape[1])
        
        n_ts, n_feat = x_input.shape[1], x_input.shape[2]
        x_flat = x_input.flatten()
        n_features = len(x_flat)
        
        baseline = np.zeros(n_features)
        x_single = x_flat.copy()
        
        shap_values = np.zeros(n_features)
        
        def predict_1d(flat_arr):
            reshaped = flat_arr.reshape(1, n_ts, n_feat)
            return self.predict(reshaped.astype(np.float32))
        
        for i in range(min(n_features, 31)):
            diff = x_single[i] - baseline[i]
            if abs(diff) < 1e-6:
                continue
            
            x_plus = x_single.copy()
            x_minus = x_single.copy()
            x_plus[i] = x_single[i]
            x_minus[i] = baseline[i]
            
            pred_plus = predict_1d(x_plus)
            pred_minus = predict_1d(x_minus)
            
            shap_values[i] = (pred_plus[0] - pred_minus[0]) * diff
        
        return shap_values

    def lime_explanation(self, x, num_features=15):
        self.model.eval()
        
        x_input = x.astype(np.float64)
        if x_input.ndim == 2:
            x_input = x_input.reshape(1, x_input.shape[0], x_input.shape[1])
        
        n_ts, n_feat = x_input.shape[1], x_input.shape[2]
        x_flat = x_input.flatten().astype(np.float64)
        n_features = len(x_flat)
        
        predictions = []
        perturbations = []
        
        np.random.seed(42)
        for _ in range(500):
            mask = np.random.binomial(1, 0.3, n_features)
            perturbed = mask * x_flat + (1 - mask) * np.random.uniform(-1, 1, n_features)
            perturbations.append(perturbed)
            
            reshaped = perturbed.reshape(1, n_ts, n_feat).astype(np.float32)
            pred = self.predict(reshaped)
            predictions.append(pred[0])
        
        predictions = np.array(predictions)
        perturbations = np.array(perturbations)
        
        from sklearn.linear_model import Ridge
        
        model = Ridge(alpha=0.01)
        model.fit(perturbations, predictions)
        
        importances = list(zip([f"F_{i}" for i in range(n_features)], model.coef_))
        importances = sorted(importances, key=lambda x: abs(x[1]), reverse=True)
        
        return importances[:num_features]


def get_model_type(model):
    model_name = type(model).__name__.lower()
    if 'transformer' in model_name:
        return 'transformer'
    elif 'attention' in model_name:
        return 'attention'
    elif 'lstm' in model_name:
        return 'lstm'
    elif 'gru' in model_name:
        return 'gru'
    elif 'tcn' in model_name:
        return 'tcn'
    return 'generic'