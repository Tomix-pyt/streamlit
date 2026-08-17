from pathlib import Path
import numpy as np
from scipy.io import loadmat

FEATURE_NAMES = [
    "structure_type_code", "span_length_m", "number_of_spans", "settlement_mm",
    "settlement_location_code", "settlement_type_code", "temperature_c",
    "temperature_load_type_code", "soil_type_code", "subgrade_modulus_kn_m3",
    "load_combo_code",
]
OUTPUT_NAMES = ["BM_midspan_kNm", "BM_support_kNm", "Shear_kN", "Deflection_mm", "AxialStress_MPa", "ShearStress_MPa"]

def _vec(x): return np.asarray(x, dtype=np.float64).reshape(-1)
def _field(obj, name): return _vec(getattr(obj, name))

def mapminmax_apply(x, s):
    return (np.asarray(x, dtype=np.float64) - s["xoffset"][:, None]) * s["gain"][:, None] + s["ymin"][:, None]

def mapminmax_reverse(y, s):
    return (np.asarray(y, dtype=np.float64) - s["ymin"][:, None]) / s["gain"][:, None] + s["xoffset"][:, None]

def tansig(x): return np.tanh(x)

class MATLABANN:
    def __init__(self, model_path=None):
        d = loadmat(model_path, squeeze_me=True, struct_as_record=False)
        self.IW1 = np.asarray(d["IW1"], dtype=np.float64)
        self.LW = d["LW"]
        self.biases = d["biases"]
        self.transfer_fcns = [str(x) for x in np.asarray(d["transferFcns"]).reshape(-1)]
        self.ext_x = {k: _field(d["ext_ps_X"], k) for k in ("xoffset", "gain", "ymin")}
        self.ext_y = {k: _field(d["ext_ps_Y"], k) for k in ("xoffset", "gain", "ymin")}
        self.n_inputs = self.IW1.shape[1]
        self.hidden_1 = self.IW1.shape[0]
        self.hidden_2 = np.asarray(self.LW[1]).shape[0]
        self.n_outputs = np.asarray(self.LW[2]).shape[0]
        if (self.n_inputs, self.hidden_1, self.hidden_2, self.n_outputs) != (11, 24, 12, 6):
            raise ValueError(f"Unexpected architecture: {self.n_inputs}->{self.hidden_1}->{self.hidden_2}->{self.n_outputs}")

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1: x = x.reshape(1, -1)
        if x.shape[1] != 11: raise ValueError(f"Expected 11 input features, got {x.shape[1]}.")
        X = x.T
        Xn = mapminmax_apply(X, self.ext_x)
        z1 = self.IW1 @ Xn + _vec(self.biases[0])[:, None]
        a1 = tansig(z1)
        z2 = np.asarray(self.LW[1], dtype=np.float64) @ a1 + _vec(self.biases[1])[:, None]
        a2 = tansig(z2)
        yn = np.asarray(self.LW[2], dtype=np.float64) @ a2 + _vec(self.biases[2])[:, None]
        Y = mapminmax_reverse(yn, self.ext_y)
        return Y.T

    def predict_dict(self, x):
        y = self.predict(x)
        if y.shape[0] != 1: raise ValueError("predict_dict expects one scenario.")
        return dict(zip(OUTPUT_NAMES, y[0].tolist()))

def build_input(settlement_mm, temperature_c, span_m, struct_type, soil_type, subgrade_mod, load_combo):
    if settlement_mm == 0: s_loc, s_type = 0, 0
    elif settlement_mm <= 15: s_loc, s_type = 2, 2
    else: s_loc, s_type = 3, 1
    n_spans = 2 + int(struct_type >= 2)
    temp_type = 2 if temperature_c >= 45 else 1
    return np.array([struct_type, span_m, n_spans, settlement_mm, s_loc, s_type, temperature_c, temp_type, soil_type, subgrade_mod, load_combo], dtype=np.float64)
