"""One-class temporal autoencoder on the node's own current trace and radio counters,
plus the comparison detectors (threshold IDS, Isolation Forest, one-class SVM).

Features per step (12):
  0 log mean ADC current        1 ADC std            2 ADC max          3 active fraction
  4 residual: ADC mean minus the application's own power-state estimate
  5 tx  6 retx  7 rx_wake  8 rx_ok  9 rx_junk  10 replay  11 auth_fail  13 delivery failures
  (12 = log application power-state estimate, used only by the software-estimate variant)
"""
import numpy as np

W, STRIDE = 16, 2
FEATS = {
    'trace+cnt': list(range(12)) + [13],
    'trace': [0, 1, 2, 3, 4],
    'cnt': [5, 6, 7, 8, 9, 10, 11, 13],
    'sw+cnt': [12, 5, 6, 7, 8, 9, 10, 11, 13],      # 12 = log application estimate (no ADC)
}


def step_features(r):
    tr, c = r['trace'], r['cnt']
    return np.array([np.log(tr[0] * 1e6 + 1.0), tr[1] * 1e3, tr[2] * 1e3, tr[3],
                     (tr[0] - r['sw_mean']) * 1e6,
                     c['tx'], c['retx'], c['rx_wake'], c['rx_ok'], c['rx_junk'], c['replay'], c['authf'],
                     np.log(r['sw_mean'] * 1e6 + 1.0), c['txfail']], float)


def calib_fit(F):
    """Per-device self-calibration on benign training steps: measured mean current (uA) regressed on the
    application's own estimate, so the residual is free of datasheet-versus-device gain and offset errors."""
    sw = np.exp(F[:, 12]) - 1.0
    tr = F[:, 4] + sw
    A = np.stack([np.ones_like(sw), sw], 1)
    return np.linalg.lstsq(A, tr, rcond=None)[0]


def apply_calib(F, ab):
    G = F.copy()
    sw = np.exp(F[..., 12]) - 1.0
    G[..., 4] = (F[..., 4] + sw) - (ab[0] + ab[1] * sw)
    return G


def windows(F, idx=None):
    """F: (n, d) per-step features -> (m, W, d) windows ending at steps W-1, W-1+STRIDE, ..."""
    ends = np.arange(W - 1, len(F), STRIDE) if idx is None else np.asarray(idx)
    return np.stack([F[e - W + 1:e + 1] for e in ends]), ends


class Scaler:
    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mu = flat.mean(0)
        self.sd = flat.std(0) + 1e-3
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd


# ------------------------------------------------------------------ autoencoder
def train_ae(Xw, seed, epochs=25, hidden=16, code=6, lr=3e-3):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    d = Xw.shape[-1]
    net = torch.nn.Sequential(
        torch.nn.Conv1d(d, hidden, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv1d(hidden, code, 3, stride=2, padding=1), torch.nn.ReLU(),
        torch.nn.ConvTranspose1d(code, hidden, 4, stride=2, padding=1), torch.nn.ReLU(),
        torch.nn.Conv1d(hidden, d, 3, padding=1))
    X = torch.tensor(Xw.transpose(0, 2, 1), dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(X)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for b in range(0, n, 256):
            xb = X[perm[b:b + 256]]
            loss = ((net(xb) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    w = [m for m in net if not isinstance(m, torch.nn.ReLU)]
    params = [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in w]
    n_params = sum(a.size + b.size for a, b in params)
    ae = NumpyAE(params)
    with torch.no_grad():
        err = ((net(X) - X) ** 2).mean(dim=(0, 2)).numpy()
    ae.ms = err + 1e-3          # per-feature mean squared reconstruction error on benign training windows
    wm = Xw.mean(axis=1)        # window means of the scaled features
    ae.mu_w, ae.sd_w = wm.mean(0), wm.std(0) + 1e-3
    return ae, n_params


def _conv1d(x, w, b, stride=1, pad=1):
    # x: (C, L), w: (O, C, K)
    C, L = x.shape
    O, _, K = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad)))
    Lo = (L + 2 * pad - K) // stride + 1
    cols = np.stack([xp[:, i * stride:i * stride + K] for i in range(Lo)], 0)  # (Lo, C, K)
    return np.einsum('lck,ock->ol', cols, w) + b[:, None]


def _convT1d(x, w, b, stride=2, pad=1):
    # w: (C_in, O, K)
    C, L = x.shape
    _, O, K = w.shape
    Lf = (L - 1) * stride + K
    y = np.zeros((O, Lf))
    for i in range(L):
        y[:, i * stride:i * stride + K] += np.einsum('c,cok->ok', x[:, i], w)
    return y[:, pad:Lf - pad] + b[:, None]


class NumpyAE:
    """Forward pass in NumPy (what an int8 MCU port would compute, in float here)."""

    def __init__(self, params):
        self.p = params

    def recon(self, xw):  # xw: (W, d)
        (w1, b1), (w2, b2), (w3, b3), (w4, b4) = self.p
        x = xw.T
        h = np.maximum(_conv1d(x, w1, b1), 0)
        h = np.maximum(_conv1d(h, w2, b2, stride=2), 0)
        h = np.maximum(_convT1d(h, w3, b3), 0)
        return _conv1d(h, w4, b4).T

    ms = None
    mu_w = None

    def score(self, xw):
        """Per feature, the larger of (i) the window reconstruction error normalised by its benign training
        value and (ii) the squared z-score of the window mean (a convolutional autoencoder reproduces a sustained
        offset in one channel, so the level term catches it); the score is the maximum over features."""
        e = np.mean((self.recon(xw) - xw) ** 2, axis=0) / self.ms
        z2 = ((xw.mean(0) - self.mu_w) / self.sd_w) ** 2
        return float(np.max(np.maximum(e, z2)))

    def macs(self, d, hidden=16, code=6):
        return W * d * hidden * 3 + (W // 2) * hidden * code * 3 + W * code * hidden * 2 + W * hidden * d * 3


def gate_stat(xw_scaled):
    """Cheap screen run every evaluation: largest absolute window-mean of the scaled features."""
    return float(np.max(np.abs(xw_scaled.mean(0))))


# ------------------------------------------------------------------ alarm logic
class Alarm:
    """Raise after k consecutive scores above tau_hi; clear after h consecutive below tau_lo."""

    def __init__(self, tau_hi, tau_lo, k=2, h=15):
        self.hi, self.lo, self.k, self.h = tau_hi, tau_lo, k, h
        self.up = 0
        self.down = 0
        self.on = False

    def update(self, s):
        if s > self.hi:
            self.up += 1
            self.down = 0
        else:
            self.up = 0
            self.down = self.down + 1 if s < self.lo else 0
        if not self.on and self.up >= self.k:
            self.on = True
        elif self.on and self.down >= self.h:
            self.on = False
        return self.on


class CounterThreshold:
    """Threshold IDS on windowed counters (junk frames, replay+auth failures, visible retx, wakes),
    each threshold at the benign (1 - alpha/4) quantile of its window sum."""
    COLS = {'junk': [9], 'replay': [10, 11], 'retx': [6, 13], 'wake': [7]}

    def fit(self, Fw_cal, alpha):
        self.th = {}
        for k, cols in self.COLS.items():
            v = Fw_cal[:, :, cols].sum(axis=(1, 2))
            self.th[k] = np.quantile(v, 1 - alpha / 4) + 0.5
        return self

    def score(self, fw):
        best, cls = 0.0, None
        for k, cols in self.COLS.items():
            v = fw[:, cols].sum()
            r = v / self.th[k]
            if r > best:
                best, cls = r, k
        return best, cls


def attribute(fw_raw, ref_mu, ref_sd):
    """Attack class from counter z-scores in the window (raw, unscaled features)."""
    m = fw_raw.mean(0)
    z = (m - ref_mu) / ref_sd
    s = {'dos': z[9], 'replay': z[10] + z[11], 'jam': max(z[6], z[13])}
    k = max(s, key=s.get)
    return k if s[k] > 2.0 else 'unknown'
