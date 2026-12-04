"""
currency_analysis.py
====================
Author: Ameni Jabeur (Tunis Business School, Time Series Analysis and Forecasting, 2026-2027)

Forecasting US currency in circulation (FRED: CURRNS, Currency Component of M1,
billions of USD, monthly, not seasonally adjusted) with the Box-Jenkins
methodology, 12 months ahead.

The file has two parts:
  PART 1 - Box-Jenkins tools (NumPy / SciPy only): ACF/PACF, Ljung-Box, ADF and
           KPSS tests, exact maximum-likelihood SARIMA estimation (Kalman filter),
           residual diagnostics, forecasting with intervals, forecast updating,
           least squares, Box-Cox, exponential-smoothing benchmarks, accuracy.
  PART 2 - The analysis: data, identification, estimation, diagnostics,
           model selection, holdout forecasts, rolling backtest (model re-selected at each origin, no look-ahead), final forecasts.

Box-Jenkins sign convention used throughout:
    phi(B) Phi(B^s) (1-B)^d (1-B^s)^D  x_t  =  theta(B) Theta(B^s) a_t
    phi(B)   = 1 - phi_1 B - ... - phi_p B^p
    theta(B) = 1 - theta_1 B - ... - theta_q B^q      (note the MINUS sign)

Run:   put CURRNS.csv in the same folder as this file, then
       python currency_analysis.py          (about 7 minutes)
Needs: numpy, scipy, pandas, matplotlib
Out:   output/figures/*.png  - every figure of the report
       output/tables/*.tex   - every table of the report
       output/results_macros.tex, output/results.json - every number quoted
       in the report; plus a console log of every step
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import optimize, stats, linalg


# =============================================================================
# PART 1 - BOX-JENKINS TOOLS
# =============================================================================
# ----------------------------------------------------------------------------
# 1. Correlogram tools
# ----------------------------------------------------------------------------
def acf(x, nlags):
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    c0 = np.dot(x, x) / n
    return np.array([1.0] + [np.dot(x[k:], x[:-k]) / n / c0 for k in range(1, nlags + 1)])


def acf_bartlett_se(r, n):
    """Bartlett large-lag standard error for r_k."""
    se = np.empty(len(r) - 1)
    for k in range(1, len(r)):
        se[k - 1] = np.sqrt((1 + 2 * np.sum(r[1:k] ** 2)) / n)
    return se


def pacf(x, nlags):
    """Sample PACF via Durbin-Levinson recursion on the sample ACF."""
    r = acf(x, nlags)
    phi = np.zeros((nlags + 1, nlags + 1))
    out = [1.0]
    phi[1, 1] = r[1]
    out.append(r[1])
    for k in range(2, nlags + 1):
        num = r[k] - np.dot(phi[k - 1, 1:k], r[1:k][::-1])
        den = 1 - np.dot(phi[k - 1, 1:k], r[1:k])
        phi[k, k] = num / den
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        out.append(phi[k, k])
    return np.array(out)


def ljung_box(resid, lags=(12, 24, 36, 48), n_params=0):
    """Modified Box-Pierce (Ljung-Box) statistic, df = K - n_params."""
    e = np.asarray(resid, float)
    n = len(e)
    r = acf(e, max(lags))
    rows = []
    for K in lags:
        Q = n * (n + 2) * np.sum(r[1:K + 1] ** 2 / (n - np.arange(1, K + 1)))
        df = K - n_params
        rows.append((K, Q, df, stats.chi2.sf(Q, df)))
    return rows


# ----------------------------------------------------------------------------
# 2. Stationarity tests (supplement to the SACF-based judgement)
# ----------------------------------------------------------------------------
_MACKINNON = {  # MacKinnon (2010) response-surface critical values, N=1
    "c": {"1%": (-3.43035, -6.5393, -16.786, -79.433),
          "5%": (-2.86154, -2.8903, -4.234, -40.040),
          "10%": (-2.56677, -1.5384, -2.809, 0.0)},
    "ct": {"1%": (-3.95877, -9.0531, -28.428, -134.155),
           "5%": (-3.41049, -4.3904, -9.036, -45.374),
           "10%": (-3.12705, -2.5856, -3.925, -22.380)},
}


def adf_test(x, regression="c", maxlag=None):
    """Augmented Dickey-Fuller test, lag length chosen by AIC (Schwert max)."""
    x = np.asarray(x, float)
    n = len(x)
    if maxlag is None:
        maxlag = int(np.floor(12 * (n / 100) ** 0.25))
    dx = np.diff(x)

    def design(p):
        T = len(dx) - maxlag  # common sample for lag selection
        y = dx[maxlag:]
        cols = [x[maxlag:-1]]
        for i in range(1, p + 1):
            cols.append(dx[maxlag - i:-i])
        cols.append(np.ones(T))
        if regression == "ct":
            cols.append(np.arange(maxlag + 1, maxlag + 1 + T, dtype=float))
        return y, np.column_stack(cols)

    best = None
    for p in range(maxlag + 1):
        y, X = design(p)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        aic = len(y) * np.log(e @ e / len(y)) + 2 * X.shape[1]
        if best is None or aic < best[0]:
            best = (aic, p)
    p = best[1]
    # re-estimate on the largest sample for the chosen lag
    y = dx[p:]
    cols = [x[p:-1]] + [dx[p - i:-i] for i in range(1, p + 1)] + [np.ones(len(y))]
    if regression == "ct":
        cols.append(np.arange(p + 1, p + 1 + len(y), dtype=float))
    X = np.column_stack(cols)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = e @ e / (len(y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    tstat = b[0] / np.sqrt(cov[0, 0])
    T = len(y)
    cv = {k: v[0] + v[1] / T + v[2] / T ** 2 + v[3] / T ** 3 for k, v in _MACKINNON[regression].items()}
    return {"stat": tstat, "lags": p, "nobs": T, "cv": cv}


def kpss_test(x, regression="c", nlags=None):
    """KPSS test (H0: stationarity), Bartlett kernel."""
    x = np.asarray(x, float)
    n = len(x)
    if regression == "c":
        e = x - x.mean()
        cv = {"10%": 0.347, "5%": 0.463, "1%": 0.739}
    else:
        t = np.arange(1, n + 1)
        X = np.column_stack([np.ones(n), t])
        b, *_ = np.linalg.lstsq(X, x, rcond=None)
        e = x - X @ b
        cv = {"10%": 0.119, "5%": 0.146, "1%": 0.216}
    if nlags is None:
        nlags = int(np.floor(12 * (n / 100) ** 0.25))
    S = np.cumsum(e)
    s2 = e @ e / n
    for l in range(1, nlags + 1):
        w = 1 - l / (nlags + 1)
        s2 += 2 * w * np.dot(e[l:], e[:-l]) / n
    eta = np.sum(S ** 2) / (n ** 2 * s2)
    return {"stat": eta, "lags": nlags, "cv": cv}


# ----------------------------------------------------------------------------
# 3. Polynomial helpers
# ----------------------------------------------------------------------------
def _pacf_to_coef(x):
    """Map unconstrained reals -> coefficients of a stationary AR polynomial
    (Monahan 1984 / Jones 1980 transformation). Returns phi_1..phi_p (BJ sign)."""
    p = len(x)
    if p == 0:
        return np.array([])
    r = np.tanh(x)
    phi = np.zeros(p)
    for k in range(p):
        new = phi.copy()
        new[k] = r[k]
        for j in range(k):
            new[j] = phi[j] - r[k] * phi[k - 1 - j]
        phi = new
    return phi


def _coef_to_pacf(phi):
    """Inverse of _pacf_to_coef (for starting values)."""
    phi = np.array(phi, float)
    p = len(phi)
    r = np.zeros(p)
    for k in range(p - 1, -1, -1):
        r[k] = phi[k]
        if k > 0:
            phi = (phi[:k] + r[k] * phi[:k][::-1]) / (1 - r[k] ** 2)
    return np.arctanh(np.clip(r, -0.999, 0.999))


def _lag_poly(coefs, step=1):
    """Return array a with a[0]=1, a[j*step] = -coef_j  (i.e. 1 - c1 B^step - ...)."""
    coefs = np.asarray(coefs, float)
    out = np.zeros(len(coefs) * step + 1)
    out[0] = 1.0
    for j, c in enumerate(coefs, 1):
        out[j * step] = -c
    return out


def poly_roots_modulus(poly):
    """Moduli of the roots of a lag polynomial a[0] + a[1] z + ... (in z)."""
    poly = np.trim_zeros(np.asarray(poly, float), "b")
    if len(poly) <= 1:
        return np.array([])
    return np.abs(np.roots(poly[::-1]))


def diff_poly(d, D, s):
    p = np.array([1.0])
    for _ in range(d):
        p = np.convolve(p, [1.0, -1.0])
    seas = np.zeros(s + 1)
    seas[0], seas[s] = 1.0, -1.0
    for _ in range(D):
        p = np.convolve(p, seas)
    return p


def difference(x, d=0, D=0, s=12):
    x = np.asarray(x, float)
    for _ in range(d):
        x = np.diff(x)
    for _ in range(D):
        x = x[s:] - x[:-s]
    return x


# ----------------------------------------------------------------------------
# 4. Kalman filter for a zero-mean ARMA(p*, q*) given full lag polynomials
# ----------------------------------------------------------------------------
def _ssm(ar_poly, ma_poly):
    phi = -ar_poly[1:]           # phi_i such that w_t = sum phi_i w_{t-i} + ...
    psi = ma_poly[1:]            # MA coeffs in "+" convention
    r = max(len(phi), len(psi) + 1, 1)
    phi = np.concatenate([phi, np.zeros(r - len(phi))])
    psi = np.concatenate([psi, np.zeros(r - 1 - len(psi))])
    T = np.zeros((r, r))
    T[:, 0] = phi
    T[:-1, 1:] = np.eye(r - 1)
    R = np.concatenate([[1.0], psi])
    return T, R


def kalman_arma(w, ar_poly, ma_poly):
    """Innovations v_t, variances F_t (sigma^2 concentrated out, i.e. sigma^2=1),
    and the final filtered state / covariance (for forecasting)."""
    T, R = _ssm(ar_poly, ma_poly)
    r = len(R)
    RR = np.outer(R, R)
    # initial covariance: P = T P T' + RR'
    try:
        P = linalg.solve_discrete_lyapunov(T, RR)
    except Exception:
        P = np.eye(r) * 1e6
    a = np.zeros(r)
    n = len(w)
    v = np.empty(n)
    F = np.empty(n)
    for t in range(n):
        Ft = P[0, 0]
        vt = w[t] - a[0]
        K = P[:, 0] / Ft
        a_upd = a + K * vt
        P_upd = P - np.outer(K, P[0, :])
        v[t], F[t] = vt, Ft
        a = T @ a_upd
        P = T @ P_upd @ T.T + RR
    return v, F, a, P, T, R


# ----------------------------------------------------------------------------
# 5. SARIMA model
# ----------------------------------------------------------------------------
class SARIMA:
    """SARIMA(p,d,q)(P,D,Q)_s with optional constant, exact ML estimation.

    Parameters are reported in the Box-Jenkins sign convention.
    The constant (if requested) is the mean mu of the differenced series w_t;
    The equivalent intercept of the model equation is mu * phi(1) * Phi(1).
    """

    def __init__(self, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), constant=False):
        self.p, self.d, self.q = order
        self.P, self.D, self.Q, self.s = seasonal_order
        self.constant = constant

    # -- naming --------------------------------------------------------------
    @property
    def names(self):
        nm = [f"AR {i}" for i in range(1, self.p + 1)]
        nm += [f"SAR {self.s * i}" for i in range(1, self.P + 1)]
        nm += [f"MA {i}" for i in range(1, self.q + 1)]
        nm += [f"SMA {self.s * i}" for i in range(1, self.Q + 1)]
        if self.constant:
            nm.append("Constant")
        return nm

    @property
    def label(self):
        s = f"SARIMA({self.p},{self.d},{self.q})({self.P},{self.D},{self.Q})[{self.s}]"
        return s + (" + const" if self.constant else "")

    @property
    def k_arma(self):
        return self.p + self.P + self.q + self.Q

    # -- parameter handling ---------------------------------------------------
    def _split(self, theta):
        i = 0
        ar = theta[i:i + self.p]; i += self.p
        sar = theta[i:i + self.P]; i += self.P
        ma = theta[i:i + self.q]; i += self.q
        sma = theta[i:i + self.Q]; i += self.Q
        mu = theta[i] if self.constant else 0.0
        return ar, sar, ma, sma, mu

    def _polys(self, theta):
        ar, sar, ma, sma, mu = self._split(theta)
        ar_poly = np.convolve(_lag_poly(ar), _lag_poly(sar, self.s))
        ma_poly = np.convolve(_lag_poly(ma), _lag_poly(sma, self.s))
        return ar_poly, ma_poly, mu

    def _transform(self, u):
        """unconstrained -> natural (stationary & invertible) parameters"""
        i = 0
        out = []
        for k in (self.p, self.P):
            out.append(_pacf_to_coef(u[i:i + k])); i += k
        for k in (self.q, self.Q):
            # MA polynomial 1 - th1 B - ... is invertible iff AR-type mapping holds
            out.append(_pacf_to_coef(u[i:i + k])); i += k
        if self.constant:
            out.append(np.array([u[i]]))
        return np.concatenate(out) if out else np.array([])

    def _untransform(self, theta):
        i = 0
        out = []
        for k in (self.p, self.P, self.q, self.Q):
            out.append(_coef_to_pacf(theta[i:i + k])); i += k
        if self.constant:
            out.append(np.array([theta[i]]))
        return np.concatenate(out)

    def loglike(self, theta, w=None):
        w = self.w if w is None else w
        ar_poly, ma_poly, mu = self._polys(theta)
        v, F, *_ = kalman_arma(w - mu, ar_poly, ma_poly)
        n = len(w)
        if np.any(F <= 0):
            return -1e10
        s2 = np.sum(v ** 2 / F) / n
        return -0.5 * n * (np.log(2 * np.pi) + 1 + np.log(s2)) - 0.5 * np.sum(np.log(F))

    # -- fitting --------------------------------------------------------------
    def fit(self, x, start=None):
        self.x = np.asarray(x, float)
        self.w = difference(self.x, self.d, self.D, self.s)
        k = self.k_arma + int(self.constant)
        if start is None:
            start = np.full(k, 0.1)
            if self.constant:
                start[-1] = self.w.mean()
        u0 = self._untransform(np.asarray(start, float))
        scale = np.ones(k)
        if self.constant:
            scale[-1] = max(np.std(self.w), 1e-8)  # helps the optimiser
            u0[-1] = u0[-1] / scale[-1]

        def nll(u):
            th = self._transform(u * scale)
            return -self.loglike(th)

        best = None
        for method in ("BFGS", "Nelder-Mead"):
            res = optimize.minimize(nll, u0, method=method,
                                    options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-12}
                                    if method == "Nelder-Mead" else {"maxiter": 2000, "gtol": 1e-8})
            if best is None or res.fun < best.fun:
                best = res
            u0 = best.x
        self.params = self._transform(best.x * scale)
        self.llf = -best.fun
        # standard errors: numerical Hessian in natural parameters
        H = _num_hessian(lambda th: self.loglike(th), self.params)
        try:
            cov = np.linalg.inv(-H)
            self.bse = np.sqrt(np.clip(np.diag(cov), 0, np.inf))
        except np.linalg.LinAlgError:
            self.bse = np.full(len(self.params), np.nan)
        self.tvalues = self.params / self.bse
        self.nobs_eff = len(self.w)
        self.df_resid = self.nobs_eff - len(self.params)
        self.pvalues = 2 * stats.t.sf(np.abs(self.tvalues), self.df_resid)

        ar_poly, ma_poly, mu = self._polys(self.params)
        v, F, a, P, T, R = kalman_arma(self.w - mu, ar_poly, ma_poly)
        self.sigma2 = np.sum(v ** 2 / F) / self.nobs_eff           # ML estimate
        self.resid = v / np.sqrt(F)                                  # innovations scaled to variance sigma^2
        self.SS = np.sum(self.resid ** 2)
        self.MS = self.SS / self.df_resid                            # residual mean square "MS"
        self._state = (a, P, T, R, mu, ar_poly, ma_poly)
        n, kk = self.nobs_eff, len(self.params) + 1                  # +1 for sigma^2
        self.aic = -2 * self.llf + 2 * kk
        self.bic = -2 * self.llf + kk * np.log(n)
        # information criteria used in the report: AIC(m) = n ln(s2) + 2m ; BIC(m) = n ln(s2) + 2m ln(n)
        # with m = number of estimated ARMA parameters and s2 = residual MS
        m_ = self.k_arma
        self.aic_m = n * np.log(self.MS) + 2 * m_
        self.bic_m = n * np.log(self.MS) + 2 * m_ * np.log(n)
        # correlation matrix of the estimates (used in the over-fitting checks)
        with np.errstate(invalid="ignore", divide="ignore"):
            try:
                cov = np.linalg.inv(-H)
                dd = np.sqrt(np.diag(cov))
                self.corr = cov / np.outer(dd, dd)
            except np.linalg.LinAlgError:
                self.corr = None
        return self

    # -- reporting ------------------------------------------------------------
    def coef_table(self):
        return list(zip(self.names, self.params, self.bse, self.tvalues, self.pvalues))

    def intercept(self):
        if not self.constant:
            return None
        ar, sar, *_ , mu = self._split(self.params)
        return mu * (1 - np.sum(ar)) * (1 - np.sum(sar))

    def root_check(self):
        ar, sar, ma, sma, _ = self._split(self.params)
        out = {}
        for name, poly in (("AR", _lag_poly(ar)), ("SAR", _lag_poly(sar)),
                           ("MA", _lag_poly(ma)), ("SMA", _lag_poly(sma))):
            m = poly_roots_modulus(poly)
            if len(m):
                out[name] = m  # roots in B (non-seasonal) or in B^s (seasonal)
        return out

    def summary(self):
        lines = [self.label, f"  effective n = {self.nobs_eff}"]
        lines.append(f"  {'Type':<10}{'Coef':>12}{'SE Coef':>12}{'T':>10}{'P':>10}")
        for nm, c, se, t, p in self.coef_table():
            lines.append(f"  {nm:<10}{c:>12.5f}{se:>12.5f}{t:>10.2f}{p:>10.3f}")
        lines.append(f"  sigma2(ML) = {self.sigma2:.4e}   MS = {self.MS:.4e}   loglik = {self.llf:.3f}")
        lines.append(f"  AIC = {self.aic:.2f}  BIC = {self.bic:.2f}  |  AIC(m) = {self.aic_m:.2f}  BIC = {self.bic_m:.2f}")
        for K, Q, df, p in ljung_box(self.resid, n_params=self.k_arma):
            lines.append(f"  LB lag {K}: Q={Q:7.2f} df={df} p={p:.3f}")
        return "\n".join(lines)

    # -- forecasting ----------------------------------------------------------
    def psi_weights(self, h):
        """psi-weights of the full (non-stationary) model theta*(B)/phi*(B)."""
        ar_poly, ma_poly, _ = self._polys(self.params)
        full_ar = np.convolve(ar_poly, diff_poly(self.d, self.D, self.s))
        psi = np.zeros(h)
        for j in range(h):
            val = ma_poly[j] if j < len(ma_poly) else 0.0
            for i in range(1, min(j, len(full_ar) - 1) + 1):
                val -= full_ar[i] * psi[j - i]
            psi[j] = val
        return psi

    def forecast(self, h, alpha=0.05):
        a, P, T, R, mu, ar_poly, ma_poly = self._state
        # forecasts of the differenced series from the final Kalman state
        wf = np.empty(h)
        st = a.copy()
        for i in range(h):
            wf[i] = st[0] + mu
            st = T @ st
        # integrate back to the level of x
        dp = diff_poly(self.d, self.D, self.s)
        hist = list(self.x)
        xf = []
        for i in range(h):
            val = wf[i] - sum(dp[j] * hist[-j] for j in range(1, len(dp)))
            hist.append(val)
            xf.append(val)
        xf = np.array(xf)
        psi = self.psi_weights(h)
        se = np.sqrt(self.sigma2 * np.cumsum(psi ** 2))
        z = stats.norm.ppf(1 - alpha / 2)
        return xf, se, xf - z * se, xf + z * se

    def one_step_updates(self, x_new):
        """One-step-ahead forecasts through a holdout, parameters held fixed
        (forecast updating). Returns forecasts for each new point."""
        full = np.concatenate([self.x, np.asarray(x_new, float)])
        n0 = len(self.x)
        out = []
        for k in range(len(x_new)):
            m = SARIMA((self.p, self.d, self.q), (self.P, self.D, self.Q, self.s), self.constant)
            m.x = full[:n0 + k]
            m.w = difference(m.x, m.d, m.D, m.s)
            m.params = self.params
            m.sigma2 = self.sigma2
            ar_poly, ma_poly, mu = m._polys(m.params)
            v, F, a, P, T, R = kalman_arma(m.w - mu, ar_poly, ma_poly)
            m._state = (a, P, T, R, mu, ar_poly, ma_poly)
            f, se, lo, hi = m.forecast(1)
            out.append((f[0], se[0], lo[0], hi[0]))
        return np.array(out)


def _num_hessian(f, x, eps=1e-4):
    x = np.asarray(x, float)
    k = len(x)
    H = np.zeros((k, k))
    h = eps * np.maximum(np.abs(x), 1e-2)
    for i in range(k):
        for j in range(i, k):
            xpp = x.copy(); xpp[i] += h[i]; xpp[j] += h[j]
            xpm = x.copy(); xpm[i] += h[i]; xpm[j] -= h[j]
            xmp = x.copy(); xmp[i] -= h[i]; xmp[j] += h[j]
            xmm = x.copy(); xmm[i] -= h[i]; xmm[j] -= h[j]
            H[i, j] = H[j, i] = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4 * h[i] * h[j])
    return H


# ----------------------------------------------------------------------------
# 6. Residual diagnostics
# ----------------------------------------------------------------------------
def runs_test(e, k=0.0):
    e = np.asarray(e, float)
    s = e > k
    n1, n2 = s.sum(), (~s).sum()
    runs = 1 + np.sum(s[1:] != s[:-1])
    n = n1 + n2
    mu = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n ** 2 * (n - 1))
    z = (runs - mu) / np.sqrt(var)
    return {"runs": int(runs), "expected": mu, "above": int(n1), "below": int(n2),
            "z": z, "p": 2 * stats.norm.sf(abs(z))}


def anderson_darling(e):
    """AD normality test with D'Agostino-Stephens p-value."""
    e = np.sort(np.asarray(e, float))
    n = len(e)
    z = stats.norm.cdf((e - e.mean()) / e.std(ddof=1))
    z = np.clip(z, 1e-12, 1 - 1e-12)
    i = np.arange(1, n + 1)
    A2 = -n - np.sum((2 * i - 1) * (np.log(z) + np.log(1 - z[::-1]))) / n
    A = A2 * (1 + 0.75 / n + 2.25 / n ** 2)
    if A >= 0.6:
        p = np.exp(1.2937 - 5.709 * A + 0.0186 * A ** 2)
    elif A > 0.34:
        p = np.exp(0.9177 - 4.279 * A - 1.38 * A ** 2)
    elif A > 0.2:
        p = 1 - np.exp(-8.318 + 42.796 * A - 59.938 * A ** 2)
    else:
        p = 1 - np.exp(-13.436 + 101.14 * A - 223.73 * A ** 2)
    return {"A2": A2, "p": float(min(max(p, 0.0), 1.0))}


def residual_tests(e, n_params):
    e = np.asarray(e, float)
    t = stats.ttest_1samp(e, 0.0)
    jb = stats.jarque_bera(e)
    return {
        "mean": e.mean(), "sd": e.std(ddof=1), "t": t.statistic, "t_p": t.pvalue,
        "runs": runs_test(e),
        "ad": anderson_darling(e),
        "jb": (jb.statistic, jb.pvalue),
        "skew": stats.skew(e), "kurt": stats.kurtosis(e, fisher=False),
        "lb": ljung_box(e, n_params=n_params),
        "mcleod_li": ljung_box(e ** 2, lags=(12, 24), n_params=0),
    }


# ----------------------------------------------------------------------------
# 7. Ad-hoc benchmarks and accuracy measures
# ----------------------------------------------------------------------------
def ses_fit(x):
    x = np.asarray(x, float)

    def sse(a):
        S = x.mean(); e = 0.0
        for t in range(len(x)):
            e += (x[t] - S) ** 2
            S = a * x[t] + (1 - a) * S
        return e
    a = optimize.minimize_scalar(sse, bounds=(1e-4, 0.9999), method="bounded").x
    S = x.mean()
    for t in range(len(x)):
        S = a * x[t] + (1 - a) * S
    return a, S


def holt_fit(x):
    x = np.asarray(x, float)

    def run(params):
        a, b = params
        L, T = x[0], x[1] - x[0]
        e = 0.0
        for t in range(1, len(x)):
            f = L + T
            e += (x[t] - f) ** 2
            Ln = a * x[t] + (1 - a) * (L + T)
            T = b * (Ln - L) + (1 - b) * T
            L = Ln
        return e, L, T
    res = optimize.minimize(lambda p: run(p)[0], [0.5, 0.1], bounds=[(1e-4, 1), (1e-4, 1)], method="L-BFGS-B")
    _, L, T = run(res.x)
    return res.x, L, T


def accuracy(actual, fc):
    a = np.asarray(actual, float); f = np.asarray(fc, float)
    e = a - f
    return {"RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
            "MAPE": 100 * np.mean(np.abs(e / a)), "MSD": np.mean(e ** 2), "ME": np.mean(e)}


# ----------------------------------------------------------------------------
# 8. Conditional least squares and Box-Cox helpers
# ----------------------------------------------------------------------------
def css_fit(model, x):
    """Conditional least-squares estimates for a SARIMA without constant:
    minimise sum of squared one-step errors, pre-sample shocks set to 0
    (least squares, solved numerically)."""
    w = difference(np.asarray(x, float), model.d, model.D, model.s)
    k = model.k_arma
    start = model.p + model.P * model.s + 1  # skip start-up observations

    def resid(theta):
        ar_poly, ma_poly, _ = model._polys(np.r_[theta, [0.0] if model.constant else []])
        e = np.zeros(len(w))
        for t in range(len(w)):
            v = w[t]
            for i in range(1, len(ar_poly)):
                if t - i >= 0:
                    v += ar_poly[i] * w[t - i]
            for j in range(1, len(ma_poly)):
                if t - j >= 0:
                    v -= ma_poly[j] * e[t - j]
            e[t] = v
        return e[start:]
    res = optimize.least_squares(resid, np.full(k, 0.3))
    e = res.fun
    s2 = e @ e / (len(e) - k)
    cov = s2 * np.linalg.inv(res.jac.T @ res.jac)
    return res.x, np.sqrt(np.diag(cov)), s2


def boxcox(y, lam):
    y = np.asarray(y, float)
    return np.log(y) if lam == 0 else (y ** lam - 1) / lam


def inv_boxcox(z, lam):
    z = np.asarray(z, float)
    return np.exp(z) if lam == 0 else (lam * z + 1) ** (1 / lam)


def boxcox_profile(y, order, seasonal_order, lambdas):
    """Profile log-likelihood of a SARIMA model over Box-Cox lambda, including
    the Jacobian of the transformation for the observations that enter the
    likelihood (those after the d + D*s start-up values)."""
    y = np.asarray(y, float)
    m0 = SARIMA(order, seasonal_order)
    burn = m0.d + m0.D * m0.s
    out = []
    for lam in lambdas:
        m = SARIMA(order, seasonal_order).fit(boxcox(y, lam))
        out.append(m.llf + (lam - 1) * np.sum(np.log(y[burn:])))
    return np.array(out)


# =============================================================================
# PART 2 - THE ANALYSIS
# =============================================================================
HERE = os.path.dirname(os.path.abspath(__file__))

# The dataset CURRNS.csv is expected in the same folder as this script.
# All outputs are written to an "output" folder next to it.
DATA_FILE = os.path.join(HERE, "CURRNS.csv")
if not os.path.exists(DATA_FILE):
    # accept the dataset under another file name: any CSV in this folder with a CURRNS column
    for _f in sorted(os.listdir(HERE)):
        if _f.lower().endswith(".csv") and "CURRNS" in open(os.path.join(HERE, _f)).readline():
            DATA_FILE = os.path.join(HERE, _f)
            break
    else:                                               # fallback: ../data/CURRNS.csv
        DATA_FILE = os.path.join(os.path.dirname(HERE), "data", "CURRNS.csv")
print(f"Data file: {DATA_FILE}")
OUT = os.environ.get("CURRENCY_OUTPUT_DIR", os.path.join(HERE, "output"))
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

# ----------------------------------------------------------------------------- style
# lavender theme (palette checked for colour-blind separation)
BLUE, ORANGE, AQUA, YELLOW, GREY, INK = "#5b3fd0", "#d9467f", "#b48be8", "#3b2a6e", "#8e8e8e", "#2a2140"
BAND = "#e3d9fa"   # light lavender for forecast intervals
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": "#a89cc8", "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": "#4a3f66", "ytick.color": "#4a3f66", "axes.titlecolor": "#3b2a6e",
    "axes.grid": True, "grid.color": "#ece6f7", "grid.linewidth": 0.5,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "lines.linewidth": 1.4,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300)
    plt.close(fig)


MACROS = {}


def macro(name, value):
    MACROS[name] = value


def f(x, d=3):
    return f"{x:,.{d}f}"


def write_tab(name, body):
    with open(os.path.join(TAB, name + ".tex"), "w") as fh:
        fh.write(body)


# ----------------------------------------------------------------------------- data
df = pd.read_csv(DATA_FILE, parse_dates=["observation_date"])
df = df.rename(columns={"observation_date": "date", "CURRNS": "y"})
dates = df["date"]
y = df["y"].to_numpy(float)
x = np.log(y)
H = 12                                  # forecast horizon / holdout length
n = len(y)
y_tr, y_te = y[:-H], y[-H:]
x_tr = x[:-H]
d_tr, d_te = dates[:-H].reset_index(drop=True), dates[-H:].reset_index(drop=True)
print(f"Sample: {dates.iloc[0]:%b %Y} - {dates.iloc[-1]:%b %Y}, n = {n}; "
      f"training n = {len(y_tr)}, holdout = {H}")

macro("nTotal", str(n)); macro("nTrain", str(len(y_tr))); macro("nTest", str(H))
macro("sampleStart", f"{dates.iloc[0]:%B %Y}"); macro("sampleEnd", f"{dates.iloc[-1]:%B %Y}")
macro("trainEnd", f"{d_tr.iloc[-1]:%B %Y}"); macro("testStart", f"{d_te.iloc[0]:%B %Y}")
macro("yFirst", f(y[0], 1)); macro("yLast", f(y[-1], 1)); macro("yTrainLast", f(y_tr[-1], 1))
macro("growthMultiple", f(y[-1] / y[0], 1))
cagr = (y[-1] / y[0]) ** (12 / (n - 1)) - 1
macro("cagr", f(100 * cagr, 2))

# descriptive statistics
desc = pd.Series(y).describe()
yoy = 100 * (y[12:] / y[:-12] - 1)
macro("yMin", f(desc["min"], 1)); macro("yMax", f(desc["max"], 1)); macro("yMean", f(desc["mean"], 1))
macro("yoyMean", f(yoy.mean(), 2)); macro("yoyMax", f(yoy.max(), 2)); macro("yoyMin", f(yoy.min(), 2))
macro("yoyMaxDate", f"{dates.iloc[12 + int(np.argmax(yoy))]:%B %Y}")
macro("yoyMinDate", f"{dates.iloc[12 + int(np.argmin(yoy))]:%B %Y}")

# ----------------------------------------------------------------------------- Fig 1: series
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax[0].plot(dates, y, color=BLUE)
ax[0].axvspan(d_te.iloc[0], d_te.iloc[-1], color=BAND, lw=0)
ax[0].set_title("(a) Currency in circulation, USD bn")
for d, lab in [("1999-12-01", "Y2K"), ("2008-10-01", "Lehman"), ("2020-04-01", "COVID-19")]:
    i = int(np.where(dates == pd.Timestamp(d))[0][0])
    ax[0].annotate(lab, (dates.iloc[i], y[i]), xytext=(-28, 18), textcoords="offset points",
                   fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
ax[0].text(d_te.iloc[0], y.min(), " holdout", fontsize=7, color=GREY, va="bottom")
ax[1].plot(dates, yoy_full := np.r_[np.full(12, np.nan), yoy], color=BLUE)
ax[1].axhline(0, color=GREY, lw=0.6)
ax[1].set_title("(b) Year-on-year growth, %")
for a in ax:
    a.xaxis.set_major_locator(matplotlib.dates.YearLocator(5))
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
fig.tight_layout()
save(fig, "fig01_series")

# ----------------------------------------------------------------------------- Fig 2: seasonal profile
d1 = np.diff(x_tr)
month_of = d_tr.dt.month.to_numpy()[1:]
prof = np.array([100 * d1[month_of == m].mean() for m in range(1, 13)])
prof_sd = np.array([100 * d1[month_of == m].std(ddof=1) / np.sqrt((month_of == m).sum()) for m in range(1, 13)])
fig, ax = plt.subplots(figsize=(4.6, 2.4))
mlab = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ax.bar(range(12), prof, color=[ORANGE if v < 0 else BLUE for v in prof], width=0.62, zorder=2)
ax.errorbar(range(12), prof, yerr=1.96 * prof_sd, fmt="none", ecolor=GREY, lw=0.7, capsize=2, zorder=3)
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xticks(range(12)); ax.set_xticklabels(mlab)
ax.set_ylabel("mean monthly change, %")
ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "fig02_seasonal_profile")
macro("decGrowth", f(prof[11], 2)); macro("janGrowth", f(prof[0], 2)); macro("augGrowth", f(prof[7], 2))
macro("marGrowth", f(prof[2], 2))


# ----------------------------------------------------------------------------- correlogram helper
def correlogram(series, title, name, nlags=48):
    r = acf(series, nlags)
    p = pacf(series, nlags)
    se_r = acf_bartlett_se(r, len(series))
    lim = 1.96 / np.sqrt(len(series))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3))
    lags = np.arange(1, nlags + 1)
    for a, vals, band, lab in [(ax[0], r[1:], 1.96 * se_r, "ACF"), (ax[1], p[1:], np.full(nlags, lim), "PACF")]:
        cols = [ORANGE if l % 12 == 0 else BLUE for l in lags]
        a.vlines(lags, 0, vals, colors=cols, lw=1.6)
        a.plot(lags, vals, "o", ms=2.2, color=INK, alpha=0)
        a.plot(lags, band, ls="--", color=GREY, lw=0.7)
        a.plot(lags, -band, ls="--", color=GREY, lw=0.7)
        a.axhline(0, color=GREY, lw=0.6)
        a.set_ylim(-1, 1); a.set_xlim(0, nlags + 1)
        a.set_xticks([1, 12, 24, 36, 48])
        a.set_title(f"{lab} of {title}")
        a.set_xlabel("lag (months)")
    fig.tight_layout()
    save(fig, name)
    return r, p


r0, p0 = correlogram(x_tr, r"$\ln Y_t$", "fig03_acf_log")
w1 = difference(x_tr, 1, 0)
r1, p1 = correlogram(w1, r"$\nabla \ln Y_t$", "fig04_acf_d1")
w = difference(x_tr, 1, 1, 12)
r2, p2 = correlogram(w, r"$\nabla\nabla_{12} \ln Y_t$", "fig05_acf_d1d12")

# table of key autocorrelations
key = [1, 2, 3, 4, 6, 11, 12, 13, 24, 36]
rows = []
for nm, rr, pp in [(r"$\ln Y_t$", r0, p0), (r"$\nabla\ln Y_t$", r1, p1), (r"$\nabla\nabla_{12}\ln Y_t$", r2, p2)]:
    rows.append(nm + r" & $r_k$ & " + " & ".join(f"{rr[k]:.2f}" for k in key) + r" \\")
    rows.append(r" & $r_{kk}$ & " + " & ".join(f"{pp[k]:.2f}" for k in key) + r" \\ \addlinespace")
write_tab("tab_acf_key",
          r"\begin{tabular}{ll" + "r" * len(key) + "}\n\\toprule\nSeries & & " +
          " & ".join(f"$k={k}$" for k in key) + r" \\" + "\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")
for nm, arr in [("rOne", r1), ("rTwo", r2)]:
    for k in (1, 12, 24, 36):
        macro(f"{nm}lag{['', 'one'][k == 1] or {12: 'twelve', 24: 'twentyfour', 36: 'thirtysix'}[k]}", f(arr[k], 2))
macro("pTwolagone", f(p2[1], 2)); macro("pTwolagtwo", f(p2[2], 2)); macro("pTwolagtwelve", f(p2[12], 2))
macro("pTwolagtwentyfour", f(p2[24], 2)); macro("rTwolagtwo", f(r2[2], 2)); macro("rTwolagthree", f(r2[3], 2))
macro("rZerolagone", f(r0[1], 2)); macro("rZerolagthirtysix", f(r0[36], 2)); macro("seTwo", f(1.96 / np.sqrt(len(w)), 3))
macro("nW", str(len(w))); macro("wMean", f"{w.mean():.6f}"); macro("wSd", f(w.std(ddof=1), 5))

# ----------------------------------------------------------------------------- Fig 6: stationary series
fig, ax = plt.subplots(figsize=(7.2, 2.2))
ax.plot(d_tr.iloc[13:], w, color=BLUE, lw=0.9)
ax.axhline(0, color=GREY, lw=0.6)
ax.set_title(r"Stationary series $W_t=\nabla\nabla_{12}\ln Y_t$ (training sample)")
fig.tight_layout()
save(fig, "fig06_w")

# ----------------------------------------------------------------------------- unit-root tests
ur_rows = []
UR = {}
for nm, s, reg in [(r"$\ln Y_t$", x_tr, "ct"), (r"$\nabla\ln Y_t$", w1, "c"),
                   (r"$\nabla_{12}\ln Y_t$", difference(x_tr, 0, 1, 12), "c"),
                   (r"$\nabla\nabla_{12}\ln Y_t$", w, "c")]:
    a = adf_test(s, reg)
    k = kpss_test(s, reg)
    adf_rej = a["stat"] < a["cv"]["5%"]
    kpss_rej = k["stat"] > k["cv"]["5%"]
    verdict = "stationary" if (adf_rej and not kpss_rej) else ("non-stationary" if (not adf_rej and kpss_rej) else "inconclusive")
    UR[nm] = (a, k, verdict)
    ur_rows.append(f"{nm} & {'trend' if reg == 'ct' else 'const.'} & {a['stat']:.3f} & {a['cv']['5%']:.2f} & {a['lags']} & "
                   f"{k['stat']:.3f} & {k['cv']['5%']:.3f} & {verdict} \\\\")
    print(f"ADF/KPSS {nm:28s} ADF={a['stat']:.3f} (5% cv {a['cv']['5%']:.2f}, lags {a['lags']})  KPSS={k['stat']:.3f}  -> {verdict}")
write_tab("tab_unitroot",
          "\\begin{tabular}{llrrrrrl}\n\\toprule\n"
          "Series & Det. & ADF $\\tau$ & 5\\% c.v. & lags & KPSS $\\eta$ & 5\\% c.v. & Conclusion\\\\\n\\midrule\n"
          + "\n".join(ur_rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ----------------------------------------------------------------------------- estimation of candidates
CANDS = [
    ("M1", (1, 1, 0), (0, 1, 1, 12), False, "tentative (identified)"),
    ("M2", (0, 1, 1), (0, 1, 1, 12), False, "alternative: airline model"),
    ("M3", (1, 1, 0), (1, 1, 0, 12), False, "alternative: seasonal AR"),
    ("M4", (1, 1, 1), (0, 1, 1, 12), False, "over-fit: add MA(1)"),
    ("M5", (2, 1, 0), (0, 1, 1, 12), False, "over-fit: add AR(2)"),
    ("M6", (1, 1, 0), (1, 1, 1, 12), False, "over-fit: add SAR(12)"),
    ("M7", (1, 1, 0), (0, 1, 2, 12), False, "over-fit: add SMA(24)"),
    ("M8", (1, 1, 0), (0, 1, 1, 12), True, "over-fit: add constant"),
    ("M9", (2, 1, 1), (0, 1, 1, 12), False, "richer ARMA(2,1) part"),
]
FITS = {}
for code, o, so, c, role in CANDS:
    m = SARIMA(o, so, c).fit(x_tr)
    m.code, m.role = code, role
    FITS[code] = m
    print("\n" + code + " " + role + "\n" + m.summary())


def model_tex(m):
    s = m.label.replace(" + const", "").replace("[12]", "_{12}")
    return "$" + s.replace("SARIMA", r"\mathrm{SARIMA}") + "$" + (" + const." if m.constant else "")


def est_block(m):
    lines = [r"\multicolumn{5}{l}{\textbf{" + m.code + "}: " + model_tex(m) + r"} \\"]
    for nm, c, se, t, p in m.coef_table():
        nm_tex = {"AR": r"$\phi", "SAR": r"$\Phi", "MA": r"$\theta", "SMA": r"$\Theta"}
        if nm == "Constant":
            lab = r"$\mu$ (const.)"
            lines.append(f"\\quad {lab} & {c:.6f} & {se:.6f} & {t:.2f} & {p:.3f} \\\\")
            continue
        typ, lag = nm.split()
        lab = nm_tex[typ] + "_{" + lag + "}$"
        lines.append(f"\\quad {lab} & {c:.4f} & {se:.4f} & {t:.2f} & {p:.3f} \\\\")
    return "\n".join(lines)


write_tab("tab_estimates",
          "\\begin{tabular}{lrrrr}\n\\toprule\nParameter & Coef. & SE Coef. & $T$ & $P$\\\\\n\\midrule\n"
          + "\n\\addlinespace\n".join(est_block(FITS[c]) for c in FITS)
          + "\n\\bottomrule\n\\end{tabular}\n")

# Ljung-Box table for every candidate
lb_rows = []
for code, m in FITS.items():
    lb = ljung_box(m.resid, n_params=m.k_arma)
    lb_rows.append(f"{code} & " + " & ".join(f"{Q:.1f} ({df_}) & {p:.3f}" for _, Q, df_, p in lb) + r" \\")
write_tab("tab_ljungbox",
          "\\begin{tabular}{l" + "rr" * 4 + "}\n\\toprule\n"
          " & \\multicolumn{2}{c}{$K=12$} & \\multicolumn{2}{c}{$K=24$} & \\multicolumn{2}{c}{$K=36$} & \\multicolumn{2}{c}{$K=48$}\\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
          "Model & $Q^*$ (df) & $P$ & $Q^*$ (df) & $P$ & $Q^*$ (df) & $P$ & $Q^*$ (df) & $P$\\\\\n\\midrule\n"
          + "\n".join(lb_rows) + "\n\\bottomrule\n\\end{tabular}\n")

# comparison table (AIC/BIC)
cmp_rows = []
for code, m in FITS.items():
    lb = ljung_box(m.resid, n_params=m.k_arma)
    lb_ok = all(p > 0.05 for *_, p in lb)
    sig_ok = all(p < 0.05 for p in m.pvalues)
    cmp_rows.append((code, m, lb_ok, sig_ok))
best_aic = min(m.aic_m for _, m, *_ in cmp_rows)
best_bic = min(m.bic_m for _, m, *_ in cmp_rows)
lines = []
for code, m, lb_ok, sig_ok in cmp_rows:
    aic = f"{m.aic_m:.2f}"; bic = f"{m.bic_m:.2f}"
    if np.isclose(m.aic_m, best_aic): aic = r"\textbf{" + aic + "}"
    if np.isclose(m.bic_m, best_bic): bic = r"\textbf{" + bic + "}"
    lines.append(f"{code} & {model_tex(m)} & {m.nobs_eff} & {m.k_arma} & {m.MS*1e5:.4f} & {aic} & {bic} & "
                 f"{'yes' if sig_ok else 'no'} & {'yes' if lb_ok else 'no'} \\\\")
write_tab("tab_compare",
          "\\begin{tabular}{llrrrrrcc}\n\\toprule\n"
          "& Model & $n$ & $m$ & $\\hat\\sigma^2_\\varepsilon\\times10^{5}$ & AIC$(m)$ & BIC$(m)$ & Sig.? & LB ok?\\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ----------------------------------------------------------------------------- selected model
SEL = "M1"
m = FITS[SEL]
phi, Theta = m.params
se_phi, se_Theta = m.bse
macro("phiHat", f(phi, 4)); macro("ThetaHat", f(Theta, 4))
macro("phiSE", f(se_phi, 4)); macro("ThetaSE", f(se_Theta, 4))
macro("phiT", f(m.tvalues[0], 2)); macro("ThetaT", f(m.tvalues[1], 2))
macro("sigmaTwo", f"{m.MS:.4e}".replace("e-0", r"\times10^{-") + "}")
macro("sigmaHat", f(np.sqrt(m.MS), 5)); macro("sigmaPct", f(100 * np.sqrt(m.MS), 3))
macro("corrPhiTheta", f(m.corr[0, 1], 3))
macro("corrMfour", f(FITS["M4"].corr[0, 1], 2)); macro("corrMfive", f(FITS["M5"].corr[0, 1], 2))
macro("corrMnine", f(FITS["M9"].corr[0, 2], 2))
macro("tThetaOne", f((1 - Theta) / se_Theta, 1))
macro("rootAR", f(1 / phi, 3)); macro("rootSMA", f(Theta ** (-1 / 12), 3))
macro("rootSMAB", f(1 / Theta, 3))
macro("selAIC", f(m.aic_m, 2)); macro("selBIC", f(m.bic_m, 2)); macro("selLogLik", f(m.llf, 2))
for i, (K, Q, dfq, p) in enumerate(ljung_box(m.resid, n_params=m.k_arma)):
    macro(f"lbQ{['a','b','c','d'][i]}", f(Q, 1)); macro(f"lbP{['a','b','c','d'][i]}", f(p, 3)); macro(f"lbDf{['a','b','c','d'][i]}", str(dfq))
CODEW = {f"M{i}": "M" + w for i, w in enumerate(["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]) if i}
for code in FITS:
    mm = FITS[code]
    cw = CODEW[code]
    macro(f"aic{cw}", f(mm.aic_m, 2)); macro(f"bic{cw}", f(mm.bic_m, 2))
    for j, (nm, c, se, t, p) in enumerate(mm.coef_table()):
        macro(f"c{cw}{'abcd'[j]}", f(c, 4) if nm != "Constant" else f"{c:.6f}")
        macro(f"p{cw}{'abcd'[j]}", f(p, 3))
        macro(f"t{cw}{'abcd'[j]}", f(t, 2))
    lbx = ljung_box(mm.resid, n_params=mm.k_arma)
    macro(f"lbqa{cw}", f(lbx[0][1], 1)); macro(f"lbpa{cw}", f(lbx[0][3], 3))
    macro(f"lbpb{cw}", f(lbx[1][3], 3))
    macro(f"lbpd{cw}", f(lbx[3][3], 3))

# residual diagnostics
e = m.resid
RT = residual_tests(e, m.k_arma)
z = e / np.sqrt(m.MS)
res_dates = d_tr.iloc[13:].reset_index(drop=True)
macro("resMean", f"{RT['mean']:.6f}"); macro("resSd", f(RT["sd"], 5)); macro("resT", f(RT["t"], 2)); macro("resTp", f(RT["t_p"], 3))
macro("runsObs", str(RT["runs"]["runs"])); macro("runsExp", f(RT["runs"]["expected"], 2))
macro("runsAbove", str(RT["runs"]["above"])); macro("runsBelow", str(RT["runs"]["below"])); macro("runsP", f(RT["runs"]["p"], 3))
macro("adStat", f(RT["ad"]["A2"], 3)); macro("adP", "<0.005" if RT["ad"]["p"] < 0.005 else f(RT["ad"]["p"], 3))
macro("jbStat", f(RT["jb"][0], 1)); macro("skewRes", f(RT["skew"], 2)); macro("kurtRes", f(RT["kurt"], 2))
macro("mlQa", f(RT["mcleod_li"][0][1], 1)); macro("mlPa", f(RT["mcleod_li"][0][3], 3))
macro("mlQb", f(RT["mcleod_li"][1][1], 1)); macro("mlPb", f(RT["mcleod_li"][1][3], 3))
r_res = acf(e, 48); p_res = pacf(e, 48)
n_out = int(np.sum(np.abs(r_res[1:]) > 1.96 / np.sqrt(len(e))))
macro("nResSpikes", str(n_out)); macro("resBand", f(1.96 / np.sqrt(len(e)), 3))
big = np.argsort(-np.abs(z))[:6]
out_rows = [f"{res_dates[i]:%b %Y} & {e[i]*100:+.2f} & {z[i]:+.2f} \\\\" for i in sorted(big)]
write_tab("tab_outliers", "\\begin{tabular}{lrr}\n\\toprule\nMonth & residual (\\%) & standardised\\\\\n\\midrule\n"
          + "\n".join(out_rows) + "\n\\bottomrule\n\\end{tabular}\n")
keep = np.abs(z) < 3
ad_clean = residual_tests(e[keep], m.k_arma)["ad"]
macro("nOut", str(int((~keep).sum()))); macro("adCleanStat", f(ad_clean["A2"], 3))
macro("adCleanP", "<0.005" if ad_clean["p"] < 0.005 else f(ad_clean["p"], 3))
macro("kurtClean", f(stats.kurtosis(e[keep], fisher=False), 2))
macro("pctOutside", f(100 * np.mean(np.abs(z) > 1.96), 1))

# Fig 7: four-in-one residual plot
fitted = x_tr[13:] - e
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8))
(osm, osr), (sl, ic, _) = stats.probplot(z, dist="norm")
ax[0, 0].plot(osm, osr, "o", ms=2.4, color=BLUE)
ax[0, 0].plot(osm, sl * osm + ic, color=ORANGE, lw=1)
ax[0, 0].set_title("Normal probability plot"); ax[0, 0].set_xlabel("theoretical quantile"); ax[0, 0].set_ylabel("standardised residual")
ax[0, 1].plot(np.exp(fitted), z, "o", ms=2.4, color=BLUE)
ax[0, 1].axhline(0, color=GREY, lw=0.6)
ax[0, 1].set_title("Residuals versus fitted values"); ax[0, 1].set_xlabel("fitted value (USD bn)")
ax[1, 0].hist(z, bins=40, color=BLUE, edgecolor="white", lw=0.4, density=True)
gg = np.linspace(-7, 7, 300)
ax[1, 0].plot(gg, stats.norm.pdf(gg), color=ORANGE, lw=1)
ax[1, 0].set_title("Histogram of standardised residuals"); ax[1, 0].grid(axis="x", visible=False)
ax[1, 1].plot(res_dates, z, color=BLUE, lw=0.8)
ax[1, 1].axhline(0, color=GREY, lw=0.6)
for b in (1.96, -1.96):
    ax[1, 1].axhline(b, color=GREY, lw=0.6, ls="--")
for i in big[:4]:
    ax[1, 1].annotate(f"{res_dates[i]:%b %Y}", (res_dates[i], z[i]), fontsize=6.5, color=INK,
                      xytext=(4, 0), textcoords="offset points", va="center")
ax[1, 1].set_title("Residuals versus order (time)")
fig.tight_layout()
save(fig, "fig07_residuals4")

# Fig 8: residual ACF/PACF
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.3))
lags = np.arange(1, 49)
band = 1.96 / np.sqrt(len(e))
for a, vals, lab in [(axs[0], r_res[1:], "ACF"), (axs[1], p_res[1:], "PACF")]:
    a.vlines(lags, 0, vals, colors=[ORANGE if l % 12 == 0 else BLUE for l in lags], lw=1.6)
    a.axhline(band, ls="--", color=GREY, lw=0.7); a.axhline(-band, ls="--", color=GREY, lw=0.7)
    a.axhline(0, color=GREY, lw=0.6)
    a.set_ylim(-0.4, 0.4); a.set_xticks([1, 12, 24, 36, 48]); a.set_xlabel("lag (months)")
    a.set_title(f"{lab} of residuals, M1")
fig.tight_layout()
save(fig, "fig08_resid_acf")


# ----------------------------------------------------------------------------- least squares
b_css, se_css, s2_css = css_fit(SARIMA((1, 1, 0), (0, 1, 1, 12)), x_tr)
print(f"\nConditional least squares M1: phi={b_css[0]:.4f} ({se_css[0]:.4f}), Theta={b_css[1]:.4f} ({se_css[1]:.4f}), s2={s2_css:.4e}")
macro("phiCSS", f(b_css[0], 4)); macro("ThetaCSS", f(b_css[1], 4))
macro("phiCSSse", f(se_css[0], 4)); macro("ThetaCSSse", f(se_css[1], 4))
macro("sigmaCSS", f"{s2_css:.4e}".replace("e-0", r"\times10^{-") + "}")

# ----------------------------------------------------------------------------- Box-Cox analysis
lam_grid = np.round(np.arange(-0.5, 1.001, 0.05), 2)
prof_ll = boxcox_profile(y_tr, (1, 1, 0), (0, 1, 1, 12), lam_grid)
lam_hat = lam_grid[np.argmax(prof_ll)]
ci = lam_grid[prof_ll >= prof_ll.max() - 0.5 * 3.841]
ll_log = prof_ll[np.isclose(lam_grid, 0)][0]
print(f"Box-Cox: lambda_hat={lam_hat}, 95% CI [{ci.min()}, {ci.max()}], LR(log vs best)={2*(prof_ll.max()-ll_log):.1f}")
macro("lamHat", f(lam_hat, 2)); macro("lamLo", f(ci.min(), 2)); macro("lamHi", f(ci.max(), 2))
macro("lrLog", f(2 * (prof_ll.max() - ll_log), 1))
fig, ax = plt.subplots(figsize=(4.6, 2.4))
ax.plot(lam_grid, prof_ll, color=BLUE, marker="o", ms=2.5)
ax.axhline(prof_ll.max() - 1.92, color=GREY, ls="--", lw=0.7)
ax.axvline(0, color=ORANGE, lw=0.8); ax.text(0.01, prof_ll.min(), " log ($\\lambda=0$)", color=INK, fontsize=7.5, va="bottom")
ax.set_xlabel("Box-Cox $\\lambda$"); ax.set_ylabel("profile log-likelihood")
fig.tight_layout(); save(fig, "fig12_boxcox")
sd_early = np.std(np.diff(y[(dates.dt.year >= 1995) & (dates.dt.year <= 1999)]), ddof=1)
sd_late = np.std(np.diff(y[(dates.dt.year >= 2021)]), ddof=1)
macro("sdEarly", f(sd_early, 1)); macro("sdLate", f(sd_late, 1))
LAM2 = 0.5
m_sq = SARIMA((1, 1, 0), (0, 1, 1, 12)).fit(boxcox(y_tr, LAM2))
rt_sq = residual_tests(m_sq.resid, 2)
lb_sq = ljung_box(m_sq.resid, n_params=2)
macro("phiSq", f(m_sq.params[0], 4)); macro("ThetaSq", f(m_sq.params[1], 4))
macro("lbSqMin", f(min(p for *_, p in lb_sq), 3)); macro("mlSqP", f(rt_sq["mcleod_li"][0][3], 3))
macro("kurtSq", f(rt_sq["kurt"], 2))
ratio = lambda e_: np.std(e_[:108]) / np.std(e_[-120:])
macro("sdRatioLog", f(ratio(e), 2)); macro("sdRatioSq", f(ratio(m_sq.resid), 2))
f_sq, se_sq, lo_sq, hi_sq = m_sq.forecast(H)
Ysq, Ysq_lo, Ysq_hi = inv_boxcox(f_sq, LAM2), inv_boxcox(lo_sq, LAM2), inv_boxcox(hi_sq, LAM2)
acc_sq = accuracy(y_te, Ysq)
macro("rmseSq", f(acc_sq["RMSE"], 2)); macro("mapeSq", f(acc_sq["MAPE"], 3))
macro("coverSq", str(int(np.sum((y_te >= Ysq_lo) & (y_te <= Ysq_hi)))))

# ----------------------------------------------------------------------------- forecasting the holdout
fc, se, lo, hi = m.forecast(H)
Yf, Ylo, Yhi = np.exp(fc), np.exp(lo), np.exp(hi)
Ymean = np.exp(fc + 0.5 * se ** 2)          # mean (bias-corrected) - reported for reference
cover = int(np.sum((y_te >= Ylo) & (y_te <= Yhi)))
acc_sel = accuracy(y_te, Yf)
rows = []
for i in range(H):
    err = y_te[i] - Yf[i]
    rows.append(f"{d_te[i]:%b %Y} & {h_ if (h_ := i + 1) else ''} & {Ylo[i]:,.1f} & {Yf[i]:,.1f} & {Yhi[i]:,.1f} & {y_te[i]:,.1f} & {err:+.1f} & {100*err/y_te[i]:+.2f} \\\\")
write_tab("tab_holdout",
          "\\begin{tabular}{lrrrrrrr}\n\\toprule\nMonth & $\\ell$ & Lower 95\\% & Forecast & Upper 95\\% & Actual & $Y-\\hat Y$ & $(Y-\\hat Y)/Y$ (\\%)\\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
macro("cover", str(cover)); macro("rmseSel", f(acc_sel["RMSE"], 2)); macro("maeSel", f(acc_sel["MAE"], 2))
macro("mapeSel", f(acc_sel["MAPE"], 3)); macro("meSel", f(acc_sel["ME"], 2))
macro("fcOne", f(Yf[0], 1)); macro("fcTwelve", f(Yf[-1], 1)); macro("actTwelve", f(y_te[-1], 1))
macro("errTwelvePct", f(100 * (y_te[-1] - Yf[-1]) / y_te[-1], 2))
macro("bandTwelve", f(Yhi[-1] - Ylo[-1], 1)); macro("bandOne", f(Yhi[0] - Ylo[0], 1))
macro("bandTwelvePct", f(100 * (Yhi[-1] - Ylo[-1]) / Yf[-1] / 2, 2))
macro("meanVsMedian", f(Ymean[-1] - Yf[-1], 2))
macro("growthFc", f(100 * (Yf[-1] / y_tr[-1] - 1), 2)); macro("growthAct", f(100 * (y_te[-1] / y_tr[-1] - 1), 2))
macro("nUnder", str(int(np.sum(y_te > Yf))))

# benchmarks (ad-hoc methods) fitted on the level of the training sample
bench = {}
bench["Naive (random walk)"] = np.full(H, y_tr[-1])
drift = (y_tr[-1] - y_tr[0]) / (len(y_tr) - 1)
bench["Random walk with drift"] = y_tr[-1] + drift * np.arange(1, H + 1)
bench["Seasonal naive"] = y_tr[-12:].copy()
a_ses, S = ses_fit(y_tr)
bench[f"SES ($\\alpha={a_ses:.2f}$)"] = np.full(H, S)
(ah, bh), L, Tr = holt_fit(y_tr)
bench[f"Holt / double exp. ($\\alpha={ah:.2f},\\beta={bh:.2f}$)"] = L + Tr * np.arange(1, H + 1)
for code in ("M2", "M3", "M9"):
    mm = FITS[code]
    bench[code + ": " + model_tex(mm)] = np.exp(mm.forecast(H)[0])
acc_rows = [("\\textbf{M1: " + model_tex(m) + " (selected)}", acc_sel)]
for k_, v in bench.items():
    acc_rows.append((k_, accuracy(y_te, v)))
lines = [f"{nm} & {a['RMSE']:.2f} & {a['MAE']:.2f} & {a['MAPE']:.3f} & {a['ME']:+.2f} \\\\" for nm, a in acc_rows]
write_tab("tab_accuracy",
          "\\begin{tabular}{lrrrr}\n\\toprule\nMethod & RMSE & MAE (MAD) & MAPE (\\%) & Mean error\\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
ACC = {nm: a for nm, a in acc_rows}
for nm, a in acc_rows:
    print(f"  {nm[:60]:60s} RMSE={a['RMSE']:7.2f} MAE={a['MAE']:7.2f} MAPE={a['MAPE']:.3f}%")
holt_acc = accuracy(y_te, bench[[k_ for k_ in bench if k_.startswith("Holt")][0]])
macro("rmseHolt", f(holt_acc["RMSE"], 2)); macro("mapeHolt", f(holt_acc["MAPE"], 3))
macro("rmseNaive", f(accuracy(y_te, bench["Naive (random walk)"])["RMSE"], 2))
macro("mapeNaive", f(accuracy(y_te, bench["Naive (random walk)"])["MAPE"], 3))
rwd = accuracy(y_te, bench["Random walk with drift"]); macro("rmseRWD", f(rwd["RMSE"], 2)); macro("mapeRWD", f(rwd["MAPE"], 3))
snv = accuracy(y_te, bench["Seasonal naive"]); macro("rmseSN", f(snv["RMSE"], 2))
macro("alphaSES", f(a_ses, 2)); macro("alphaHolt", f(ah, 2)); macro("betaHolt", f(bh, 2))
m3acc = accuracy(y_te, np.exp(FITS["M3"].forecast(H)[0])); macro("rmseMthree", f(m3acc["RMSE"], 2)); macro("mapeMthree", f(m3acc["MAPE"], 3))
m2acc = accuracy(y_te, np.exp(FITS["M2"].forecast(H)[0])); macro("rmseMtwo", f(m2acc["RMSE"], 2))
m9acc = accuracy(y_te, np.exp(FITS["M9"].forecast(H)[0])); macro("rmseMnine", f(m9acc["RMSE"], 2))
macro("rmseRatioNaive", f(accuracy(y_te, bench["Naive (random walk)"])["RMSE"] / acc_sel["RMSE"], 1))

# one-step-ahead updating through the holdout
upd = m.one_step_updates(x[-H:])
Y1 = np.exp(upd[:, 0])
acc_upd = accuracy(y_te, Y1)
cover1 = int(np.sum((y_te >= np.exp(upd[:, 2])) & (y_te <= np.exp(upd[:, 3]))))
macro("rmseUpd", f(acc_upd["RMSE"], 2)); macro("maeUpd", f(acc_upd["MAE"], 2)); macro("mapeUpd", f(acc_upd["MAPE"], 3))
macro("coverUpd", str(cover1))
rows = [f"{d_te[i]:%b %Y} & {np.exp(upd[i,2]):,.1f} & {Y1[i]:,.1f} & {np.exp(upd[i,3]):,.1f} & {y_te[i]:,.1f} & {y_te[i]-Y1[i]:+.1f} \\\\" for i in range(H)]
write_tab("tab_update",
          "\\begin{tabular}{lrrrrr}\n\\toprule\nMonth & Lower 95\\% & 1-step forecast & Upper 95\\% & Actual & $Y-\\hat Y$\\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# Fig 9: holdout forecast
st = n - H - 48
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.plot(dates.iloc[st:n - H], y[st:n - H], color=BLUE, label="observed (training)")
ax.fill_between(d_te, Ylo, Yhi, color=BAND, alpha=0.9, lw=0, label="95% forecast interval, M1")
ax.plot(d_te, Yf, color=ORANGE, marker="o", ms=3, label="M1 forecast (origin Oct 2025)")
ax.plot(d_te, y_te, color=INK, marker="s", ms=3, ls="none", label="actual (holdout)")
ax.plot(d_te, Y1, color=AQUA, ls="--", lw=1.1, label="M1 one-step updated forecast")
hk = [k_ for k_ in bench if k_.startswith("Holt")][0]
ax.plot(d_te, bench[hk], color=YELLOW, ls=":", lw=1.4, label="Holt double exp. smoothing")
ax.set_ylabel("USD bn")
ax.legend(fontsize=7, loc="upper left", ncol=2)
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
fig.tight_layout()
save(fig, "fig09_holdout")


# ----------------------------------------------------------------------------- rolling-origin backtest
# 12-month-ahead forecasts from 41 origins (every 3 months, Oct 2015 - Oct 2025).
# No look-ahead: at every origin the model is RE-SELECTED from the 9 candidates with the
# same rule used on the training sample (all terms significant, Ljung-Box passed at
# K = 12..48, lowest BIC), using only the data available at that origin, and then
# re-estimated. Nothing from after the origin is used, not even the model order.


def select_order(xs):
    """Apply the selection rule to the series xs (data up to the origin only)."""
    fits = []
    for code_, o_, so_, c_, _ in CANDS:
        try:
            m_ = SARIMA(o_, so_, c_).fit(xs)
        except Exception:
            continue
        lb_ = ljung_box(m_.resid, n_params=m_.k_arma)
        ok_ = all(p_ < 0.05 for p_ in m_.pvalues) and all(p_ > 0.05 for *_, p_ in lb_)
        fits.append((not ok_, m_.bic_m, code_, m_))   # adequate models first, then lowest BIC
    fits.sort(key=lambda t: (t[0], t[1]))
    return fits[0][2], fits[0][3]


SPEC = {c_: (o_, so_, k_) for c_, o_, so_, k_, _ in CANDS}
print("\nRolling-origin backtest with model re-selection at every origin (takes a few minutes)...")
origins = list(range(n - H - 120, n - H + 1, 3))
BT = {"M1": [], "Holt": [], "RWD": [], "SQ": []}
bt_cover_sq = []
bt_cover, bt_act = [], []
bt_sel = []
BT_FIX, bt_cover_fix = [], []          # reference: order fixed at M1 (the earlier, look-ahead version)
for o in origins:
    ytr_o, act = y[:o], y[o:o + H]
    sel_o, mo = select_order(np.log(ytr_o))
    bt_sel.append(sel_o)
    print(f"  origin {dates.iloc[o - 1]:%b %Y}: selected {sel_o}")
    fo, seo, loo, hio = mo.forecast(H)
    BT["M1"].append(act - np.exp(fo))
    bt_cover.append((act >= np.exp(loo)) & (act <= np.exp(hio)))
    mfix = mo if sel_o == "M1" else SARIMA((1, 1, 0), (0, 1, 1, 12)).fit(np.log(ytr_o))
    ff, _, lf, hf = mfix.forecast(H)
    BT_FIX.append(act - np.exp(ff)); bt_cover_fix.append((act >= np.exp(lf)) & (act <= np.exp(hf)))
    (aa, bb), LL, TT = holt_fit(ytr_o)
    BT["Holt"].append(act - (LL + TT * np.arange(1, H + 1)))
    dd_ = (ytr_o[-1] - ytr_o[0]) / (len(ytr_o) - 1)
    BT["RWD"].append(act - (ytr_o[-1] + dd_ * np.arange(1, H + 1)))
    o_s, so_s, c_s = SPEC[sel_o]
    msq = SARIMA(o_s, so_s, c_s).fit(boxcox(ytr_o, LAM2))
    fq, sq_se, lq, hq = msq.forecast(H)
    BT["SQ"].append(act - inv_boxcox(fq, LAM2))
    bt_cover_sq.append((act >= inv_boxcox(lq, LAM2)) & (act <= inv_boxcox(hq, LAM2)))
    bt_act.append(act)
bt_act = np.array(bt_act)
BTE = {k_: np.array(v) for k_, v in BT.items()}
bt_cover = np.array(bt_cover)
covid = np.array([pd.Timestamp("2019-03-01") <= dates.iloc[o] <= pd.Timestamp("2021-06-01") for o in origins])
bt_lines = []
labels = {"M1": "SARIMA re-selected at each origin, log", "SQ": "Same SARIMA, square root ($\\lambda=0.5$)", "Holt": "Holt double exp. smoothing", "RWD": "Random walk with drift"}
for k_, E in BTE.items():
    rm = np.sqrt((E ** 2).mean()); mp = 100 * np.abs(E / bt_act).mean()
    r1_ = np.sqrt((E[:, 0] ** 2).mean()); r3_ = np.sqrt((E[:, 2] ** 2).mean()); r12_ = np.sqrt((E[:, -1] ** 2).mean())
    rx = np.sqrt((E[~covid] ** 2).mean())
    bt_lines.append(f"{labels[k_]} & {r1_:.2f} & {r3_:.2f} & {r12_:.2f} & {rm:.2f} & {mp:.3f} & {rx:.2f} \\\\")
    print(f"  {k_:5s} RMSE h1={r1_:.2f} h3={r3_:.2f} h12={r12_:.2f} all={rm:.2f} MAPE={mp:.3f} ex-COVID={rx:.2f}")
    kw = {"M1": "Sar", "Holt": "Holt", "RWD": "Rwd", "SQ": "Sq"}[k_]
    macro(f"bt{kw}One", f(r1_, 2)); macro(f"bt{kw}Twelve", f(r12_, 2)); macro(f"bt{kw}All", f(rm, 2))
    macro(f"bt{kw}Mape", f(mp, 3)); macro(f"bt{kw}Ex", f(rx, 2)); macro(f"bt{kw}Three", f(r3_, 2))
write_tab("tab_backtest",
          "\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{RMSE by horizon} & \\multicolumn{2}{c}{All horizons} & RMSE excl.\\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
          "Method & $\\ell=1$ & $\\ell=3$ & $\\ell=12$ & RMSE & MAPE (\\%) & COVID origins\\\\\n\\midrule\n"
          + "\n".join(bt_lines) + "\n\\bottomrule\n\\end{tabular}\n")
macro("btN", str(len(origins))); macro("btCover", f(100 * bt_cover.mean(), 1))
macro("btCoverOne", f(100 * bt_cover[:, 0].mean(), 1)); macro("btCoverTwelve", f(100 * bt_cover[:, -1].mean(), 1))
macro("btFirst", f"{dates.iloc[origins[0] - 1]:%B %Y}"); macro("btLast", f"{dates.iloc[origins[-1] - 1]:%B %Y}")
macro("btNcovid", str(int(covid.sum())))
# which model the rule picked at each origin, and the effect of removing the look-ahead
from collections import Counter
sel_count = Counter(bt_sel)
print("  models selected across origins:", dict(sel_count))
macro("btSelMone", str(sel_count.get("M1", 0)))
others = [f"{c_} ({k_})" for c_, k_ in sorted(sel_count.items()) if c_ != "M1"]
macro("btSelOthers", ", ".join(others) if others else "none")
macro("btSelNother", str(len(origins) - sel_count.get("M1", 0)))
BT_FIX = np.array(BT_FIX); bt_cover_fix = np.array(bt_cover_fix)
macro("btFixOne", f(np.sqrt((BT_FIX[:, 0] ** 2).mean()), 2))
macro("btFixTwelve", f(np.sqrt((BT_FIX[:, -1] ** 2).mean()), 2))
macro("btFixAll", f(np.sqrt((BT_FIX ** 2).mean()), 2))
macro("btFixCover", f(100 * bt_cover_fix.mean(), 1))
bt_cover_sq = np.array(bt_cover_sq)
macro("btCoverSq", f(100 * bt_cover_sq.mean(), 1)); macro("btCoverSqTwelve", f(100 * bt_cover_sq[:, -1].mean(), 1))
fig, ax = plt.subplots(figsize=(5.6, 2.6))
hh = np.arange(1, H + 1)
for k_, col, ls in [("M1", ORANGE, "-"), ("SQ", AQUA, "-."), ("Holt", YELLOW, ":"), ("RWD", GREY, "--")]:
    ax.plot(hh, np.sqrt((BTE[k_] ** 2).mean(axis=0)), color=col, ls=ls, marker="o", ms=3, label=labels[k_].replace("\\mathrm", ""))
ax.set_xlabel("forecast horizon $\\ell$ (months)"); ax.set_ylabel("RMSE, USD bn"); ax.set_xticks(hh)
ax.legend(fontsize=7.5)
fig.tight_layout()
save(fig, "fig11_backtest")

# ----------------------------------------------------------------------------- final model on full sample, real forecast
sel_full, _ = select_order(x)          # re-apply the selection rule to all data up to October 2026
print(f"\nSelection rule applied to the full sample picks: {sel_full}")
macro("selFull", sel_full)
mf = SARIMA((1, 1, 0), (0, 1, 1, 12)).fit(x)
print("\nFull-sample re-estimation\n" + mf.summary())
lbf = ljung_box(mf.resid, n_params=mf.k_arma)
macro("phiFull", f(mf.params[0], 4)); macro("ThetaFull", f(mf.params[1], 4))
macro("phiFullSE", f(mf.bse[0], 4)); macro("ThetaFullSE", f(mf.bse[1], 4))
macro("lbFullPa", f(lbf[0][3], 3)); macro("lbFullPd", f(lbf[3][3], 3)); macro("sigmaFull", f(np.sqrt(mf.MS) * 100, 3))
ff, sef, lof, hif = mf.forecast(H)
Ff, Flo, Fhi = np.exp(ff), np.exp(lof), np.exp(hif)
fdates = pd.date_range(dates.iloc[-1] + pd.offsets.MonthBegin(1), periods=H, freq="MS")
rows = [f"{fdates[i]:%b %Y} & {Flo[i]:,.1f} & {Ff[i]:,.1f} & {Fhi[i]:,.1f} & {100*(Ff[i]/y[-1]-1):+.2f} \\\\" for i in range(H)]
write_tab("tab_future",
          "\\begin{tabular}{lrrrr}\n\\toprule\nMonth & Lower 95\\% & Forecast & Upper 95\\% & Cum. change vs Oct 2026 (\\%)\\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
macro("futStart", f"{fdates[0]:%B %Y}"); macro("futEnd", f"{fdates[-1]:%B %Y}")
macro("futDec", f(Ff[1], 1)); macro("futJan", f(Ff[2], 1)); macro("futEndVal", f(Ff[-1], 1))
macro("futLo", f(Flo[-1], 1)); macro("futHi", f(Fhi[-1], 1)); macro("futGrowth", f(100 * (Ff[-1] / y[-1] - 1), 2))
macro("futDecInc", f(Ff[1] - y[-1], 1)); macro("futJanDrop", f(Ff[2] - Ff[1], 1))
macro("futNovInc", f(Ff[0] - y[-1], 1))

# ----------------------------------------------------------------------------- parameter stability (pre-COVID sub-sample)
# Does the COVID-19 surge drive the estimates? Re-fit M1 on data up to December 2019 only.
i_pre = int(np.where(dates <= pd.Timestamp("2019-12-31"))[0][-1]) + 1
mp = SARIMA((1, 1, 0), (0, 1, 1, 12)).fit(x[:i_pre])
lbp = ljung_box(mp.resid, n_params=mp.k_arma)
print(f"\nStability check: M1 fitted on {dates.iloc[0]:%b %Y} - {dates.iloc[i_pre-1]:%b %Y} only\n" + mp.summary())
macro("preEnd", f"{dates.iloc[i_pre - 1]:%B %Y}"); macro("nPre", str(i_pre))
macro("phiPre", f(mp.params[0], 4)); macro("ThetaPre", f(mp.params[1], 4))
macro("phiPreSE", f(mp.bse[0], 4)); macro("ThetaPreSE", f(mp.bse[1], 4))
macro("lbPrePa", f(lbp[0][3], 3)); macro("lbPrePd", f(lbp[3][3], 3))
macro("phiShift", f(abs(mf.params[0] - mp.params[0]) / mp.bse[0], 1))
macro("ThetaShift", f(abs(mf.params[1] - mp.params[1]) / mp.bse[1], 1))

fig, ax = plt.subplots(figsize=(7.2, 2.8))
st = n - 60
ax.plot(dates.iloc[st:], y[st:], color=BLUE, label="observed")
ax.fill_between(fdates, Flo, Fhi, color=BAND, alpha=0.9, lw=0, label="95% forecast interval")
ax.plot(fdates, Ff, color=ORANGE, marker="o", ms=3, label="forecast, M1 re-estimated on full sample")
ax.set_ylabel("USD bn"); ax.legend(fontsize=7.5, loc="upper left")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
fig.tight_layout()
save(fig, "fig10_future")

# ----------------------------------------------------------------------------- write outputs
with open(os.path.join(OUT, "results_macros.tex"), "w") as fh:
    fh.write("% auto-generated by currency_analysis.py - do not edit by hand\n")
    for k_, v in MACROS.items():
        assert k_.isalpha(), k_
        fh.write(f"\\newcommand{{\\{k_}}}{{{v}}}\n")
res = {
    "selected": {"label": m.label, "params": dict(zip(m.names, m.params.tolist())), "se": m.bse.tolist(),
                 "MS": m.MS, "aic_m": m.aic_m, "bic_m": m.bic_m, "loglik": m.llf},
    "holdout": {"forecast": Yf.tolist(), "lower": Ylo.tolist(), "upper": Yhi.tolist(), "actual": y_te.tolist(),
                "accuracy": acc_sel, "coverage": cover},
    "future": {"dates": [str(d.date()) for d in fdates], "forecast": Ff.tolist(), "lower": Flo.tolist(), "upper": Fhi.tolist()},
    "macros": MACROS,
}
with open(os.path.join(OUT, "results.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)

# ----------------------------------------------------------------------------- optional cross-check with statsmodels
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    sm = SARIMAX(x_tr, order=(1, 1, 0), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    print("\nstatsmodels cross-check (note: statsmodels reports MA terms with the opposite sign):")
    print(sm.params)
except Exception as exc:  # statsmodels not installed - the toolkit is self-sufficient
    print("\n(Optional statsmodels cross-check not run: statsmodels is not installed. This does not affect any result.)")
print(f"\nDone. All outputs (figures, tables, numbers) are in: {OUT}")
