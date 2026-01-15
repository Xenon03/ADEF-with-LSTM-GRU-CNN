# -*- coding: utf-8 -*-
"""
Wrapper ADEF: det_pwwl_cnn.py

===============================================================================
1. SCOPO GENERALE DEL FILE
===============================================================================
Questo file implementa un wrapper ADEF per un detector di anomaly detection
basato su reti neurali convoluzionali (CNN), utilizzando come backend la classe
`ConvNN` definita nel modulo `pwwl.cnn`.

Il wrapper ha il compito di adattare il modello CNN all’interfaccia richiesta
dal framework ADEF, occupandosi di tutti gli aspetti infrastrutturali e
metodologici che non riguardano direttamente l’architettura neurale:
- gestione dell’I/O e del formato dei dati,
- preprocessing (imputazione e standardizzazione),
- split train/validation senza data leakage,
- calibrazione della soglia di anomalia θ,
- allineamento temporale degli output forecast-based,
- produzione delle colonne `stat` e `result` compatibili con gli evaluator ADEF.

===============================================================================
2. DIFFERENZA CON LSTM E GRU
===============================================================================
A differenza dei wrapper LSTM e GRU, questo modello è forecast-based:
il modello CNN apprende a predire il valore futuro della serie (one-step-ahead).
L’anomalia è definita come errore elevato tra valore predetto e valore reale,
non come errore di ricostruzione dell’input.

Questa scelta comporta:
- un warm-up più lungo,
- un allineamento temporale differente,
- la presenza di NaN iniziali nello score `stat`.

===============================================================================
3. CONFIGURAZIONE AMBIENTE
===============================================================================
Prima dell’import di TensorFlow vengono impostate:
- CUDA_VISIBLE_DEVICES = -1 (forza CPU),
- TF_CPP_MIN_LOG_LEVEL = 2 (riduce log verbosi).

Questo rende il codice più portabile e stabile in ambienti senza GPU.

===============================================================================
4. FUNZIONI DI UTILITÀ
===============================================================================
_cfg_get:
  Accesso robusto ai parametri di configurazione ADEF.

_first_df_in:
  Estrazione del DataFrame da input eterogeneo (DataFrame o dict).

_split_train_val:
  Split temporale train/validation (chronological di default).

_impute_median_fit / _impute_apply:
  Imputazione robusta basata sulla mediana, fittata solo sul training set.

_safe_quantile:
  Calcolo robusto dei quantili per la calibrazione della soglia θ.

_align_forecast_to_series / _align_forecast_stat_to_series:
  Allineamento degli output forecast-based alla serie originale.
  I primi history+1 campioni non hanno score valido.

_fingerprint_for_fit:
  Hash MD5 per caching del training nella stessa esecuzione.

===============================================================================
5. CLASSE Det_PWWL_CNN
===============================================================================
La classe Det_PWWL_CNN estende Det_Generic e rappresenta l’interfaccia ADEF
del detector CNN.

create:
  Inizializza lo stato persistente del modello (detector, feature,
  parametri di preprocessing, soglia, pesi Keras).

_pick_features:
  Selezione delle feature secondo strategia gerarchica, evitando leakage.

_format_output:
  Costruzione del DataFrame finale con colonne `stat`, `result` e `type`.

===============================================================================
6. PERSISTENZA ROBUSTA DEL MODELLO
===============================================================================
Poiché TensorFlow/Keras non è serializzabile in modo affidabile con pickle,
il wrapper salva manualmente:
- i pesi del modello come array NumPy,
- i parametri architetturali.

In fase di detection, se necessario, il modello viene ricostruito e i pesi
ripristinati, evitando il collasso delle metriche.

===============================================================================
7. PIPELINE DI TRAINING
===============================================================================
La funzione adef_train:
1. Estrae il DataFrame.
2. Seleziona le feature.
3. Applica imputazione e scaling fittati solo sul training.
4. Genera finestre temporali per il forecasting.
5. Addestra la CNN.
6. Calcola errori di previsione su validation.
7. Calibra la soglia θ.
8. Calcola `stat` e `result` sull’intera serie.

===============================================================================
8. PIPELINE DI DETECTION
===============================================================================
La funzione adef_detect:
1. Ripristina il modello e i pesi se necessario.
2. Applica preprocessing coerente con il training.
3. Calcola lo score continuo (`stat`).
4. Applica la soglia θ per ottenere `result`.
5. Restituisce il DataFrame conforme ad ADEF.
===============================================================================
"""

from __future__ import annotations

# ---------------------------------------------------------------------
# IMPORTANTISSIMO: disabilitare CUDA *prima* di importare TensorFlow.
# ---------------------------------------------------------------------
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
# Riduce i log INFO di TF (opzionale; 2=WARNING+, 3=ERROR only).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import hashlib
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

import tools.log as log
from adm_generic import Det_Generic

# ---------------------------------------------------------------------
# Import del backend originale PWWL (cnn.py)
# ---------------------------------------------------------------------
try:
    from pwwl.cnn import ConvNN  # type: ignore
except Exception:  # pragma: no cover
    from .pwwl.cnn import ConvNN  # type: ignore


# ==========================================================
#  Utilities: configurazione, estrazione DataFrame, preprocessing
# ==========================================================

def _cfg_get(cfg, key, default=None):
    try:
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        if hasattr(cfg, "get"):
            v = cfg.get(key)
            return default if v is None else v
        return cfg[key]
    except Exception:
        return default


def _first_df_in(obj: Any) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, dict):
        for k in ("df", "data", "t_data", "a_data", "attack", "train", "test", "val", "cycle"):
            v = obj.get(k, None)
            if isinstance(v, pd.DataFrame):
                return v
        for v in obj.values():
            if isinstance(v, pd.DataFrame):
                return v
    raise TypeError(f"Expected DataFrame (or dict containing one), got {type(obj)}")


def _split_train_val(X: np.ndarray, val_split: float, mode: str = "chronological", seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    n = len(X)
    vs = float(val_split) if val_split is not None else 0.0
    vs = max(0.0, min(0.9, vs))
    if n <= 1 or vs <= 0.0:
        return X, X[:0]

    n_val = max(1, int(round(n * vs)))

    if mode == "random":
        rng = np.random.default_rng(int(seed))
        idx = rng.permutation(n)
        val_idx = idx[:n_val]
        tr_idx = idx[n_val:]
        if tr_idx.size == 0:
            tr_idx = idx[: max(1, n - n_val)]
            val_idx = idx[max(1, n - n_val):]
        return X[tr_idx], X[val_idx]

    if n - n_val <= 0:
        n_val = max(1, n // 2)
    return X[: n - n_val], X[n - n_val:]


def _impute_median_fit(X: np.ndarray) -> np.ndarray:
    Xf = X.astype(np.float64, copy=False)
    med = np.nanmedian(np.where(np.isfinite(Xf), Xf, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return med.astype(np.float32)


def _impute_apply(X: np.ndarray, fill: np.ndarray) -> np.ndarray:
    Xo = X.astype(np.float32, copy=True)
    bad = ~np.isfinite(Xo)
    if bad.any():
        Xo[bad] = np.take(fill, np.where(bad)[1]).astype(np.float32)
    return Xo


def _safe_quantile(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    xf = x[np.isfinite(x)]
    if xf.size == 0:
        raise RuntimeError("Cannot compute quantile: all values are non-finite.")
    q = float(np.clip(q, 0.0, 1.0))
    return float(np.quantile(xf, q))


def _align_forecast_to_series(n: int, history: int, det_windows: np.ndarray) -> np.ndarray:
    det_windows = np.asarray(det_windows).reshape(-1)
    out = np.zeros(n, dtype=np.int32)

    if det_windows.size == 0:
        return out
    if det_windows.size == n:
        out[:] = det_windows.astype(np.int32)
        return out

    h = int(history)
    expected = n - h - 1
    if expected <= 0:
        return out

    if det_windows.size != expected:
        raise RuntimeError(
            f"[PWWL_CNN] align mismatch (forecast): n={n}, history={h}, len(det)={det_windows.size}, expected={expected} or {n}"
        )

    start = h + 1
    out[start:start + expected] = det_windows.astype(np.int32)
    return out


def _align_forecast_stat_to_series(n: int, history: int, stat_windows: np.ndarray) -> np.ndarray:
    stat_windows = np.asarray(stat_windows, dtype=np.float64).reshape(-1)
    out = np.full(n, np.nan, dtype=np.float64)

    if stat_windows.size == 0:
        return out
    if stat_windows.size == n:
        out[:] = stat_windows
        return out

    h = int(history)
    expected = n - h - 1
    if expected <= 0:
        return out

    if stat_windows.size != expected:
        raise RuntimeError(
            f"[PWWL_CNN] stat align mismatch: n={n}, history={h}, len(stat)={stat_windows.size}, expected={expected} or {n}"
        )

    start = h + 1
    out[start:start + expected] = stat_windows
    return out


def _fingerprint_for_fit(X: np.ndarray, features: List[str], cfg: dict, extra: str = "") -> str:
    items = [
        ("shape", tuple(X.shape)),
        ("features", tuple(features)),
        ("history", int(_cfg_get(cfg, "history", 50))),
        ("epochs", int(_cfg_get(cfg, "epochs", 10))),
        ("batch_size", int(_cfg_get(cfg, "batch_size", 32))),
        ("val_split", float(_cfg_get(cfg, "val_split", 0.2))),
        ("split_mode", str(_cfg_get(cfg, "split_mode", "chronological"))),
        ("seed", int(_cfg_get(cfg, "seed", 42))),
        ("units", int(_cfg_get(cfg, "filters", _cfg_get(cfg, "units", 64)))),
        ("kernel", int(_cfg_get(cfg, "kernels", _cfg_get(cfg, "kernel", 3)))),
        ("layers", int(_cfg_get(cfg, "layers", 2))),
        ("activation", str(_cfg_get(cfg, "activation", "relu"))),
        ("optimizer", str(_cfg_get(cfg, "optimizer", "adam"))),
        ("extra", str(extra)),
    ]

    h = hashlib.md5()
    h.update(repr(items).encode())

    if X.size:
        head = np.ascontiguousarray(X[: min(16, len(X))])
        tail = np.ascontiguousarray(X[max(0, len(X) - 16):])
        h.update(head.tobytes())
        h.update(tail.tobytes())

    return h.hexdigest()


# ==========================================================
#  Wrapper ADEF
# ==========================================================

class Det_PWWL_CNN(Det_Generic):
    algo = "pwwl_cnn"

    def __init__(self, logger=None):
        super().__init__("pwwl_cnn", logger)
        self.log = logger if logger is not None else log.getLogger()
        self._fit_cache: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _disable_gpu_if_needed():
        # Ridondante rispetto a CUDA_VISIBLE_DEVICES=-1, ma innocuo.
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass

    def create(self, cfg):
        history = int(_cfg_get(cfg, "history", 50))
        det = ConvNN(history=history, verbose=int(_cfg_get(cfg, "tf_verbose", 0)))
        if not hasattr(det, "inner"):
            det.inner = None

        return {
            "detector": det,
            "features": None,
            "fill_values": None,
            "scaler_mean": None,
            "scaler_std": None,
            "val_instance_err": None,
            "val_err_src": None,
            "theta": None,
            "theta_src": None,
            "history": history,
            "_fit_fp": None,

            # --- Persistenza robusta (pkl-safe) ---
            "_keras_weights": None,   # lista di pesi Keras
            "_keras_params": None,    # dict dei parametri ConvNN
        }

    def _pick_features(self, df: pd.DataFrame, cfg) -> List[str]:
        label_col = _cfg_get(cfg, "label", "label")
        exclude = {"time", "index", "type", "result", "stat"}
        if label_col:
            exclude.add(label_col)

        cfg_feats = _cfg_get(cfg, "features", None)
        if isinstance(cfg_feats, (list, tuple)) and cfg_feats:
            feats = [c for c in cfg_feats if c in df.columns]
            if feats:
                return feats

        preferred = [c for c in ("temp", "tc") if c in df.columns and c not in exclude]
        if preferred:
            return preferred

        num_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            raise ValueError("[PWWL_CNN] No usable numeric feature columns found.")
        return num_cols

    def _format_output(self, df, stat_w, det_w, history):
        out = df.copy()

        stat_series = _align_forecast_stat_to_series(len(out), int(history), stat_w)
        out["stat"] = stat_series
        out["score"] = stat_series  
        out["result"] = _align_forecast_to_series(len(out), int(history), det_w)

        if "type" not in out.columns:
            out.insert(len(out.columns) - 1, "type", 0)
        return out

    # ----------------------------------------------------------
    #  Persistenza/restore (risolve metriche che collassano a 0.50)
    # ----------------------------------------------------------

    def _ensure_inner(self, model: dict, cfg, features: List[str]) -> ConvNN:
        """
        Garantisce che `model["detector"].inner` esista e abbia i pesi corretti.

        Caso d'uso:
        - Dopo un save/load pickle (ext=pkl) `inner` può risultare None o non serializzato.
        - In tal caso: ricrea architettura + ricarica pesi da `model["_keras_weights"]`.
        """
        history = int(model.get("history", _cfg_get(cfg, "history", 50)))
        tf_verbose = int(_cfg_get(cfg, "tf_verbose", 0))

        det: ConvNN = model.get("detector")
        if det is None:
            det = ConvNN(history=history, verbose=tf_verbose)
            if not hasattr(det, "inner"):
                det.inner = None
            model["detector"] = det

        # Assicura che det.params sia coerente (necessario per rebuild).
        units = int(_cfg_get(cfg, "filters", _cfg_get(cfg, "units", 64)))
        kernel = int(_cfg_get(cfg, "kernels", _cfg_get(cfg, "kernel", 3)))
        layers_n = int(_cfg_get(cfg, "layers", 2))
        activation = str(_cfg_get(cfg, "activation", "relu"))
        optimizer_name = str(_cfg_get(cfg, "optimizer", "adam"))

        det.params["nI"] = int(len(features))
        det.params["units"] = int(units)
        det.params["history"] = int(history)
        det.params["kernel"] = int(kernel)
        det.params["layers"] = int(layers_n)
        det.params["activation"] = activation
        det.params["optimizer"] = optimizer_name
        det.params["verbose"] = int(tf_verbose)

        # Se inner manca, ricostruisci architettura.
        if getattr(det, "inner", None) is None:
            det.create_model()

        # Se ho pesi picklable, provo SEMPRE a ripristinarli.
        w = model.get("_keras_weights")
        if w is not None and getattr(det, "inner", None) is not None:
            try:
                det.inner.set_weights(w)
            except Exception as ex:
                self.log.warning(f"[PWWL_CNN] unable to restore keras weights: {ex}")

        return det

    def _stash_inner_weights(self, model: dict, det: ConvNN):
        """
        Salva pesi e parametri in forma picklable.
        """
        if getattr(det, "inner", None) is not None:
            try:
                model["_keras_weights"] = det.inner.get_weights()
                model["_keras_params"] = dict(det.params)
            except Exception as ex:
                self.log.warning(f"[PWWL_CNN] unable to stash keras weights: {ex}")

    # ----------------------------
    # ADEF entry-points
    # ----------------------------

    def adef_train(self, cycle, cfg, model):
        self._disable_gpu_if_needed()
        try:
            cfg.setdefault("type", "stat")
        except Exception:
            pass

        df = _first_df_in(cycle)
        features = self._pick_features(df, cfg)

        history = int(_cfg_get(cfg, "history", model.get("history", 50)))
        epochs = int(_cfg_get(cfg, "epochs", 10))
        batch_size = int(_cfg_get(cfg, "batch_size", 32))
        val_split = float(_cfg_get(cfg, "val_split", 0.2))
        split_mode = str(_cfg_get(cfg, "split_mode", "chronological"))
        seed = int(_cfg_get(cfg, "seed", 42))
        window = int(_cfg_get(cfg, "window", 1))
        eval_bs = int(_cfg_get(cfg, "eval_batch_size", 4096))
        tf_verbose = int(_cfg_get(cfg, "tf_verbose", 0))
        use_callbacks = bool(_cfg_get(cfg, "use_callbacks", True))

        np.random.seed(seed)
        tf.random.set_seed(seed)

        thr_val = _cfg_get(cfg, "threshold_value", None)
        thr_q = _cfg_get(cfg, "threshold_quantile", None)
        if thr_val is not None:
            theta_src = ("value", float(thr_val))
        else:
            if thr_q is None:
                thr_q = _cfg_get(cfg, "threshold", 0.9995)
            theta_src = ("quantile", float(np.clip(float(thr_q), 0.0, 1.0)))

        X_raw = df[features].to_numpy(dtype=np.float32)
        fill = _impute_median_fit(X_raw)
        X_raw = _impute_apply(X_raw, fill)

        fit_fp = _fingerprint_for_fit(X_raw, features, cfg, extra="pwwl_convnn_forecast_stat")
        force_retrain = bool(_cfg_get(cfg, "force_retrain", False))
        cached = self._fit_cache.get(fit_fp) if (not force_retrain) else None

        # Garantisce presenza di det.inner (utile anche se si entra qui dopo reload).
        det = self._ensure_inner(model, cfg, features)

        if cached is None:
            X_tr, X_val = _split_train_val(X_raw, val_split, split_mode, seed)

            if len(X_tr) < history + 2:
                raise RuntimeError(
                    f"[PWWL_CNN] Not enough train samples ({len(X_tr)}) for history={history} and one-step forecasting."
                )

            mu = X_tr.mean(axis=0).astype(np.float32)
            sigma = X_tr.std(axis=0).astype(np.float32)
            sigma = np.where(np.isfinite(sigma) & (sigma > 1e-8), sigma, 1.0).astype(np.float32)

            X_tr_s = (X_tr - mu) / sigma
            X_val_s = (X_val - mu) / sigma if len(X_val) else X_val

            Xtr_w, Ytr_w = det.transform_to_window_data(X_tr_s, X_tr_s, target_size=1)
            if len(Xtr_w) == 0:
                raise RuntimeError("[PWWL_CNN] 0 train windows; cannot train.")

            train_params: Dict[str, Any] = {
                "epochs": int(epochs),
                "steps_per_epoch": int(np.ceil(len(Xtr_w) / max(1, batch_size))),
                "verbose": int(tf_verbose),
            }

            val_err_src = "train"
            if len(X_val_s) >= history + 2:
                Xval_w, Yval_w = det.transform_to_window_data(X_val_s, X_val_s, target_size=1)
                if len(Xval_w) > 0:
                    train_params["validation_data"] = (Xval_w, Yval_w)
                    train_params["validation_steps"] = int(np.ceil(len(Xval_w) / max(1, batch_size)))
                    val_err_src = "val"

            det.train(
                Xtr_w,
                Ytr_w,
                use_callbacks=use_callbacks,
                batch_size=int(batch_size),
                **train_params,
            )

            # Salva pesi/params in modo pkl-safe.
            self._stash_inner_weights(model, det)

            base_series = X_val_s if val_err_src == "val" else X_tr_s
            base_err = det.reconstruction_errors(base_series, batches=False, eval_batch_size=eval_bs, verbose=0)
            base_err = np.asarray(base_err, dtype=np.float64)
            val_instance_err = np.nanmean(base_err, axis=1).astype(np.float64, copy=False)

            self._fit_cache[fit_fp] = dict(
                features=features,
                fill_values=fill,
                scaler_mean=mu,
                scaler_std=sigma,
                val_instance_err=val_instance_err,
                val_err_src=val_err_src,
                history=history,
                # Salva anche questi per restore senza dipendere da self._fit_cache.
                _keras_weights=model.get("_keras_weights"),
                _keras_params=model.get("_keras_params"),
            )

        cached = self._fit_cache[fit_fp]
        model.update({
            "features": cached["features"],
            "fill_values": cached["fill_values"],
            "scaler_mean": cached["scaler_mean"],
            "scaler_std": cached["scaler_std"],
            "val_instance_err": cached["val_instance_err"],
            "val_err_src": cached.get("val_err_src"),
            "history": cached["history"],
            "_fit_fp": fit_fp,
            "_keras_weights": cached.get("_keras_weights", model.get("_keras_weights")),
            "_keras_params": cached.get("_keras_params", model.get("_keras_params")),
        })
        # ora che _keras_weights è disponibile, ricostruisci/restore l'inner.
        det = self._ensure_inner(model, cfg, features)

        # Calibrazione theta
        theta = model.get("theta", None)
        if model.get("theta_src") != theta_src or theta is None or not np.isfinite(float(theta)):
            if theta_src[0] == "value":
                theta = float(theta_src[1])
            else:
                theta = _safe_quantile(model["val_instance_err"], float(theta_src[1]))
            model["theta"] = float(theta)
            model["theta_src"] = theta_src

        # Detection sull'intera serie: usa reconstruction_errors → stat_w → cached_detect.
        X_all = _impute_apply(df[features].to_numpy(dtype=np.float32), model["fill_values"])
        X_all = (X_all - model["scaler_mean"]) / model["scaler_std"]

        det = self._ensure_inner(model, cfg, features)

        err = det.reconstruction_errors(X_all, batches=False, eval_batch_size=int(eval_bs), verbose=0)
        err = np.asarray(err, dtype=np.float64)
        stat_w = np.nanmean(err, axis=1)

        det_w = det.cached_detect(stat_w, float(model["theta"]), window=int(window))
        det_w = np.asarray(det_w, dtype=np.int32).reshape(-1)

        out = self._format_output(df, stat_w, det_w, history)

        # rende picklable il detector “svuotando” inner.
        # i pesi sono già salvati in model["_keras_weights"].
        if bool(_cfg_get(cfg, "drop_inner_after_train", True)):
            try:
                det.inner = None
            except Exception:
                pass

        return out

    def adef_detect(self, cycle, cfg, model):
        self._disable_gpu_if_needed()
        try:
            cfg.setdefault("type", "stat")
        except Exception:
            pass

        df = _first_df_in(cycle)
        history = int(model.get("history", _cfg_get(cfg, "history", 50)))
        window = int(_cfg_get(cfg, "window", 1))
        eval_bs = int(_cfg_get(cfg, "eval_batch_size", 4096))

        thr_val = _cfg_get(cfg, "threshold_value", None)
        thr_q = _cfg_get(cfg, "threshold_quantile", None)
        if thr_val is not None:
            theta_src = ("value", float(thr_val))
        else:
            if thr_q is None:
                thr_q = _cfg_get(cfg, "threshold", 0.9995)
            theta_src = ("quantile", float(np.clip(float(thr_q), 0.0, 1.0)))

        features = model.get("features") or self._pick_features(df, cfg)
        fill = model.get("fill_values")
        mu = model.get("scaler_mean")
        sigma = model.get("scaler_std")
        val_instance_err = model.get("val_instance_err")

        if fill is None or mu is None or sigma is None:
            raise RuntimeError("[PWWL_CNN] Missing preprocessing params in model; did you call adef_train?")
        if val_instance_err is None:
            raise RuntimeError("[PWWL_CNN] Missing cached validation errors for threshold calibration.")

        theta = model.get("theta", None)
        if model.get("theta_src") != theta_src or theta is None or not np.isfinite(float(theta)):
            if theta_src[0] == "value":
                theta = float(theta_src[1])
            else:
                theta = _safe_quantile(val_instance_err, float(theta_src[1]))
            model["theta"] = float(theta)
            model["theta_src"] = theta_src

        X = _impute_apply(df[features].to_numpy(dtype=np.float32), fill)
        X = (X - mu) / sigma

        # Restore del modello (anche dopo reload pkl).
        det = self._ensure_inner(model, cfg, features)

        err = det.reconstruction_errors(X, batches=False, eval_batch_size=int(eval_bs), verbose=0)
        err = np.asarray(err, dtype=np.float64)
        stat_w = np.nanmean(err, axis=1)

        det_w = det.cached_detect(stat_w, float(model["theta"]), window=int(window))
        det_w = np.asarray(det_w, dtype=np.int32).reshape(-1)

        out = self._format_output(df, stat_w, det_w, history)

        # Per mantenere serializzabile anche dopo detect.
        if bool(_cfg_get(cfg, "drop_inner_after_detect", True)):
            try:
                det.inner = None
            except Exception:
                pass

        return out


# Alias
pwwl_cnn = Det_PWWL_CNN
cnn = Det_PWWL_CNN
convae = Det_PWWL_CNN
