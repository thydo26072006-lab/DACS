"""CODE TỔNG HỢP — bản PDF đồ án cơ sở báo cáo (2).pdf, 51 trang.

Python 3.12.
Chạy:  py -m pip install numpy pandas scipy scikit-learn matplotlib seaborn openpyxl pyreadr để cài thư viện 
Chạy: python -X utf8 run_benchmark.py

"""
import os
import sys
sys.dont_write_bytecode = True
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '1')
import argparse
import contextlib
import inspect
import shutil
import matplotlib
matplotlib.use('Agg')
from preprocess_data import preprocess, find_input


# ===========================================================================
# 1. SÁU PHƯƠNG PHÁP IMPUTATION VÀ ĐẶC TRƯNG DỌC
# ===========================================================================

import time

import numpy as np

import pandas as pd

from scipy.special import expit

from sklearn.impute import KNNImputer

from sklearn.linear_model import BayesianRidge, LogisticRegression

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

STATIC = ['ascites', 'copper']

DYNAMIC = ['hepato', 'bili', 'albumin']

TARGETS = STATIC + DYNAMIC

METHODS = ['Mean', 'Median', 'Mode', 'KNN', 'MICE', 'RF-FCS']

def context(d):
    """Nearest visible neighbors on either side; current visit excluded."""
    features = {}
    days = d.day.to_numpy()
    for col in DYNAMIC:
        vals = d[col].to_numpy(float)
        for side in ['prev', 'next']:
            near, gap = (np.full(len(d), np.nan), np.full(len(d), np.nan))
            for ix in d.groupby('id', sort=False).indices.values():
                last = None
                for i in ix if side == 'prev' else ix[::-1]:
                    if last is not None:
                        near[i], gap[i] = (vals[last], abs(days[i] - days[last]) / 365.25)
                    if np.isfinite(vals[i]):
                        last = i
            features[col + '_' + side] = near
            features[col + '_' + side + '_gap'] = gap
    return pd.DataFrame(features, index=d.index)

def patient_matrix(d):
    g = d.groupby('id', sort=False)
    p = g[['ascites', 'copper', 'age', 'sex_num', 'trt']].first()
    p['visits'] = g.size()
    p['span_years'] = (g.day.max() - g.day.min()) / 365.25
    for col in DYNAMIC:
        p['mean_' + col] = g[col].mean()
    return p

def visit_matrix(d):
    out = d[DYNAMIC + STATIC + ['age', 'sex_num', 'trt']].copy()
    out['day_years'] = d.day / 365.25
    out['visit_order'] = d.groupby('id').cumcount()
    out['last_visit'] = (d.day == d.groupby('id').day.transform('max')).astype(float)
    return pd.concat([out, context(d)], axis=1)

class FCS:

    def __init__(self, method, binary, targets, seed=2026, **config):
        self.method, self.binary, self.targets = (method, set(binary), list(targets))
        self.seed, self.config = (seed, config)
        self.trace = []

    def fit(self, x):
        x = np.asarray(x, float)
        self.mean = np.nanmean(x, axis=0)
        self.scale = np.nanstd(x, axis=0)
        self.scale[self.scale < 1e-10] = 1
        for j in self.binary:
            self.mean[j], self.scale[j] = (0, 1)
        z = (x - self.mean) / self.scale
        self.fill = np.nanmean(z, axis=0)
        for j in range(x.shape[1]):
            v = z[np.isfinite(z[:, j]), j]
            if self.method == 'Mode' or j in self.binary:
                values, counts = np.unique(v, return_counts=True)
                self.fill[j] = values[np.argmax(counts)]
            elif self.method == 'Median':
                self.fill[j] = np.median(v)
        assert np.isfinite(self.fill).all()
        if self.method in METHODS[:3]:
            return self
        if self.method == 'KNN':
            self.knn = KNNImputer(n_neighbors=self.config.get('k', 5), weights='distance').fit(z)
            return self
        self.chains = []
        self.iteration_diagnostics = []
        rounds = self.config.get('rounds', 20 if self.method == 'MICE' else 10)
        for draw in range(5 if self.method == 'MICE' else 1):
            rng = np.random.default_rng(self.seed + 1009 * draw)
            filled = np.where(np.isnan(z), self.fill, z)
            chain = []
            for iteration in range(rounds):
                previous = filled.copy()
                for j in self.targets:
                    keep = np.arange(z.shape[1]) != j
                    obs = np.isfinite(z[:, j])
                    xp, yp = (filled[obs][:, keep], z[obs, j])
                    item = {'j': j, 'keep': keep}
                    if j in self.binary and np.unique(yp).size < 2:
                        item['constant'] = float(yp[0])
                    elif self.method == 'RF-FCS':
                        cls = RandomForestClassifier if j in self.binary else RandomForestRegressor
                        item['model'] = cls(n_estimators=100, min_samples_leaf=self.config.get('leaf', 3), max_depth=self.config.get('depth', 12), n_jobs=1, random_state=self.seed + iteration * 31 + j).fit(xp, yp)
                    elif j in self.binary:
                        model = LogisticRegression(C=1, max_iter=500).fit(xp, yp)
                        design = np.column_stack([np.ones(len(xp)), xp])
                        prob = model.predict_proba(xp)[:, 1]
                        hessian = design.T @ (design * (prob * (1 - prob))[:, None])
                        hessian += np.diag([1e-06] + [1.0] * xp.shape[1])
                        center = np.r_[model.intercept_, model.coef_[0]]
                        item['beta'] = rng.multivariate_normal(center, np.linalg.inv(hessian))
                    else:
                        model = BayesianRidge().fit(xp, yp)
                        item['model'] = model
                    miss = ~obs
                    if miss.any():
                        filled[miss, j] = self.predict(item, filled[miss][:, keep], rng)
                    chain.append(item)
                    if miss.any():
                        self.trace.append(dict(draw=draw + 1, iteration=iteration + 1, column=j, mean=float(filled[miss, j].mean() * self.scale[j] + self.mean[j]), sd=float(filled[miss, j].std() * self.scale[j])))
                change = np.linalg.norm(filled - previous) / max(np.linalg.norm(previous), 1e-09)
                self.iteration_diagnostics.append(dict(draw=draw + 1, iteration=iteration + 1, relative_change=float(change), threshold=0.001, threshold_met=bool(change < 0.001)))
                if self.method == 'RF-FCS' and iteration >= 1 and (change < 0.001):
                    break
            self.chains.append(chain)
        return self

    def predict(self, item, xp, rng):
        j = item['j']
        if 'constant' in item:
            return np.full(len(xp), item['constant'])
        if self.method == 'RF-FCS':
            return item['model'].predict(xp)
        if j in self.binary:
            return rng.binomial(1, expit(np.column_stack([np.ones(len(xp)), xp]) @ item['beta']))
        mean, std = item['model'].predict(xp, return_std=True)
        return rng.normal(mean, std)

    def transform_draws(self, x, seed=0, trace=None):
        x = np.asarray(x, float)
        z = (x - self.mean) / self.scale
        missing = np.isnan(z)
        if self.method in METHODS[:3]:
            results = [np.where(missing, self.fill, z)]
        elif self.method == 'KNN':
            results = [self.knn.transform(z)]
        else:
            results = []
            for draw, chain in enumerate(self.chains):
                rng = np.random.default_rng(self.seed + seed * 13 + draw * 1009 + 50021)
                filled = np.where(missing, self.fill, z)
                for n, item in enumerate(chain):
                    j = item['j']
                    miss = missing[:, j]
                    if miss.any():
                        filled[miss, j] = self.predict(item, filled[miss][:, item['keep']], rng)
                        if trace is not None:
                            trace.append(dict(draw=draw + 1, iteration=n // len(self.targets) + 1, column=j, mean=float(filled[miss, j].mean() * self.scale[j] + self.mean[j]), sd=float(filled[miss, j].std() * self.scale[j])))
                results.append(filled)
        out = []
        for result in results:
            restored = result * self.scale + self.mean
            for j in self.binary:
                restored[missing[:, j], j] = (restored[missing[:, j], j] >= 0.5).astype(float)
            restored[~missing] = x[~missing]
            out.append(restored)
        return out

class LongitudinalImputer:
    """One static prediction per patient, then dynamic FCS with visible context.

Auxiliary summaries/context missing after masking get train median/mode only.
All six methods receive the same legal information. No ID coordinate is fitted.
"""

    def __init__(self, method, config=None, seed=2026):
        self.method, self.config, self.seed = (method, config or {}, seed)

    def auxiliaries(self, matrix, fit=False):
        values = matrix.to_numpy(float).copy()
        count = 2 if list(matrix)[:2] == STATIC else 3
        if fit:
            medians = np.nanmedian(values, axis=0)
            for j, col in enumerate(matrix):
                if col in ['sex_num', 'trt', 'last_visit', 'hepato_prev', 'hepato_next']:
                    medians[j] = matrix[col].mode().iloc[0]
            self.fills[count] = medians
        values[:, count:] = np.where(np.isnan(values[:, count:]), self.fills[count][count:], values[:, count:])
        return values

    def fit(self, d):
        self.fills = {}
        t = time.perf_counter()
        p = patient_matrix(d)
        self.static = FCS(self.method, binary=[0, 3, 4], targets=[0, 1], seed=self.seed, **self.config).fit(self.auxiliaries(p, True))
        static_draws = self.static.transform_draws(self.auxiliaries(p), seed=100)
        self.dynamic = []
        for k, a in enumerate(static_draws):
            filled = self.fill_static(d, p.index, a)
            v = visit_matrix(filled)
            vx = self.auxiliaries(v, fit=k == 0)
            if k == 0:
                self.dynamic = FCS(self.method, binary=[0, 3, 6, 7], targets=[0, 1, 2], seed=self.seed + 71, **self.config).fit(vx)
                break
        self.fit_seconds = time.perf_counter() - t
        return self

    @staticmethod
    def fill_static(d, ids, a):
        result = d.copy()
        for j, col in enumerate(STATIC):
            mapping = pd.Series(a[:, j], index=ids)
            result[col] = result[col].fillna(result.id.map(mapping))
        return result

    def transform_draws(self, d, seed=0, trace=None):
        p = patient_matrix(d)
        static_draws = self.static.transform_draws(self.auxiliaries(p), seed, trace)
        base = self.fill_static(d, p.index, static_draws[0])
        v = visit_matrix(base)
        vx = self.auxiliaries(v)
        if self.method == 'MICE':
            chains = self.dynamic.chains
            dynamic_draws = []
            for k, static in enumerate(static_draws):
                current = vx.copy()
                for j, col in enumerate(STATIC):
                    mapping = pd.Series(static[:, j], index=p.index)
                    current[:, 3 + j] = d[col].fillna(d.id.map(mapping)).to_numpy()
                self.dynamic.chains = [chains[k]]
                dynamic_draws.append(self.dynamic.transform_draws(current, seed + 1009 * k, trace)[0])
            self.dynamic.chains = chains
        else:
            dynamic_draws = self.dynamic.transform_draws(vx, seed, trace)
        results = []
        for a, dynamic in zip(static_draws, dynamic_draws):
            filled = self.fill_static(d, p.index, a)
            for j, col in enumerate(DYNAMIC):
                miss = d[col].isna()
                filled.loc[miss, col] = dynamic[miss.to_numpy(), j]
            for col in ['copper', 'bili', 'albumin']:
                miss = d[col].isna()
                filled.loc[miss, col] = filled.loc[miss, col].clip(lower=0)
            results.append(filled)
        return results


# ===========================================================================
# 2. CHẨN ĐOÁN MISSINGNESS ĐỂ TÁI LẬP NGUỒN CŨ
# ===========================================================================

import numpy as np

import pandas as pd

from scipy.special import expit

from scipy.stats import chi2, ttest_ind, multivariate_normal

from sklearn.linear_model import LogisticRegression

from sklearn.preprocessing import StandardScaler

def little_mcar(frame, tolerance=1e-09, max_iterations=2000):
    x = frame.to_numpy(float)
    assert not np.isnan(x).all(0).any()
    x = (x - np.nanmean(x, axis=0)) / np.nanstd(x, axis=0)
    n, p = x.shape
    seen = np.isfinite(x)
    patterns, indices = np.unique(seen, axis=0, return_inverse=True)
    groups = [np.where(indices == k)[0] for k in range(len(patterns))]
    mu = np.nanmean(x, axis=0)
    filled = np.where(seen, x, mu)
    covariance = np.cov(filled, rowvar=False, bias=True) + np.diag((~seen).mean(0))
    history = []
    for iteration in range(max_iterations):
        total = np.zeros(p)
        squares = np.zeros((p, p))
        likelihood = 0.0
        for pattern, rows in zip(patterns, groups):
            o = np.where(pattern)[0]
            m = np.where(~pattern)[0]
            block = x[rows].copy()
            observed_cov = covariance[np.ix_(o, o)]
            likelihood += np.sum(multivariate_normal.logpdf(block[:, o], mu[o], observed_cov))
            if len(m):
                coefficient = np.linalg.solve(observed_cov, covariance[np.ix_(o, m)])
                block[:, m] = mu[m] + (block[:, o] - mu[o]) @ coefficient
                conditional = covariance[np.ix_(m, m)] - covariance[np.ix_(m, o)] @ coefficient
                squares[np.ix_(m, m)] += len(rows) * conditional
            total += block.sum(0)
            squares += block.T @ block
        updated_mu = total / n
        updated_cov = squares / n - np.outer(updated_mu, updated_mu)
        updated_cov = (updated_cov + updated_cov.T) / 2
        assert np.linalg.eigvalsh(updated_cov).min() > 0
        change = max(np.max(np.abs(updated_mu - mu)), np.max(np.abs(updated_cov - covariance)))
        history.append({'iteration': iteration + 1, 'observed_log_likelihood': likelihood, 'max_parameter_change': change})
        mu, covariance = (updated_mu, updated_cov)
        if change < tolerance:
            break
    else:
        raise RuntimeError('Little EM did not converge')
    assert np.min(np.diff([r['observed_log_likelihood'] for r in history])) > -1e-06
    contributions = []
    degrees = -p
    for pattern, rows in zip(patterns, groups):
        o = np.where(pattern)[0]
        difference = x[rows][:, o].mean(0) - mu[o]
        statistic = len(rows) * (difference @ np.linalg.solve(covariance[np.ix_(o, o)], difference))
        contributions.append({'pattern_observed': ''.join(pattern.astype(int).astype(str)), 'n': len(rows), 'p_observed': len(o), 'contribution': statistic})
        degrees += len(o)
    statistic = sum((c['contribution'] for c in contributions))
    return ({'statistic': float(statistic), 'df': int(degrees), 'p_value': float(chi2.sf(statistic, degrees)), 'n_patients': n, 'n_variables': p, 'patterns': len(patterns), 'em_iterations': len(history), 'em_converged': True, 'minimum_pattern_size': min((len(g) for g in groups)), 'variables': list(frame.columns)}, pd.DataFrame(contributions), pd.DataFrame(history))

def landmarks(data):
    last = data.sort_values(['id', 'day']).groupby('id', sort=False).tail(1).copy()
    last['sex_num'] = last.sex.map({'f': 0.0, 'm': 1.0})
    last['log_copper'] = np.log(last.copper)
    last['log_bili'] = np.log(last.bili)
    return last

def diagnostics(train):
    p = landmarks(train)
    tests = []
    for missing, feature, label in [('copper', 'age', 'Tuổi theo tình trạng thiếu copper'), ('hepato', 'day', 'Ngày lần khám cuối theo tình trạng thiếu hepato tại lần cuối')]:
        a = p.loc[p[missing].isna(), feature].dropna().to_numpy()
        b = p.loc[p[missing].notna(), feature].dropna().to_numpy()
        assert len(a) >= 2 and len(b) >= 2
        test = ttest_ind(a, b, equal_var=False)
        interval = test.confidence_interval()
        tests.append({'test': label, 'missing_variable': missing, 'feature': feature, 'unit': 'one_last_visit_per_training_patient', 'n_missing_group': len(a), 'n_observed_group': len(b), 'mean_missing_group': a.mean(), 'mean_observed_group': b.mean(), 'mean_difference': a.mean() - b.mean(), 't': float(test.statistic), 'df': float(test.df), 'p_value': float(test.pvalue), 'ci95_low': float(interval.low), 'ci95_high': float(interval.high)})
    order = np.argsort([r['p_value'] for r in tests])
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(tests) - rank) * tests[k]['p_value']))
        tests[k]['p_holm'] = running
    columns = ['age', 'sex_num', 'trt', 'day', 'ascites', 'hepato', 'log_bili', 'albumin', 'log_copper']
    little, patterns, history = little_mcar(p[columns])
    continuous, cp, ch = little_mcar(p[['age', 'day', 'log_bili', 'albumin', 'log_copper']])
    little['scope'] = 'last observed visit of each training patient; mixed binary/continuous approximation'
    continuous['scope'] = 'continuous-only sensitivity; primarily tests copper missingness'
    reject = little['p_value'] < 0.05 or any((t['p_holm'] < 0.05 for t in tests))
    decision = {'alpha': 0.05, 'reject_mcar_in_landmark_diagnostics': bool(reject), 'masking_family': 'empirical_MAR_working' if reject else 'MCAR_working', 'reason': 'Little mixed test or Holm-adjusted Welch rejects' if reject else 'Neither mixed Little nor two adjusted Welch tests rejects', 'caveat': 'Failure to reject does not prove MCAR; rejection does not identify MAR versus MNAR. Landmark diagnostics do not exhaust all longitudinal mechanisms.', 'training_only': True, 'n_training_patients': len(p)}
    return (pd.DataFrame(tests), little, continuous, patterns, history, decision)


# ===========================================================================
# 3. MASKING, VALIDATION, BENCHMARK VÀ ĐÁNH GIÁ
# ===========================================================================

import os

for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(key, '1')

import sys

import json

import time

import hashlib

import platform

import itertools

from pathlib import Path

import numpy as np

import pandas as pd

import scipy

import sklearn

from scipy.stats import ks_2samp, wilcoxon

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import confusion_matrix, f1_score

from threadpoolctl import threadpool_limits

SEED = 2026

RATES = [0.1, 0.2, 0.3]

MECHANISMS = ['empirical_MAR']

MECHANISM_SEED_INDEX = {'empirical_MAR': 1}

def save(data, path):
    path = OUT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False, encoding='utf-8-sig', float_format='%.12g')

def write_json(data, path):
    path = OUT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def clean(d):
    return d.sort_values(['id', 'day']).reset_index(drop=True).copy()

class MaskPlan:
    """Propensities fit solely to real missingness in training patients.

    Bili/albumin transfer hepato's covariate-only law: a simulated MAR probe,
    not an estimated real missingness law for these fully observed biomarkers.
    """

    @staticmethod
    def features(d, static=False):
        if static:
            g = d.groupby('id', sort=False)
            f = g[['age', 'sex_num', 'trt']].first()
            f['visits'] = g.size()
            f['span_years'] = (g.day.max() - g.day.min()) / 365.25
        else:
            f = d[['age', 'sex_num', 'trt']].copy()
            f['day_years'] = d.day / 365.25
            f['visit_order'] = d.groupby('id').cumcount()
            f['last_visit'] = (d.day == d.groupby('id').day.transform('max')).astype(float)
        return f

    def __init__(self, train):
        self.models, self.coefficients = ({}, [])
        for col in ['ascites', 'copper', 'hepato']:
            static = col in STATIC
            f = self.features(train, static)
            y = (train.groupby('id', sort=False)[col].first() if static else train[col]).isna().astype(int)
            keep = np.ones(len(f), bool) if static else train.day.to_numpy() != 0
            scaler = StandardScaler().fit(f.to_numpy()[keep])
            model = LogisticRegression(C=1, max_iter=1000).fit(scaler.transform(f.to_numpy()[keep]), y.to_numpy()[keep])
            self.models[col] = (scaler, model)
            for feature, coef, mean, sd in zip(f.columns, model.coef_[0], scaler.mean_, scaler.scale_):
                self.coefficients.append(dict(variable=col, feature=feature, coefficient=coef, train_mean=mean, train_scale=sd, n_training_units=int(keep.sum()), missing_units=int(y.to_numpy()[keep].sum()), intercept=float(model.intercept_[0])))

    def mask(self, d, mechanism, rate, seed):
        assert mechanism == 'empirical_MAR', 'This protocol supports empirical MAR only'
        rng = np.random.default_rng(seed)
        hidden = d.copy()
        mask = pd.DataFrame(False, index=d.index, columns=TARGETS)
        counts = []
        for col in TARGETS:
            static = col in STATIC
            if static:
                source = d.groupby('id', sort=False).first()
                eligible = source[col].notna().to_numpy()
            else:
                source = d
                eligible = d[col].notna().to_numpy(copy=True)
                if col == 'hepato':
                    eligible &= d.day.to_numpy() != 0
            ix = np.flatnonzero(eligible)
            n = max(1, int(round(rate * len(ix))))
            weight = None
            if mechanism == 'empirical_MAR':
                scaler, model = self.models[col if static else 'hepato']
                prob = model.predict_proba(scaler.transform(self.features(d, static).to_numpy()))[:, 1]
                prob = np.clip(prob, 0.0001, 1 - 0.0001)
                weight = prob[ix] / (1 - prob[ix])
                weight /= weight.sum()
            chosen = rng.choice(ix, n, replace=False, p=weight)
            if static:
                mask[col] = d.id.isin(source.index[chosen]) & d[col].notna()
            else:
                mask.loc[chosen, col] = True
            hidden.loc[mask[col], col] = np.nan
            counts.append(dict(variable=col, masking_unit='patient' if static else 'visit', eligible_units=len(ix), masked_units=n, actual_fraction=n / len(ix), masked_cells=int(mask[col].sum()), protected_baseline=col == 'hepato'))
        return (hidden, mask, counts)

def score(truth, pred, col, sd):
    a, b = (np.asarray(truth, float), np.asarray(pred, float))
    if col in ['ascites', 'hepato']:
        tn, fp, fn, tp = confusion_matrix(a, b, labels=[0, 1]).ravel()
        both = len(np.unique(a)) == 2
        return dict(n_scored=len(a), n_positive=int(a.sum()), MCR=float(np.mean(a != b)), BalancedAccuracy=float((tp / (tp + fn) + tn / (tn + fp)) / 2) if both else np.nan, F1=float(f1_score(a, b, zero_division=0)) if both else np.nan, TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), two_classes=both)
    diff = b - a
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return dict(n_scored=len(a), RMSE=rmse, MAE=float(np.mean(np.abs(diff))), Bias=float(diff.mean()), NRMSE=rmse / sd)

def units(truth, pred, mask, col):
    if col in STATIC:
        first = ~truth.id.duplicated()
        choose = first & mask[col]
    else:
        choose = mask[col]
    return (truth.loc[choose, col].to_numpy(), pred.loc[choose, col].to_numpy(), choose)

def quality(hidden, filled):
    assert list(hidden.columns) == list(filled.columns)
    assert len(hidden) == len(filled) and filled.notna().all().all()
    for col in hidden:
        seen = hidden[col].notna()
        if col == 'sex':
            assert np.array_equal(hidden.loc[seen, col], filled.loc[seen, col])
        else:
            np.testing.assert_allclose(hidden.loc[seen, col], filled.loc[seen, col], atol=0, rtol=0)
    assert filled.groupby('id')[STATIC].nunique().max().max() == 1
    for col in ['ascites', 'hepato']:
        assert set(filled[col].unique()) <= {0.0, 1.0}
    assert (filled[['copper', 'bili', 'albumin']] >= 0).all().all()

def preservation(truth, pred, mask, col):
    t, p = (truth, pred)
    if col in STATIC:
        first = ~truth.id.duplicated()
        t, p = (truth.loc[first], pred.loc[first])
    visible = t[col].notna()
    a, b = (t.loc[visible, col].to_numpy(), p.loc[visible, col].to_numpy())
    corrs = []
    for aux in ['age', 'sex_num', 'trt'] if col in STATIC else ['age', 'sex_num', 'trt', 'day']:
        x = t.loc[visible, aux].to_numpy()
        if x.std() > 0 and a.std() > 0 and (b.std() > 0):
            corrs.append(abs(np.corrcoef(a, x)[0, 1] - np.corrcoef(b, x)[0, 1]))
    return dict(mean_difference=float(b.mean() - a.mean()), abs_mean_difference=float(abs(b.mean() - a.mean())), variance_difference=float(np.var(b, ddof=1) - np.var(a, ddof=1)), abs_variance_difference=float(abs(np.var(b, ddof=1) - np.var(a, ddof=1))), mean_abs_correlation_difference=float(np.mean(corrs)), KS_statistic=float(ks_2samp(a, b, method='asymp').statistic), preservation_n=len(a))

def temporal_score(truth, pred, mask, col, sd):
    errors, trends, levels = ([], [], [])
    for ix in truth.groupby('id', sort=False).indices.values():
        a = truth[col].to_numpy()[ix]
        b = pred[col].to_numpy()[ix]
        days = truth.day.to_numpy()[ix] / 365.25
        valid = np.isfinite(a[:-1]) & np.isfinite(a[1:]) & (np.diff(days) > 0)
        touched = mask[col].to_numpy()[ix]
        valid &= touched[:-1] | touched[1:]
        if valid.any():
            da, db = (np.diff(a)[valid] / np.diff(days)[valid], np.diff(b)[valid] / np.diff(days)[valid])
            errors.extend((db - da).tolist())
            levels.extend((np.diff(b)[valid] - np.diff(a)[valid]).tolist())
        obs = np.isfinite(a)
        if obs.sum() >= 3 and touched.any():
            trends.append(np.polyfit(days[obs], b[obs], 1)[0] - np.polyfit(days[obs], a[obs], 1)[0])
    return dict(n_edges=len(errors), slope_MAE_per_year=float(np.mean(np.abs(errors))) if errors else np.nan, slope_NMAE_per_year=float(np.mean(np.abs(errors)) / sd) if errors else np.nan, adjacent_change_MAE=float(np.mean(np.abs(levels))) if levels else np.nan, n_trend_patients=len(trends), trend_MAE_per_year=float(np.mean(np.abs(trends))) if trends else np.nan)

def choose_models(train, val, plan, sd):
    validation = []
    masks = []
    for mechanism, rate, repeat in itertools.product(MECHANISMS, RATES, range(3)):
        seed = 700000 + MECHANISM_SEED_INDEX[mechanism] * 10000 + int(rate * 100) * 100 + repeat
        hidden, mask, _ = plan.mask(val, mechanism, rate, seed)
        masks.append((mechanism, rate, repeat, seed, hidden, mask))
    candidates = {'Mean': [{}], 'Median': [{}], 'Mode': [{}], 'KNN': [dict(k=k) for k in [3, 5, 9, 15]], 'MICE': [dict(rounds=r) for r in [10, 20]], 'RF-FCS': [dict(rounds=10, depth=dep, leaf=leaf) for dep, leaf in [(8, 3), (12, 3), (None, 8)]]}
    chosen, configs = ({}, {})
    for method in METHODS:
        best = np.inf
        for config in candidates[method]:
            start = time.perf_counter()
            print('FIT', method, config, flush=True)
            model = LongitudinalImputer(method, config).fit(train)
            values = []
            for mechanism, rate, repeat, seed, hidden, mask in masks:
                draws = model.transform_draws(hidden, seed)
                per_draw = []
                for filled in draws:
                    quality(hidden, filled)
                    errors = []
                    for col in TARGETS:
                        a, b, _ = units(val, filled, mask, col)
                        s = score(a, b, col, sd[col])
                        errors.append(s['MCR'] if col in ['ascites', 'hepato'] else s['NRMSE'])
                    per_draw.append(np.mean(errors))
                values.append(np.mean(per_draw))
            result = float(np.mean(values))
            validation.append(dict(method=method, config=json.dumps(config), validation_loss=result, validation_masks=len(masks), seconds=time.perf_counter() - start, train_fit_seconds=model.fit_seconds))
            print('VALIDATED', method, config, 'loss=', round(result, 6), flush=True)
            if result < best:
                best, chosen[method], configs[method] = (result, model, config)
            save(validation, 'validation_tuning.csv')
        write_json(configs, 'selected_configs.json')
    return (chosen, configs)

def summarize(frame, metrics, group, filename):
    rows = []
    for key, part in frame.groupby(group, dropna=False, sort=False):
        row = dict(zip(group, key if isinstance(key, tuple) else (key,)))
        for metric in metrics:
            if metric not in part:
                continue
            a = part[metric].dropna().to_numpy(float)
            row.update({metric + '_mean': float(a.mean()) if len(a) else np.nan, metric + '_sd': float(a.std(ddof=1)) if len(a) > 1 else np.nan, metric + '_q025': float(np.quantile(a, 0.025)) if len(a) else np.nan, metric + '_q975': float(np.quantile(a, 0.975)) if len(a) else np.nan, metric + '_n': len(a)})
        rows.append(row)
    save(rows, filename)
    return pd.DataFrame(rows)

def run_benchmark():
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    d = clean(pd.read_csv(ROOT / 'input/EP16dat4.csv'))
    original_columns = list(d)
    assert d.shape == (1945, 10) and d.id.nunique() == 312
    assert not d.duplicated(['id', 'day']).any()
    assert d.groupby('id')[['age', 'sex', 'trt'] + STATIC].nunique().max().max() == 1
    d['sex_num'] = d.sex.map({'f': 0.0, 'm': 1.0})
    train_ids, rest = train_test_split(d.id.unique(), test_size=0.3, random_state=SEED)
    val_ids, test_ids = train_test_split(rest, test_size=0.5, random_state=SEED)
    assert [len(train_ids), len(val_ids), len(test_ids)] == [218, 47, 47]
    assert not set(train_ids) & set(test_ids) and (not set(val_ids) & set(test_ids))
    split = [dict(patient_id=int(i), split=name) for name, ids in zip(['train', 'validation', 'test'], [train_ids, val_ids, test_ids]) for i in ids]
    save(split, 'patient_split.csv')
    train, val, test = [clean(d[d.id.isin(ids)]) for ids in [train_ids, val_ids, test_ids]]
    sd = {col: float((train.groupby('id')[col].first() if col in STATIC else train[col]).std(ddof=1)) for col in TARGETS}
    save([dict(variable=col, train_SD=sd[col], unit='patient' if col in STATIC else 'visit') for col in TARGETS], 'train_normalization.csv')
    profile = []
    for col in original_columns:
        profile.append(dict(variable=col, dtype=str(d[col].dtype), missing_cells=int(d[col].isna().sum()), missing_fraction=float(d[col].isna().mean()), observed_unique=int(d[col].nunique()), patients_with_missing=int(d.loc[d[col].isna(), 'id'].nunique()), max_unique_per_patient=int(d.groupby('id')[col].nunique().max())))
    save(profile, 'missingness_summary.csv')
    save(d.groupby('id').agg(visits=('day', 'size'), first_day=('day', 'min'), last_day=('day', 'max')).reset_index(), 'visits_per_patient.csv')
    for name, part in [('all', d), ('train', train), ('validation', val), ('test', test)]:
        patterns = part[TARGETS].isna().astype(int).astype(str).agg(''.join, axis=1).value_counts()
        save(patterns.rename_axis('pattern_' + '_'.join(TARGETS)).reset_index(name='n_visits'), f'eda/missing_patterns_{name}.csv')
    missing_flags = d[['id', 'day']].copy()
    for col in TARGETS:
        missing_flags[col + '_original_missing'] = d[col].isna()
    save(missing_flags, 'original_missing_flags.csv')
    ttests, little, cont, patterns, history, decision = diagnostics(train)
    save(ttests, 'welch_t_tests.csv')
    save([little, cont], 'little_mcar_tests.csv')
    save(patterns, 'little_pattern_contributions.csv')
    save(history, 'little_em_history.csv')
    decision['evaluation_design'] = 'Empirical MAR only at 10/20/30%, as explicitly requested in the revision. MCAR tests are diagnostics, not masking scenarios.'
    write_json(decision, 'mechanism_interpretation.json')
    plan = MaskPlan(train)
    save(plan.coefficients, 'empirical_MAR_coefficients.csv')
    print('DATA', len(d), 'missing', int(d[original_columns].isna().sum().sum()), 'Little_p', little['p_value'], flush=True)
    chosen, configs = choose_models(train, val, plan, sd)
    write_json(configs, 'selected_configs_LOCKED_before_test.json')
    convergence = []
    for method in ['MICE', 'RF-FCS']:
        for component in ['static', 'dynamic']:
            fitted = getattr(chosen[method], component)
            for item in fitted.iteration_diagnostics:
                convergence.append(dict(method=method, component=component, **item))
    save(convergence, 'iteration_diagnostics.csv')
    metrics, stats, temporal, timing, audit, masking, manifest, traces = ([], [], [], [], [], [], [], [])
    for method, model in chosen.items():
        timing.append(dict(method=method, stage='train_fit_selected', seconds=model.fit_seconds))
        if method in ['MICE', 'RF-FCS']:
            for component, fitted in [('static', model.static), ('dynamic', model.dynamic)]:
                for row in fitted.trace:
                    traces.append(dict(method=method, component=component, stage='train', scenario='', **row))
    prediction_path = OUT / 'masked_predictions.csv'
    if prediction_path.exists():
        raise RuntimeError('Existing test outputs found: use a new result directory for a new run.')
    predicted_header = True
    for mechanism, rate, repeat in itertools.product(MECHANISMS, RATES, range(30)):
        seed = SEED + 1000000 + MECHANISM_SEED_INDEX[mechanism] * 100000 + int(rate * 100) * 1000 + repeat
        scenario = f'{mechanism}_{int(rate * 100):02d}_r{repeat + 1:02d}'
        meta = dict(mechanism=mechanism, missing_rate=rate, repeat=repeat + 1)
        hidden, mask, counts = plan.mask(test, mechanism, rate, seed)
        masking.extend((dict(**meta, **row) for row in counts))
        ma = test[['id', 'day']].copy()
        ma['row_index'] = np.arange(len(test))
        for col in TARGETS:
            ma[col + '_mask'] = mask[col]
        save(ma, f'masks/{scenario}.csv')
        save(hidden[original_columns], f'masked_test/{scenario}.csv.gz')
        truths = []
        for col in TARGETS:
            ix = np.flatnonzero(mask[col])
            truths.extend((dict(row_index=int(i), patient_id=int(test.id.iloc[i]), day=int(test.day.iloc[i]), variable=col, true_value=float(test[col].iloc[i])) for i in ix))
        save(truths, f'ground_truth/{scenario}.csv.gz')
        manifest.append(dict(**meta, scenario=scenario, seed=seed, mask_sha256=hashlib.sha256(mask.to_numpy().tobytes()).hexdigest()))
        for method in METHODS:
            start = time.perf_counter()
            trace = [] if method == 'MICE' and repeat == 0 and (rate == 0.3) else None
            draws = chosen[method].transform_draws(hidden, seed, trace)
            seconds = time.perf_counter() - start
            timing.append(dict(**meta, method=method, stage='test_transform', seconds=seconds, draws=len(draws)))
            if trace:
                traces.extend((dict(method=method, component='static_then_dynamic', stage='test', scenario=scenario, **row) for row in trace))
            predictions = []
            for draw, filled in enumerate(draws, 1):
                quality(hidden, filled)
                filename = f'imputed_data/test/{scenario}/{method}_draw{draw}.csv.gz'
                save(filled[original_columns], filename)
                audit.append(dict(**meta, method=method, draw=draw, file=filename, rows=len(filled), remaining_missing=0, observed_changed=0, static_conflicts=0, binary_invalid=0))
                for col in TARGETS:
                    a, b, choose = units(test, filled, mask, col)
                    base = dict(**meta, method=method, draw=draw, variable=col)
                    metrics.append(dict(**base, **score(a, b, col, sd[col])))
                    stats.append(dict(**base, **preservation(test, filled, mask, col)))
                    ix = np.flatnonzero(choose)
                    predictions.extend((dict(**base, patient_id=int(test.id.iloc[i]), day=int(test.day.iloc[i]), row_index=int(i), true_value=float(test[col].iloc[i]), imputed_value=float(filled[col].iloc[i]), scoring_unit='patient' if col in STATIC else 'visit') for i in ix))
                    if col in DYNAMIC:
                        temporal.append(dict(**base, **temporal_score(test, filled, mask, col, sd[col])))
            pd.DataFrame(predictions).to_csv(prediction_path, mode='w' if predicted_header else 'a', header=predicted_header, index=False, encoding='utf-8-sig' if predicted_header else 'utf-8', float_format='%.12g')
            predicted_header = False
        save(masking, 'masking_summary.csv')
        save(manifest, 'mask_manifest.csv')
        save(timing, 'runtime_detail.csv')
        print('TEST', scenario, 'completed', len(manifest), '/90', flush=True)
    save(metrics, 'metrics_per_draw.csv')
    save(stats, 'statistical_preservation_per_draw.csv')
    save(temporal, 'temporal_metrics_per_draw.csv')
    save(traces, 'convergence_trace.csv')
    group = ['mechanism', 'missing_rate', 'repeat', 'method', 'variable']
    numeric = ['RMSE', 'MAE', 'Bias', 'NRMSE', 'MCR', 'BalancedAccuracy', 'F1', 'n_scored', 'n_positive', 'TN', 'FP', 'FN', 'TP']
    frame = pd.DataFrame(metrics)
    avg = frame.groupby(group, as_index=False)[[c for c in numeric if c in frame]].mean()
    save(avg[avg.variable.isin(['copper', 'bili', 'albumin'])].dropna(axis=1, how='all'), 'imputation_metrics_continuous.csv')
    save(avg[avg.variable.isin(['ascites', 'hepato'])].dropna(axis=1, how='all'), 'imputation_metrics_binary.csv')
    summary = summarize(avg, numeric[:9], ['mechanism', 'missing_rate', 'method', 'variable'], 'model_comparison.csv')
    st = pd.DataFrame(stats)
    statcols = [c for c in st if c not in group + ['draw']]
    st = st.groupby(group, as_index=False)[statcols].mean()
    save(st, 'statistical_preservation.csv')
    summarize(st, statcols, ['mechanism', 'missing_rate', 'method', 'variable'], 'statistical_preservation_summary.csv')
    te = pd.DataFrame(temporal)
    tecols = [c for c in te if c not in group + ['draw']]
    te = te.groupby(group, as_index=False)[tecols].mean()
    save(te, 'temporal_metrics.csv')
    summarize(te, tecols, ['mechanism', 'missing_rate', 'method', 'variable'], 'temporal_summary.csv')
    summarize(pd.DataFrame(timing).query("stage == 'test_transform'"), ['seconds'], ['mechanism', 'missing_rate', 'method'], 'runtime_summary.csv')
    pairs = []
    for (mech, rate, col), part in avg.groupby(['mechanism', 'missing_rate', 'variable']):
        metric = 'MCR' if col in ['ascites', 'hepato'] else 'NRMSE'
        pivot = part.pivot(index='repeat', columns='method', values=metric)
        for left, right in itertools.combinations(METHODS, 2):
            diff = pivot[left] - pivot[right]
            pairs.append(dict(mechanism=mech, missing_rate=rate, variable=col, metric=metric, left=left, right=right, n_paired=len(diff), mean_difference=diff.mean(), sd_difference=diff.std(), q025=diff.quantile(0.025), q975=diff.quantile(0.975), fraction_left_better=(diff < 0).mean()))
    save(pairs, 'paired_model_comparison.csv')
    for method, model in chosen.items():
        for draw, filled in enumerate(model.transform_draws(d, seed=9000000), 1):
            quality(d, filled)
            filename = f'imputed_data/real_missing/{method}_draw{draw}.csv'
            save(filled[original_columns], filename)
            audit.append(dict(method=method, draw=draw, stage='real_missing', file=filename, rows=len(d), remaining_missing=0, observed_changed=0, static_conflicts=0, binary_invalid=0))
    save(audit, 'quality_control.csv')
    metadata = dict(mice_continuous='BayesianRidge Gaussian posterior predictive', mice_binary='Logistic Laplace posterior + Bernoulli', pmm=False, status='complete', seed=SEED, rows=len(d), patients=int(d.id.nunique()), original_missing_cells=int(d[original_columns].isna().sum().sum()), split_patients=dict(train=len(train_ids), validation=len(val_ids), test=len(test_ids)), split_visits=dict(train=len(train), validation=len(val), test=len(test)), revision='MICE BayesianRidge Gaussian posterior predictive; validation retuned on 9 MAR masks', validation_masks=9, mask_seed_policy='Retain prior empirical MAR seeds via explicit mechanism index 1', mechanisms=MECHANISMS, rates=RATES, repeats=30, test_masks=len(manifest), method_evaluations=len(manifest) * len(METHODS), test_completed_datasets=len([r for r in audit if r.get('stage') != 'real_missing']), real_completed_datasets=10, input_sha256=hashlib.sha256((ROOT / 'input/EP16dat4.csv').read_bytes()).hexdigest(), python=sys.version, platform=platform.platform(), packages=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__), elapsed_seconds=time.perf_counter() - started, protocol='Inductive train-only fit. Visible past/future visits allowed for retrospective context. Fixed train/validation/test. No test refit.', score_aggregation='For MICE: compute each score per draw, then average five scores per mask; never concatenate draws. Across masks: mean, SD, empirical quantiles, not population confidence intervals.', static_dynamic_coupling='Dynamic models fit once using static chain-1 training fill; each test MI draw receives its corresponding static draw.', optional_downstream='Not run; optional per WORKFLOW COMPARISON step 07D. Direct recovery and statistical/temporal preservation are primary.', rdata='Input CSV used; binary RData not independently read in this environment.')
    write_json(metadata, 'metadata.json')
    print('COMPLETE', round(metadata['elapsed_seconds'], 1), 'seconds', flush=True)


# ===========================================================================
# 4. KIỂM TRA ĐỘC LẬP TỪ CÁC TỆP KẾT QUẢ
# ===========================================================================

import json

import hashlib

from pathlib import Path

import numpy as np

import pandas as pd

def audit_results():
    d = clean(pd.read_csv(ROOT / 'input/EP16dat4.csv'))
    rawcols = list(d)
    d['sex_num'] = d.sex.map({'f': 0.0, 'm': 1.0})
    split = pd.read_csv(OUT / 'patient_split.csv')
    assert split.patient_id.nunique() == 312 and len(split) == 312
    assert split.groupby('split').size().to_dict() == dict(test=47, train=218, validation=47)
    train = clean(d[d.id.isin(split.query("split == 'train'").patient_id)])
    test = clean(d[d.id.isin(split.query("split == 'test'").patient_id)])
    plan = MaskPlan(train)
    manifest = pd.read_csv(OUT / 'mask_manifest.csv')
    assert len(manifest) == 90 and manifest.scenario.nunique() == 90
    assert set(manifest.mechanism) == {'empirical_MAR'}
    assert manifest.groupby(['mechanism', 'missing_rate']).size().eq(30).all()
    pred = pd.read_csv(OUT / 'masked_predictions.csv')
    metrics = pd.read_csv(OUT / 'metrics_per_draw.csv')
    assert len(metrics) == 90 * 10 * 5
    metric_lookup = metrics.set_index(['mechanism', 'missing_rate', 'repeat', 'method', 'draw', 'variable'])
    checks = []
    audit = pd.read_csv(OUT / 'quality_control.csv')
    assert len(audit) == 910
    for item_number, (_, item) in enumerate(manifest.iterrows(), 1):
        hidden, mask, _ = plan.mask(test, item.mechanism, item.missing_rate, int(item.seed))
        assert hashlib.sha256(mask.to_numpy().tobytes()).hexdigest() == item.mask_sha256
        ma = pd.read_csv(OUT / 'masks' / (item.scenario + '.csv'))
        np.testing.assert_array_equal(ma[[c + '_mask' for c in TARGETS]], mask)
        stored = pd.read_csv(OUT / 'masked_test' / (item.scenario + '.csv.gz'))
        pd.testing.assert_frame_equal(stored, hidden[rawcols], check_dtype=False, atol=1e-08, rtol=1e-09)
        assert not mask.loc[test.day.eq(0), 'hepato'].any()
        assert not (mask & test[TARGETS].isna()).any().any()
        for col in STATIC:
            assert mask.groupby(test.id)[col].nunique().max() == 1
        truth = pd.read_csv(OUT / 'ground_truth' / (item.scenario + '.csv.gz'))
        assert len(truth) == mask.to_numpy().sum()
        for col, group in truth.groupby('variable'):
            ix = group.row_index.to_numpy(int)
            np.testing.assert_allclose(group.true_value, test[col].to_numpy()[ix], rtol=1e-09)
        rows = audit[audit.mechanism.eq(item.mechanism) & audit.missing_rate.eq(item.missing_rate) & audit.repeat.eq(item['repeat'])]
        assert rows.groupby('method').size().to_dict() == {m: 5 if m == 'MICE' else 1 for m in METHODS}
        scored = pred[pred.mechanism.eq(item.mechanism) & pred.missing_rate.eq(item.missing_rate) & pred.repeat.eq(item['repeat'])]
        for _, row in rows.iterrows():
            f = pd.read_csv(OUT / row.file)
            f['sex_num'] = f.sex.map({'f': 0.0, 'm': 1.0})
            for col in rawcols:
                seen = hidden[col].notna()
                if col == 'sex':
                    assert np.array_equal(f.loc[seen, col], hidden.loc[seen, col])
                else:
                    np.testing.assert_allclose(f.loc[seen, col], hidden.loc[seen, col], rtol=1e-09, atol=1e-08)
            assert f.notna().all().all()
            assert f.groupby('id')[STATIC].nunique().max().max() == 1
            assert set(f.ascites.unique()) <= {0, 1} and set(f.hepato.unique()) <= {0, 1}
            for col in TARGETS:
                cells = scored[scored.method.eq(row.method) & scored.draw.eq(row.draw) & scored.variable.eq(col)]
                expected = mask[col] & (~test.id.duplicated() if col in STATIC else True)
                np.testing.assert_array_equal(cells.row_index, np.flatnonzero(expected))
                np.testing.assert_allclose(cells.true_value, test.loc[expected, col], rtol=1e-09)
                np.testing.assert_allclose(cells.imputed_value, f.loc[expected, col], rtol=1e-09)
                measure = metric_lookup.loc[item.mechanism, item.missing_rate, item['repeat'], row.method, row.draw, col]
                diff = cells.imputed_value.to_numpy() - cells.true_value.to_numpy()
                if col in ['ascites', 'hepato']:
                    np.testing.assert_allclose(measure.MCR, np.mean(diff != 0), atol=1e-10)
                else:
                    np.testing.assert_allclose(measure.RMSE, np.sqrt(np.mean(diff ** 2)), rtol=1e-08)
        checks.append(dict(scenario=item.scenario, datasets_checked=len(rows), mask_reproducible=True, truth_separate_and_correct=True, static_whole_patient=True, shared_scored_cells=True, metrics_recomputed=True))
        if item_number % 15 == 0:
            print('AUDIT', item_number, '/90 masks', flush=True)
    real = audit[audit.stage.eq('real_missing')]
    assert len(real) == 10
    for _, row in real.iterrows():
        f = pd.read_csv(OUT / row.file)
        assert list(f) == rawcols and f.shape == (1945, 10)
        assert f.notna().all().all()
        assert f.groupby('id')[STATIC].nunique().max().max() == 1
        assert set(f.ascites.unique()) <= {0, 1} and set(f.hepato.unique()) <= {0, 1}
        for col in rawcols:
            seen = d[col].notna()
            if col == 'sex':
                assert np.array_equal(d.loc[seen, col], f.loc[seen, col])
            else:
                np.testing.assert_allclose(d.loc[seen, col], f.loc[seen, col], rtol=1e-09, atol=1e-08)
    expected_hash = (ROOT / 'input/EP16dat4.sha256').read_text(encoding='utf-8').strip()
    assert hashlib.sha256((ROOT / 'input/EP16dat4.csv').read_bytes()).hexdigest() == expected_hash
    pd.DataFrame(checks).to_csv(OUT / 'independent_validation.csv', index=False, encoding='utf-8-sig')
    result = dict(status='PASS', masks_checked=90, test_datasets_checked=900, real_datasets_checked=10, metrics_per_draw_checked=4500, masked_prediction_rows_checked=len(pred), input_unchanged=True, patient_split_disjoint=True, masks_reproducible=True, all_saved_values_checked=True, binary_and_static_constraints=True)
    (OUT / 'validation_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


# ===========================================================================
# 5. LISTWISE VÀ PAIRWISE DELETION
# ===========================================================================

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

def listwise_delete(values):
    """One case is axis 0; require every remaining coordinate to be observed."""
    values = np.asarray(values)
    if values.ndim < 2 or not len(values):
        raise ValueError('Expected nonempty cases x variables (or cases x hours x variables)')
    keep = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    return (values[keep], keep)

def pairwise_delete(values, names):
    """Each Pearson coefficient uses only rows observed for that specific pair."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not len(values) or values.shape[1] != len(names) or (len(names) < 2):
        raise ValueError('Expected nonempty rows x at least two named features')
    observed = np.isfinite(values)
    counts = observed.astype(np.int64).T @ observed.astype(np.int64)
    clean = np.where(observed, values, np.nan)
    corr = pd.DataFrame(clean, columns=names).corr(min_periods=2)
    i, j = np.triu_indices(len(names), 1)
    pairs = pd.DataFrame({'feature_i': np.asarray(names)[i], 'feature_j': np.asarray(names)[j], 'total_cases': len(values), 'retained_cases': counts[i, j], 'excluded_cases': len(values) - counts[i, j], 'excluded_pct': 100 * (1 - counts[i, j] / len(values)), 'pearson_r': corr.to_numpy()[i, j]})
    return (pd.DataFrame(counts, index=names, columns=names), corr, pairs)


# ===========================================================================
# 6. PHÂN TÍCH DELETION TRÊN CÙNG DỮ LIỆU VÀ MẶT NẠ
# ===========================================================================

import json

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

def analyze_frame(frame, output, scenario, split):
    """Ba đơn vị: lần khám, toàn bệnh nhân, trung bình quan sát mỗi bệnh nhân."""
    output = Path(output) / scenario / split
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    levels = {'visit': frame.set_index(['id', 'day'])[TARGETS], 'patient_mean': frame.groupby('id', sort=False)[TARGETS].mean()}
    for level, table in levels.items():
        values = table.to_numpy(float)
        kept, keep = listwise_delete(values)
        retained = table.loc[keep].reset_index()
        retained.to_csv(output / f'{level}_listwise.csv', index=False)
        counts, corr, pairs = pairwise_delete(values, TARGETS)
        counts.to_csv(output / f'{level}_pair_counts.csv')
        corr.to_csv(output / f'{level}_pair_correlations.csv')
        pairs.to_csv(output / f'{level}_pairs.csv', index=False)
        total_observed = int(np.isfinite(values).sum())
        rows.append(dict(scenario=scenario, split=split, level=level, total_cases=len(table), retained_cases=int(keep.sum()), excluded_cases=int((~keep).sum()), excluded_pct=float(100 * (~keep).mean()), observed_cells_before=total_observed, observed_cells_retained=int(np.isfinite(kept).sum())))
    complete_visit = frame[TARGETS].notna().all(axis=1)
    complete_patient = complete_visit.groupby(frame.id, sort=False).all()
    ids = complete_patient.index[complete_patient]
    frame.loc[frame.id.isin(ids)].to_csv(output / 'patient_all_visits_listwise.csv', index=False)
    pd.DataFrame({'id': complete_patient.index, 'retained': complete_patient.values}).to_csv(output / 'patient_retained_flags.csv', index=False)
    rows.append(dict(scenario=scenario, split=split, level='patient_all_visits', total_cases=len(complete_patient), retained_cases=int(complete_patient.sum()), excluded_cases=int((~complete_patient).sum()), excluded_pct=float(100 * (~complete_patient).mean()), observed_cells_before=int(frame[TARGETS].notna().sum().sum()), observed_cells_retained=int(frame.loc[frame.id.isin(ids), TARGETS].notna().sum().sum())))
    return rows

def run_deletion(results=None):
    results = Path(results) if results else ROOT / 'results'
    d, parts, _, _ = preprocess(source=ROOT / 'input/EP16dat4.csv', output=results / 'preprocessing')
    destination = results / 'deletion'
    rows = []
    for split, part in {'all': d, **parts}.items():
        rows.extend(analyze_frame(part, destination, 'natural', split))
    for file in sorted((results / 'masked_test').glob('*.csv.gz')):
        hidden = pd.read_csv(file)
        rows.extend(analyze_frame(hidden, destination, file.name.removesuffix('.csv.gz'), 'test'))
    summary = pd.DataFrame(rows)
    summary.to_csv(destination / 'listwise_summary.csv', index=False)
    pair_rows = []
    for file in sorted(destination.glob('*/*/*_pairs.csv')):
        pairs = pd.read_csv(file)
        pair_rows.append(dict(scenario=file.parent.parent.name, split=file.parent.name, level=file.name.removesuffix('_pairs.csv'), unique_pairs=len(pairs), retained_min=int(pairs.retained_cases.min()), retained_median=float(pairs.retained_cases.median()), retained_max=int(pairs.retained_cases.max()), undefined_correlations=int(pairs.pearson_r.isna().sum())))
    pd.DataFrame(pair_rows).to_csv(destination / 'pairwise_summary.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    natural = summary[summary.scenario.eq('natural')]
    natural.pivot(index='split', columns='level', values='excluded_pct').plot.bar(ax=axes[0], rot=0)
    axes[0].set(ylabel='Cases excluded (%)', title='Listwise deletion', ylim=(0, 105))
    counts = pd.read_csv(destination / 'natural/all/visit_pair_counts.csv', index_col=0)
    im = axes[1].imshow(counts, cmap='Blues')
    axes[1].set(xticks=range(5), xticklabels=TARGETS, yticks=range(5), yticklabels=TARGETS, title='Pairwise: number of available visits')
    axes[1].tick_params(axis='x', rotation=45)
    for i in range(5):
        for j in range(5):
            axes[1].text(j, i, str(counts.iloc[i, j]), ha='center', va='center', fontsize=8, color='white' if counts.iloc[i, j] > counts.to_numpy().max() * 0.65 else 'black')
    fig.colorbar(im, ax=axes[1])
    fig.tight_layout()
    fig.savefig(destination / 'figure_4_1_listwise_and_pairwise_deletion.png', dpi=170)
    plt.close(fig)
    natural.to_csv(destination / 'natural_summary.csv', index=False)
    text = '# Kết quả deletion — EP16dat4\n\n'
    text += 'Listwise yêu cầu đủ năm biến ascites, copper, hepato, bili, albumin. Các biến phụ trợ đầy đủ nên thêm chúng không đổi số hàng giữ lại.\n\n'
    text += 'Toàn bộ dữ liệu gốc:\n\n'
    for r in natural[natural.split.eq('all')].itertuples():
        text += f'- {r.level}: giữ {r.retained_cases}/{r.total_cases}, loại {r.excluded_pct:.2f}%.\n'
    text += '\nPairwise tính riêng từng cặp Pearson; xem visit_pairs.csv và patient_mean_pairs.csv. '
    text += 'Mỗi cặp có cỡ mẫu riêng. Pairwise không tạo một bảng đầy đủ và ma trận tương quan không nhất thiết bán xác định dương. '
    text += 'Patient_mean lấy trung bình phần quan sát; với nhị phân, đó là tỷ lệ quan sát dương. '
    text += 'Hai mức bệnh nhân là hai phân tích khác nhau. Các lần khám cùng bệnh nhân có phụ thuộc; không diễn giải p-value độc lập từ Pearson.\n\n'
    text += 'Deletion không dự đoán ô thiếu: RMSE/NRMSE/MCR tại ô che là không áp dụng, không ghi bằng 0. '
    text += 'Bảng summary có thêm kết quả trên 90 mặt nạ test dùng chung với imputation khi đã chạy benchmark.\n'
    (destination / 'deletion_summary.md').write_text(text, encoding='utf-8')
    print(natural[natural.split.eq('all')].to_string(index=False))
    return summary


# ===========================================================================
# 7. FIGURE TỪ BẢNG KẾT QUẢ: 01–07
# ===========================================================================

import base64

import hashlib

import html

import json

import textwrap

import zipfile

from pathlib import Path

from xml.sax.saxutils import escape

import numpy as np

import pandas as pd

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from matplotlib.backends.backend_pdf import PdfPages

COLORS = dict(zip(METHODS, ['#64748b', '#c084fc', '#eab308', '#0891b2', '#2563eb', '#ef4444']))

def fmt(x):
    if pd.isna(x):
        return '—'
    if isinstance(x, (int, np.integer)):
        return str(x)
    if isinstance(x, (float, np.floating)):
        return f'{x:.4g}'
    return str(x)

def mdtable(frame):
    cols = list(frame)
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---'] * len(cols)) + ' |'] + ['| ' + ' | '.join((fmt(v) for v in row)) + ' |' for row in frame.itertuples(index=False, name=None)])

def xlsx(tables, path):
    """Minimal standards-compliant .xlsx with readable widths and frozen header."""
    ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rel = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    names = list(tables)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        overrides = ''.join((f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1, len(names) + 1)))
        z.writestr('[Content_Types].xml', '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>' + overrides + '</Types>')
        z.writestr('_rels/.rels', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="' + rel + '/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr('xl/workbook.xml', '<workbook xmlns="' + ns + '" xmlns:r="' + rel + '"><sheets>' + ''.join((f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i, name in enumerate(names, 1))) + '</sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + ''.join((f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(names) + 1))) + '</Relationships>')

        def coord(n):
            result = ''
            while n:
                n, r = divmod(n - 1, 26)
                result = chr(65 + r) + result
            return result
        for i, (name, frame) in enumerate(tables.items(), 1):
            rows = []
            for ri, row in enumerate([list(frame)] + [list(r) for r in frame.itertuples(index=False, name=None)], 1):
                cells = []
                for ci, v in enumerate(row, 1):
                    address = f'{coord(ci)}{ri}'
                    if pd.isna(v):
                        cells.append(f'<c r="{address}"/>')
                    elif isinstance(v, (int, float, np.number)) and (not isinstance(v, (bool, np.bool_))):
                        cells.append(f'<c r="{address}"><v>{v}</v></c>')
                    else:
                        cells.append(f'<c r="{address}" t="inlineStr"><is><t>{escape(str(v))}</t></is></c>')
                rows.append(f'<row r="{ri}">' + ''.join(cells) + '</row>')
            z.writestr(f'xl/worksheets/sheet{i}.xml', '<worksheet xmlns="' + ns + '"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" state="frozen"/></sheetView></sheetViews><cols><col min="1" max="' + str(len(frame.columns)) + '" width="19" customWidth="1"/></cols><sheetData>' + ''.join(rows) + '</sheetData><autoFilter ref="A1:' + coord(len(frame.columns)) + str(len(frame) + 1) + '"/></worksheet>')

def plot_core_figures():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.grid': True, 'grid.alpha': 0.15})
    metadata = json.loads((OUT / 'metadata.json').read_text(encoding='utf-8'))
    validation_path = OUT / 'validation_summary.json'
    validation = json.loads(validation_path.read_text(encoding='utf-8')) if validation_path.exists() else {'status': 'pending independent audit'}
    d = pd.read_csv(ROOT / 'input/EP16dat4.csv')
    profile = pd.read_csv(OUT / 'missingness_summary.csv')
    comp = pd.read_csv(OUT / 'model_comparison.csv')
    continuous = pd.read_csv(OUT / 'imputation_metrics_continuous.csv')
    binary = pd.read_csv(OUT / 'imputation_metrics_binary.csv')
    runtime = pd.read_csv(OUT / 'runtime_summary.csv')
    ttests = pd.read_csv(OUT / 'welch_t_tests.csv')
    little = pd.read_csv(OUT / 'little_mcar_tests.csv')
    configs = json.loads((OUT / 'selected_configs.json').read_text(encoding='utf-8'))
    masking = pd.read_csv(OUT / 'masking_summary.csv')
    trace = pd.read_csv(OUT / 'convergence_trace.csv')
    temporal = pd.read_csv(OUT / 'temporal_summary.csv')
    figure_files = []

    def finish(fig, filename, title):
        fig.suptitle(title, fontsize=14, weight='bold')
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        path = FIG / filename
        fig.savefig(path, dpi=170, bbox_inches='tight')
        figure_files.append((title, path))
        plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ax[0, 0].bar(profile.variable, profile.missing_fraction * 100, color='#2563eb')
    ax[0, 0].tick_params(axis='x', rotation=45)
    ax[0, 0].set(title='Natural missingness by variable', ylabel='Missing cells (%)')
    ax[0, 1].imshow(d.isna().to_numpy(), aspect='auto', interpolation='nearest', cmap='Blues')
    ax[0, 1].set(xticks=range(10), xticklabels=list(d), title='Natural missingness map', ylabel='Visits (sorted by patient ID and day)')
    ax[0, 1].tick_params(axis='x', rotation=45)
    ax[1, 0].hist(d.groupby('id').size(), bins=np.arange(0.5, 17.5), color='#0891b2', edgecolor='white')
    ax[1, 0].set(title='Visits per patient', xlabel='Number of visits', ylabel='Number of patients')
    bars = []
    for col in ['ascites', 'hepato']:
        series = d.groupby('id')[col].first() if col == 'ascites' else d[col]
        bars.append([int(series.eq(0).sum()), int(series.eq(1).sum())])
    ax[1, 1].bar(np.arange(2) - 0.18, np.array(bars)[:, 0], width=0.36, label='Class 0', color='#60a5fa')
    ax[1, 1].bar(np.arange(2) + 0.18, np.array(bars)[:, 1], width=0.36, label='Class 1', color='#f97316')
    ax[1, 1].set(xticks=[0, 1], xticklabels=['ascites (patient level)', 'hepato (visit level)'], title='Observed class distribution')
    ax[1, 1].legend()
    finish(fig, 'figure_3_2_exploratory_data_analysis.png', 'Original data: 1,945 visits, 312 patients, 876 missing cells')
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, col in zip(ax, ['copper', 'bili', 'albumin']):
        values = d.groupby('id')[col].first().dropna() if col == 'copper' else d[col].dropna()
        a.hist(values, bins=30, color='#0891b2', edgecolor='white')
        a.set(title=col, xlabel='Observed value', ylabel='Number of observations')
    finish(fig, 'supplementary_continuous_distributions.png', 'Continuous variable distributions (one copper value per patient)')
    fig, ax = plt.subplots(1, 3, figsize=(14, 5), sharex=True, squeeze=False)
    for row, mech in enumerate(['empirical_MAR']):
        for a, col in zip(ax[row], ['copper', 'bili', 'albumin']):
            for method in METHODS:
                p = comp[(comp.mechanism == mech) & (comp.variable == col) & (comp.method == method)].sort_values('missing_rate')
                a.errorbar(p.missing_rate * 100, p.NRMSE_mean, yerr=p.NRMSE_sd, marker='o', capsize=2, label=method, color=COLORS[method])
            a.set_xticks([10, 20, 30])
            a.set(title=f'{mech} . {col}', xlabel='Masking rate (%)', ylabel='NRMSE (mean ± SD)')
    ax[0, 0].legend(fontsize=12, ncol=2)
    finish(fig, 'figure_4_2_continuous_recovery_nrmse.png', 'Recovery error across 30 shared masks and six methods')
    fig, ax = plt.subplots(3, 2, figsize=(12, 11), sharex=True)
    for row, metric in enumerate(['MCR', 'BalancedAccuracy', 'F1']):
        for a, col in zip(ax[row], ['ascites', 'hepato']):
            for method in METHODS:
                for mech, style in [('empirical_MAR', '-')]:
                    p = comp[(comp.mechanism == mech) & (comp.variable == col) & (comp.method == method)].sort_values('missing_rate')
                    a.plot(p.missing_rate * 100, p[metric + '_mean'], style, marker='o', label=method if mech == 'empirical_MAR' else None, color=COLORS[method])
            a.set(title=f'{col} . {metric}', xlabel='Masking rate (%)', ylabel=metric)
    ax[0, 0].legend(fontsize=12, ncol=2)
    finish(fig, 'figure_4_6_binary_recovery_metrics.png', 'Empirical MAR: MCR, balanced accuracy, and F1 (BA and F1 exclude single-class masks)')
    fig, ax = plt.subplots(1, 3, figsize=(14, 5))
    for a, col in zip(ax, ['copper', 'bili', 'albumin']):
        p = continuous[(continuous.mechanism == 'empirical_MAR') & (continuous.missing_rate == 0.3) & (continuous.variable == col)]
        values = [p.loc[p.method == m, 'NRMSE'].to_numpy() for m in METHODS]
        bp = a.boxplot(values, tick_labels=METHODS, patch_artist=True)
        for box, m in zip(bp['boxes'], METHODS):
            box.set_facecolor(COLORS[m])
            box.set_alpha(0.6)
        a.tick_params(axis='x', rotation=45)
        a.set(title=col, ylabel='NRMSE across 30 masks')
    finish(fig, 'supplementary_nrmse_at_30_percent.png', 'Empirical MAR at 30%: test error distributions')
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for method in METHODS:
        p = runtime[(runtime.mechanism == 'empirical_MAR') & (runtime.method == method)].sort_values('missing_rate')
        ax[0].plot(p.missing_rate * 100, p.seconds_mean, marker='o', label=method, color=COLORS[method])
    ax[0].set(yscale='log', xlabel='Masking rate (%)', ylabel='Seconds per mask (log scale)', title='Transform time (all five MICE imputations included)')
    ax[0].legend(fontsize=12, ncol=2)
    p = temporal[(temporal.mechanism == 'empirical_MAR') & (temporal.missing_rate == 0.3) & (temporal.variable == 'albumin')].set_index('method').reindex(METHODS)
    ax[1].bar(METHODS, p.slope_NMAE_per_year_mean, color=[COLORS[m] for m in METHODS])
    ax[1].tick_params(axis='x', rotation=45)
    ax[1].set(ylabel='Annual slope MAE / training SD', title='Albumin slope preservation at 30% masking')
    finish(fig, 'supplementary_runtime_and_temporal_preservation.png', 'Runtime and temporal preservation')
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, (component, column, label) in zip(ax, [('static', 0, 'ascites'), ('static', 1, 'copper'), ('dynamic', 0, 'hepato')]):
        p = trace[(trace.method == 'MICE') & (trace.stage == 'train') & (trace.component == component) & (trace.column == column)]
        for draw, g in p.groupby('draw'):
            a.plot(g.iteration, g['mean'], label=f'Chain {int(draw)}')
        a.set(title=label, xlabel='Iteration', ylabel='Mean imputed value in the training set')
    ax[0].legend(fontsize=12)
    finish(fig, 'figure_4_8_mice_training_chain_traces.png', 'MICE: exploratory trace plots for five chains')


# ===========================================================================
# 8. FIGURE BỔ SUNG VÀ BẢY FIGURE TRONG PDF 51 TRANG
# ===========================================================================

import json

import re

import textwrap

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

def make_figures(results=None):
    r = Path(results) if results else ROOT / 'results'
    f = r / 'figures'
    f.mkdir(parents=True, exist_ok=True)
    
    plot_core_figures()

    def save(name):
        plt.gcf().savefig(f / name, dpi=180, bbox_inches='tight')
        plt.close()

    def source_image(text, name, title):
        lines = [line for raw in text.splitlines() for line in textwrap.wrap(raw, 96, replace_whitespace=False, drop_whitespace=False) or ['']]
        fig, ax = plt.subplots(figsize=(12, max(2, len(lines) * 0.23 + 0.9)))
        fig.patch.set_facecolor('#f2f5f8')
        ax.set_axis_off()
        ax.text(0, 1, title, transform=ax.transAxes, fontsize=13, weight='bold', va='top')
        ax.text(0, 0.87, '\n'.join(lines), transform=ax.transAxes, fontsize=9, fontfamily='DejaVu Sans Mono', va='top')
        save(name)
    frame = pd.concat([pd.read_csv(r / f'imputation_metrics_{kind}.csv') for kind in ['continuous', 'binary']], ignore_index=True)
    ranks = []
    for (mechanism, rate, variable), group in frame.groupby(['mechanism', 'missing_rate', 'variable']):
        metric = 'MCR' if variable in ['ascites', 'hepato'] else 'NRMSE'
        pivot = group.pivot(index='repeat', columns='method', values=metric)[METHODS]
        rank = pivot.rank(axis=1, method='average')
        for method in METHODS:
            ranks.append(dict(mechanism=mechanism, missing_rate=rate, variable=variable, method=method, mean_rank=rank[method].mean()))
    ranks = pd.DataFrame(ranks)
    overall = ranks.groupby('method', as_index=False).mean_rank.mean().sort_values('mean_rank')
    overall.to_csv(r / 'ranking_recomputed.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].barh(overall.method, overall.mean_rank, color='#326b89')
    axes[0].invert_yaxis()
    axes[0].set(xlabel='Mean rank (lower is better)', title='Mean ranks across 15 variable–rate combinations')
    focus = ranks[ranks.missing_rate.eq(0.3)]
    for method in METHODS:
        p = focus[focus.method.eq(method)].sort_values('variable')
        axes[1].plot(p.variable, p.mean_rank, 'o-', label=method)
    axes[1].set(ylabel='Mean rank across 30 masks', title='Empirical MAR at 30%: ranks by variable')
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save('figure_4_7_overall_method_ranking.png')
    code = inspect.getsource(FCS.fit) + chr(10) + inspect.getsource(FCS.predict)
    snippet = '\n'.join((line for line in code.splitlines() if any((v in line for v in ['BayesianRidge().fit', "item['model'] = model", 'mean, std =', 'rng.normal(mean, std)']))))
    source_image(snippet, 'supplementary_mice_bayesian_ridge_code.png', 'MICE implementation for continuous targets')
    pred = pd.read_csv(r / 'masked_predictions.csv')
    part = pred[pred.variable.eq('albumin') & pred.missing_rate.eq(0.3) & pred['repeat'].eq(1)]
    preferred = part[part.patient_id.eq(5) & part.day.eq(1455)]
    case = (preferred if len(preferred) else part).iloc[0]
    selected = part[part.patient_id.eq(case.patient_id) & part.day.eq(case.day)]
    selected.to_csv(r / 'masked_case_recomputed.csv', index=False)
    source_image(selected[['method', 'draw', 'true_value', 'imputed_value']].to_string(index=False), 'supplementary_masked_albumin_example.png', f'Imputation results: patient ID {int(case.patient_id)}, day {int(case.day)}, albumin')
    log = ROOT / 'benchmark.log'
    if log.exists():
        lines = log.read_text(encoding='utf-8').splitlines()[-8:]
        lines = [line.replace('Đã dựng', 'Generated').replace('figures tại', 'figures at').replace('HOÀN TẤT:', 'COMPLETE:') for line in lines]
        source_image('\n'.join(lines), 'supplementary_benchmark_log.png', 'Benchmark log excerpt: ' + log.name)
    continuous = pd.read_csv(r / 'imputation_metrics_continuous.csv')
    colors = ['#9b9b9b', '#b4b4b4', '#cdcdcd', '#6b8196', '#34485c', '#718d80']
    for v in ['copper', 'bili', 'albumin']:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
        for ax, rate in zip(axes, [0.1, 0.2, 0.3]):
            g = continuous[continuous.variable.eq(v) & continuous.missing_rate.eq(rate)]
            boxes = ax.boxplot([g[g.method.eq(m)].NRMSE.to_numpy() for m in METHODS], tick_labels=METHODS, patch_artist=True)
            for box, color in zip(boxes['boxes'], colors):
                box.set_facecolor(color)
            ax.set_title(f'Masking rate: {rate:.0%}')
            ax.tick_params(axis='x', rotation=35)
            ax.grid(axis='y', alpha=0.2)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('NRMSE across 30 masks')
        fig.tight_layout()
        figure_number = {'copper': 3, 'bili': 4, 'albumin': 5}[v]
        save(f'figure_4_{figure_number}_{v}_nrmse_by_masking_rate.png')
    d = pd.read_csv(ROOT / 'input/EP16dat4.csv')
    sample = d.head(10)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.axis('off')
    cells = [['NA' if pd.isna(x) else str(x) for x in row] for row in sample.itertuples(index=False, name=None)]
    t = ax.table(cellText=cells, colLabels=sample.columns, cellLoc='center', loc='center')
    t.auto_set_font_size(False)
    t.set_fontsize(12)
    t.scale(1, 1.9)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor('#dbe2ea')
        if i == 0:
            cell.set_facecolor('#183554')
            cell.set_text_props(color='white', weight='bold')
        elif cells[i - 1][j] == 'NA':
            cell.set_facecolor('#ffe2bd')
        else:
            cell.set_facecolor('#f1f5f9' if i % 2 else 'white')
    save('figure_3_1_first_ten_dataset_rows.png')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, v in zip(axes, ['copper', 'bili', 'albumin']):
        source = d.drop_duplicates('id')[v] if v == 'copper' else d[v]
        ax.hist(source.dropna(), bins=25, color='#087e8b', edgecolor='white')
        ax.set(title=v, ylabel='Frequency', xlabel='Observed value')
    fig.tight_layout()
    save('figure_3_3_continuous_target_distributions.png')
    ms = pd.read_csv(r / 'missingness_summary.csv').set_index('variable').loc[['ascites', 'hepato', 'bili', 'albumin', 'copper']]
    fig, ax = plt.subplots(figsize=(11, 3.7))
    bars = ax.barh(ms.index, ms.missing_fraction * 100, color=['#dc9146', '#dc9146', '#cbd5e1', '#cbd5e1', '#2450a4'])
    for bar, (_, row) in zip(bars, ms.iterrows()):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2, f'{row.missing_cells:.0f} / {len(d)} ({row.missing_fraction * 100:.2f}%)', va='center')
    ax.set_xlim(0, 36)
    ax.set_xlabel('Missing cells across visits (%)')
    ax.invert_yaxis()
    save('figure_3_4_natural_missingness_by_target.png')
    names = sorted((p.name for p in f.glob('*.png')))
    (r / 'figure_manifest.json').write_text(json.dumps(names, indent=2), encoding='utf-8')
    print('Đã dựng', len(names), 'figures tại', f)
    return f

# ===========================================================================
# 9. MỘT LỆNH CHẠY TOÀN BỘ, KHÔNG PHỤ THUỘC CODE NGUỒN BÊN NGOÀI
# ===========================================================================

def configure_workspace(output):
    """Thiết lập thư mục làm việc cho toàn bộ hàm tổng hợp."""
    global ROOT, OUT, FIG
    ROOT = Path(output).resolve()
    OUT = ROOT / 'results'
    FIG = OUT / 'figures'


def write_wilcoxon_holm(results):
    frame = pd.concat([
        pd.read_csv(results / f'imputation_metrics_{kind}.csv')
        for kind in ('continuous', 'binary')
    ], ignore_index=True)
    paired = []
    for (mechanism, rate, variable), group in frame.groupby(
        ['mechanism', 'missing_rate', 'variable']
    ):
        metric = 'MCR' if variable in ('ascites', 'hepato') else 'NRMSE'
        scores = group.pivot(index='repeat', columns='method', values=metric)[METHODS]
        if scores.shape != (30, len(METHODS)) or not np.isfinite(scores.to_numpy()).all():
            raise ValueError(f'Expected 30 complete paired scores for {mechanism}, {rate}, {variable}')

        family = []
        for left, right in itertools.combinations(METHODS, 2):
            diff = np.round((scores[left] - scores[right]).to_numpy(), 12)
            nonzero = int(np.count_nonzero(diff))
            p_value = wilcoxon(
                diff, zero_method='wilcox', alternative='two-sided', method='asymptotic'
            ).pvalue if nonzero else 1.0
            family.append(dict(
                mechanism=mechanism, missing_rate=rate, variable=variable, metric=metric,
                left=left, right=right, n_pairs=len(diff), n_nonzero=nonzero,
                mean_difference=diff.mean(), median_difference=np.median(diff),
                sd_difference=diff.std(ddof=1), fraction_left_better=(diff < 0).mean(),
                p_wilcoxon=p_value,
            ))

        adjusted = 0.0
        for i, result in enumerate(sorted(family, key=lambda row: row['p_wilcoxon'])):
            adjusted = max(adjusted, min(1.0, (len(family) - i) * result['p_wilcoxon']))
            result['p_holm_within_scenario_variable'] = adjusted
        paired.extend(family)

    pd.DataFrame(paired).to_csv(results / 'paired_wilcoxon_holm.csv', index=False, encoding='utf-8-sig')


def run_pipeline(source, output, finish=False):
    """Fit lại đủ protocol hoặc hoàn tất một benchmark đã COMPLETE."""
    configure_workspace(output)
    if finish:
        metadata = json.loads((OUT / 'metadata.json').read_text(encoding='utf-8'))
        if metadata.get('status') != 'complete':
            raise RuntimeError('--finish chỉ dùng khi benchmark đã COMPLETE')
    else:
        if ROOT.exists():
            raise FileExistsError(f'Chọn --output chưa tồn tại để giữ kết quả cũ: {ROOT}')
        source = Path(source).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        (ROOT / 'input').mkdir(parents=True)
        shutil.copy2(source, ROOT / 'input/EP16dat4.csv')
        checksum = hashlib.sha256(source.read_bytes()).hexdigest()
        (ROOT / 'input/EP16dat4.sha256').write_text(checksum, encoding='utf-8')
        OUT.mkdir()
    with (ROOT / 'benchmark.log').open('a' if finish else 'w', encoding='utf-8') as log:
        class Tee:
            def write(self, value):
                sys.__stdout__.write(value)
                log.write(value)
                log.flush()
            def flush(self):
                sys.__stdout__.flush()
                log.flush()
        with contextlib.redirect_stdout(Tee()), threadpool_limits(limits=1):
            if not finish:
                preprocess(source=ROOT / 'input/EP16dat4.csv', output=OUT / 'preprocessing')
                run_benchmark()
            audit_results()
            write_wilcoxon_holm(OUT)
            run_deletion(OUT)
            make_figures(OUT)
            print('HOÀN TẤT:', ROOT, flush=True)
    (ROOT / 'run_summary.json').write_text(json.dumps({
        'status': 'PASS', 'reference_pdf': 'đồ án cơ sở báo cáo (2).pdf',
        'reference_pages': 51, 'mice': 'BayesianRidge, 10 rounds selected by validation, 5 draws',
        'test_masks': 90, 'test_datasets': 900, 'real_missing_datasets': 10,
        'figures': sorted(p.name for p in FIG.glob('*.png')),
        'code_file': str(Path(__file__).resolve()),
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'preprocessing_sha256': hashlib.sha256(Path(preprocess.__code__.co_filename).read_bytes()).hexdigest()
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    return OUT


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='CSV EP16dat4 gốc, 1.945 dòng và 10 cột')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent.parent / 'benchmark_run')
    parser.add_argument('--finish', action='store_true', help='Chỉ audit/deletion/figures sau benchmark đã COMPLETE')
    args = parser.parse_args()
    source = args.input if args.input else (None if args.finish else find_input())
    run_pipeline(source, args.output, args.finish)


if __name__ == '__main__':
    cli()
