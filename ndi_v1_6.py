# ndi_v1_6.py -- new functions for the v1.6 reanalysis (v1.6 reanalysis plan, 18 December 2026).
# ndi_pipeline.py is NOT edited. This file is executed into NDI_v1_6.ipynb's namespace (cell V16-1) after the
# unchanged v1.4 cells V12-1, V12-2, T3-1 and STATS, so it can use their functions. Three V12-2 functions are given
# new versions here (prepare, fold_features, causal_channels); under the v1.4 settings each one hands over to the
# unchanged V12-2 function (kept as _prepare_v14, _fold_features_v14, _causal_channels_v14), which check C4 tests.
# The SHA-256 of this file and of every top-level function are recorded in config_v1_6.json.

# ---------------------------------------------------------------------------------------------- settings
if "_prepare_v14" not in globals():                     # keep the unchanged V12-2 functions once (re-run safe)
    _prepare_v14, _fold_features_v14, _causal_channels_v14 = prepare, fold_features, causal_channels

V14_SETTINGS = dict(norm="whole_series", c=1.0, f_direction="blunted", flat_rule="standard")
CALENDAR = dict(norm="calendar", c=1.0, f_direction="blunted", flat_rule="standard")   # v1.6 primary (plan R1)
SETTINGS = dict(V14_SETTINGS)
NORM_INFO = {}                                          # pid -> calendar-norm coverage of the last prepare()


def use_settings(**kw):
    """Switch the settings and empty every cache (V12-2's cache keys do not carry the settings)."""
    bad = set(kw) - set(V14_SETTINGS)
    assert not bad, f"unknown setting(s) {bad}"
    SETTINGS.clear(); SETTINGS.update({**V14_SETTINGS, **kw})
    ndi.CONFIG["F_SCALE"] = float(SETTINGS["c"])         # V-signed's F reads it at call time (plan R6d)
    for cache in (_PREP_CACHE, _CAUSAL_CACHE, _RUN_CACHE):
        cache.clear()
    NORM_INFO.clear()


def _is_v14():
    return SETTINGS == V14_SETTINGS


# ---------------------------------------------------------------------------------------------- R1: the norm
def calendar_norm(participants, held_out_pid, feat_names, min_obs=3, min_donors=3):
    """Plan R1. For every row d of the focal participant (date t(d)) and feature j:
    sigma_qj(t) = SD (ddof 1, NaN skipped) of donor q's recorded values on dates <= t, needs >= min_obs values;
    nu_j(t) = median over donors with sigma defined; eta_j(t) = median |sigma - nu| + 1e-8; undefined (NaN) when
    fewer than min_donors donors have sigma defined. Returns nu, eta of shape (n, J) and an info dict with, per row,
    the latest donor date that enters the norm (check C2) and the undefined mask (check C3)."""
    focal = next(q for q in participants if q["pid"] == held_out_pid)
    fdates = pd.to_datetime(focal["days_df"]["date"]).reset_index(drop=True).values.astype("datetime64[ns]")
    donors = [q for q in participants if q["pid"] != held_out_pid]
    assert held_out_pid not in [q["pid"] for q in donors], f"LEAKAGE: {held_out_pid} is in its own donor pool"
    J, n = len(feat_names), len(fdates)
    S = np.full((len(donors), n, J), np.nan)
    LAST = np.full((len(donors), n, J), np.nan)                        # ns since epoch of the latest value used
    for k, q in enumerate(donors):
        dfq = q["days_df"].reset_index(drop=True)
        dq = pd.to_datetime(dfq["date"]).values.astype("datetime64[ns]")
        order = np.argsort(dq, kind="mergesort"); dq = dq[order]
        pos = np.searchsorted(dq, fdates, side="right") - 1            # the donor's last row dated <= t(d)
        ok = pos >= 0; pc = np.clip(pos, 0, None)
        for j, col in enumerate(feat_names):
            v = (pd.to_numeric(dfq[col], errors="coerce").values[order].astype(float) if col in dfq.columns
                 else np.full(len(dq), np.nan))
            es = pd.Series(v).expanding(min_periods=min_obs).std().values
            last = pd.Series(np.where(np.isfinite(v), dq.astype("int64").astype(float), np.nan)).ffill().values
            S[k, ok, j] = es[pc[ok]]
            LAST[k, ok, j] = last[pc[ok]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        nu = np.nanmedian(S, axis=0)
        eta = np.nanmedian(np.abs(S - nu[None]), axis=0) + 1e-8
    defined = np.isfinite(S).sum(axis=0) >= min_donors
    nu[~defined] = np.nan; eta[~defined] = np.nan
    used = np.where(np.isfinite(S) & defined[None], LAST, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        latest = np.nanmax(used, axis=(0, 2)) if len(donors) else np.full(n, np.nan)
    latest_dt = np.array([np.datetime64(int(x), "ns") if np.isfinite(x) else np.datetime64("NaT") for x in latest])
    return nu, eta, dict(dates=fdates, undefined=~defined, latest_donor_date=latest_dt,
                         donors=[q["pid"] for q in donors])


def compute_F_v3_calendar(X, feat_names, nu, eta, c=1.0, direction="blunted", two_sided_features=None):
    """Plan R1: the existing F formula (ndi_pipeline.compute_F_v3, f_mode 'population_vol') applied row by row with
    row d's own norm nu[d], eta[d]. Focal sigma_j(d) = expanding SD of the series up to d (min 3 values, else 0).
    direction 'blunted' = equation 8 (one-sided tanh(max(0, -delta))); 'elevated' = plan R6a (tanh(max(0, +delta)));
    two-sided features (sleep duration) stay two-sided. A feature whose norm is undefined on that row gets F_j = 0."""
    two = ndi.TWO_SIDED_FEATURES if two_sided_features is None else two_sided_features
    n, d = X.shape
    nu = np.asarray(nu, float)[:n]; eta = np.asarray(eta, float)[:n]
    F = np.full((n, d), np.nan)
    for j, feat in enumerate(feat_names):
        pers_vol = pd.Series(np.asarray(X[:, j], dtype=float)).expanding(min_periods=3).std().fillna(0).values
        vol_dev = (pers_vol - nu[:, j]) / (c * eta[:, j] + 1e-8)
        if feat in two:
            Fj = np.clip(np.tanh(np.abs(vol_dev)), 0, 1)
        elif direction == "blunted":
            Fj = np.clip(np.tanh(np.clip(-vol_dev, 0, None)), 0, 1)
        elif direction == "elevated":
            Fj = np.clip(np.tanh(np.clip(vol_dev, 0, None)), 0, 1)
        else:
            raise ValueError(direction)
        F[:, j] = np.where(np.isfinite(nu[:, j]) & np.isfinite(eta[:, j]), Fj, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(F, axis=1)


# ---------------------------------------------------------------------------------------------- R6b: flat lines
def flat_flags(df_raw, feat_names):
    """(n, J) flat-line flags exactly as ndi_pipeline (value equal to the two preceding days); NaN if column absent."""
    fl = np.zeros((len(df_raw), len(feat_names)))
    for j, col in enumerate(feat_names):
        if col not in df_raw.columns:
            fl[:, j] = np.nan
            continue
        fl[:, j] = ndi._flatline_flags(pd.to_numeric(df_raw[col], errors="coerce")).astype(float)
    return fl


def quality_signal(df_raw, feat_names, train_mask):
    """I's inputs. 'standard': ndi.compute_quality_signal unchanged. 'cooccur' (plan R6b): flat-lined features count
    only on days when at least 3 of the features are flat at once; otherwise phi = 0. Missingness is unchanged."""
    mi, ii = ndi.compute_quality_signal(df_raw, feat_names, train_mask)
    if SETTINGS["flat_rule"] == "standard":
        return mi, ii
    assert SETTINGS["flat_rule"] == "cooccur", SETTINGS["flat_rule"]
    fl = flat_flags(df_raw, feat_names)
    keep = (np.nansum(fl, axis=1) >= 3)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return mi, np.nanmean(np.where(keep, fl, 0.0 * fl), axis=1)


# ---------------------------------------------------------------------------------------------- new V12-2 versions
def prepare(p, feat_names, has_labels, participants):
    """V12-2 prepare; adds nu, eta (n, J). Under the v1.4 settings it is the unchanged V12-2 function."""
    if _is_v14():
        return _prepare_v14(p, feat_names, has_labels, participants)
    key = (p["pid"], tuple(feat_names), bool(has_labels))
    if key in _PREP_CACHE:
        return _PREP_CACHE[key]
    d0 = p["days_df"].copy().reset_index(drop=True)
    n = len(d0)
    X_nan = _feature_matrix_nan(d0, feat_names)
    X_ws = impute_whole_series_v1(d0, feat_names)
    if SETTINGS["norm"] == "whole_series":
        pm, pmad, _ = _compute_population_volatility_norm(participants, p["pid"], feat_names, has_labels)
        nu, eta, info = np.tile(pm, (n, 1)), np.tile(pmad, (n, 1)), None
    else:
        assert not has_labels, "DEPRESJON is not involved in the calendar norm (plan R1)"
        nu, eta, info = calendar_norm(participants, p["pid"], feat_names)
        NORM_INFO[p["pid"]] = info
    full = np.ones(n, bool)
    T_ws = ndi.compute_T_v3(X_ws, full)
    mi, ii = quality_signal(d0, feat_names, full)
    I_ws = ndi.compute_I_v3(mi, ii)
    F_ws = compute_F_v3_calendar(X_ws, feat_names, nu, eta, SETTINGS["c"], SETTINGS["f_direction"])
    out = dict(pid=p["pid"], d0=d0, n=n, X_nan=X_nan, X_ws=X_ws, pm=None, pmad=None, nu=nu, eta=eta,
               T_ws=T_ws, I_ws=I_ws, F_ws=F_ws, feat_names=list(feat_names), t0=min(10, max(5, n // 3)))
    _PREP_CACHE[key] = out
    return out


def fold_features(pr, tr_idx, te_idx, whole_series, need_vsigned):
    """V12-2 fold_features; F from compute_F_v3_calendar with each row's own norm, rows up to the test day."""
    if _is_v14():
        return _fold_features_v14(pr, tr_idx, te_idx, whole_series, need_vsigned)
    fn = pr["feat_names"]
    if whole_series:                                    # = leak L1, as in V12-2
        n = pr["n"]; tm = np.zeros(n, bool); tm[tr_idx] = True
        X = pr["X_ws"]
        X3 = np.column_stack([pr["T_ws"], pr["I_ws"], pr["F_ws"]])
    else:
        L = int(te_idx.max()) + 1
        tm = np.zeros(L, bool); tm[tr_idx] = True
        X = impute_from_rows(pr["X_nan"][:L], tm)
        T = ndi.compute_T_v3(X, tm)
        mi, ii = quality_signal(pr["d0"].iloc[:L].reset_index(drop=True), fn, tm)
        I = ndi.compute_I_v3(mi, ii)
        F = compute_F_v3_calendar(X, fn, pr["nu"][:L], pr["eta"][:L], SETTINGS["c"], SETTINGS["f_direction"])
        X3 = np.column_stack([T, I, F])
    XVS = None
    if need_vsigned:
        vs = ndi.build_neutrosophic_features(X, fn, train_mask=tm)
        XVS = vs[["Depression_T", "Depression_I", "Depression_F"]].fillna(0).values
    return X, X3, XVS


def causal_channels(pr, B):
    """V12-2 causal_channels (the self-derived target's T, I, F); row d uses the norm of its own date."""
    if _is_v14():
        return _causal_channels_v14(pr, B)
    key = (pr["pid"], tuple(pr["feat_names"]), B)
    if key in _CAUSAL_CACHE:
        return _CAUSAL_CACHE[key]
    n, fn = pr["n"], pr["feat_names"]
    Xc = impute_causal(pr["X_nan"], B)
    T, I, F = (np.full(n, np.nan) for _ in range(3))
    for d in range(n):
        L = min(max(d + 1, B), n); ones = np.ones(L, bool)
        T[d] = ndi.compute_T_v3(Xc[:L], ones)[d]
        F[d] = compute_F_v3_calendar(Xc[:L], fn, pr["nu"][:L], pr["eta"][:L], SETTINGS["c"], SETTINGS["f_direction"])[d]
        mi, ii = quality_signal(pr["d0"].iloc[:L].reset_index(drop=True), fn, ones)
        I[d] = ndi.compute_I_v3(mi, ii)[d]
    _CAUSAL_CACHE[key] = (T, I, F, Xc)
    return _CAUSAL_CACHE[key]


# ---------------------------------------------------------------------------------------------- R5: Conv3
def conv3_features(pr, X, tr_idx, te_idx):
    """Plan R5, fold-local and truncated at the test day (X = the fold's imputed matrix, rows 0..test day):
    (a) z-bar(d) = mean_j |x_j(d) - m_j| / a_j (training median and MAD; as inside T);
    (b) missing fraction mu(d) only (no flat-lines);
    (c) mean_j of [SD of x_j over days d-6..d] / [SD of x_j over the training rows]."""
    L = int(te_idx.max()) + 1
    tm = np.zeros(L, bool); tm[tr_idx] = True
    X = np.asarray(X, float)[:L]
    n, d = X.shape
    z = np.full((n, d), np.nan)
    for j in range(d):
        tr_vals = X[tm, j]
        if np.sum(~np.isnan(tr_vals)) < 2:
            continue
        med = np.nanmedian(tr_vals); mad = np.nanmedian(np.abs(tr_vals - med)) + 1e-8
        z[:, j] = np.abs(X[:, j] - med) / mad
    roll = np.column_stack([pd.Series(X[:, j]).rolling(7, min_periods=3).std().fillna(0).values for j in range(d)])
    sd_tr = np.nanstd(X[tm], axis=0, ddof=1) + 1e-8
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        zbar = np.nan_to_num(np.nanmean(z, axis=1), nan=0.0)
        mi, _ = ndi.compute_quality_signal(pr["d0"].iloc[:L].reset_index(drop=True), pr["feat_names"], tm)
        var = np.nan_to_num(np.nanmean(roll / sd_tr, axis=1), nan=0.0)
    return np.column_stack([zbar, mi, var])


# ---------------------------------------------------------------------------------------------- the runner
_wd16 = wellness_daily.copy(); _wd16["date"] = pd.to_datetime(_wd16["date"])


def today_value(p, pr, target, B, idx):
    """Today's value of the target quantity (the persistence forecast, T3-P): today's NDIc, today's causal raw
    composite, or today's self-report (NaN without a report)."""
    n = pr["n"]
    if target == "self":
        return np.asarray(idx, float)
    if target == "raw":
        _, _, _, Xc = causal_channels(pr, B)
        comp = np.full(n, np.nan)
        for d in range(n):
            L = min(max(d + 1, B), n)
            mu, sd = Xc[:L].mean(0), Xc[:L].std(0) + 1e-8
            comp[d] = ((Xc[d] - mu) / sd).mean()
        return comp
    dates = pd.to_datetime(p["days_df"]["date"]).reset_index(drop=True)
    return dates.map(_wd16[_wd16["pid"] == p["pid"]].set_index("date")[target]).astype(float).values


def run_arms_v16(participants, target="self", arms=None, alignment=None, whole_series_features=False, g=None,
                 purge=None, lam=None, burn_in=None, label=""):
    """V12-2 run_arms, same folds, embargo check, purge, finite-target rows, >= 5 training rows, same four arms;
    plus Conv3 (plan R5) and the nested ridge models M0 / M1 (plan R4). One row per scored test day, and the
    fold log of run_arms."""
    arms = list(arms or ARMS)
    g = G if g is None else g
    alignment = alignment or ("next_day" if target in TASK3_TARGETS else V1_2_CONFIG["TARGET_ALIGNMENT"])
    purge = V1_2_CONFIG["PURGE_SUPPORT_OVERLAP"] if purge is None else purge
    lam = tuple(lam or V1_2_CONFIG["FIXED_LAMBDA"])
    burn_in = burn_in or V1_2_CONFIG["TARGET_BURN_IN_DAYS"]
    base = [a for a in ("vsigned", "v3", "rawrf", "persz") if a in arms]
    rows, logs, t_start = [], [], time.time()
    for p in participants:
        if p.get("days_df") is None:
            continue
        pr = prepare(p, PMDATA_FEATURE_NAMES, False, participants)
        n = pr["n"]
        if n < 15:
            continue
        try:
            folds = get_folds(pr, g)
        except Exception:
            continue
        if not folds:
            continue
        B = min(burn_in, int(min(int(tr.max()) for tr, _ in folds)) + 1)
        y, idx = build_target(pr, target, "causal", alignment, lam, B)
        y = np.asarray(y, float)
        x = today_value(p, pr, target, B, idx) if alignment != "trailing_v1" else np.full(n, np.nan)
        dates = pd.to_datetime(pr["d0"]["date"]).dt.strftime("%Y-%m-%d").values
        prow, n_purged = [], 0
        for tr_idx, te_idx in folds:
            if int(te_idx.min()) - int(tr_idx.max()) < g:
                continue
            if purge:
                tr_idx, npg = purge_training_rows(tr_idx, te_idx, alignment, n); n_purged += npg
            Xf, X3, XVS = fold_features(pr, tr_idx, te_idx, whole_series_features, need_vsigned="vsigned" in arms)
            tr_v = tr_idx[np.isfinite(y[tr_idx])]; te_v = te_idx[np.isfinite(y[te_idx])]
            if len(tr_v) < 5 or len(te_v) < 1:
                continue
            try:                                            # run_arms' block for the four arms, unchanged
                fold_pred = {}
                if "vsigned" in arms:
                    m = ndi.rf_factory(); m.fit(XVS[tr_v], y[tr_v]); fold_pred["vsigned"] = m.predict(XVS[te_v])
                if "v3" in arms:
                    m = ndi.rf_factory(); m.fit(X3[tr_v], y[tr_v]); fold_pred["v3"] = m.predict(X3[te_v])
                if "rawrf" in arms:
                    m = ndi.rf_factory(); m.fit(Xf[tr_v], y[tr_v]); fold_pred["rawrf"] = m.predict(Xf[te_v])
                if "persz" in arms:
                    fold_pred["persz"] = _zscore_ridge(Xf[tr_v], y[tr_v], Xf[te_v])
            except Exception:
                continue
            extra = {a: np.full(len(te_v), np.nan) for a in ("conv3", "m0", "m1") if a in arms}
            lp = dict(lp_a=np.nan, lp_b=np.nan, coef_z=np.nan, coef_T=np.nan, coef_I=np.nan, coef_F=np.nan)
            zt = np.full(len(te_v), np.nan)
            if "conv3" in arms and not whole_series_features:
                C3 = conv3_features(pr, Xf, tr_idx, te_idx)
                m = ndi.rf_factory(); m.fit(C3[tr_v], y[tr_v]); extra["conv3"] = m.predict(C3[te_v])
            if "m0" in arms or "m1" in arms:
                tr_f = tr_v[np.isfinite(x[tr_v])]; te_f = te_v[np.isfinite(x[te_v])]
                if len(tr_f) >= 5 and len(te_f) >= 1:
                    pos = np.searchsorted(te_v, te_f)
                    mu, sg = x[tr_f].mean(), x[tr_f].std() + 1e-8            # = _zscore_ridge's scaling
                    m0 = Ridge(alpha=ndi.CONFIG["RIDGE_ALPHA"]).fit(((x[tr_f] - mu) / sg)[:, None], y[tr_f])
                    zz = (x[te_f] - mu) / sg
                    p0 = m0.intercept_ + m0.coef_[0] * zz
                    assert np.allclose(p0, _zscore_ridge(x[tr_f][:, None], y[tr_f], x[te_f][:, None]), atol=1e-10)
                    extra["m0"][pos] = p0; zt[pos] = zz
                    lp.update(lp_a=float(m0.intercept_), lp_b=float(m0.coef_[0]))
                    if "m1" in arms:
                        Ztr = np.column_stack([x[tr_f], X3[tr_f]]); Zte = np.column_stack([x[te_f], X3[te_f]])
                        mu1 = Ztr.mean(0); sg1 = Ztr.std(0) + 1e-8
                        m1 = Ridge(alpha=ndi.CONFIG["RIDGE_ALPHA"]).fit((Ztr - mu1) / sg1, y[tr_f])
                        extra["m1"][pos] = m1.predict((Zte - mu1) / sg1)
                        lp.update(zip(("coef_z", "coef_T", "coef_I", "coef_F"), map(float, m1.coef_)))
            a_fold = float(np.mean(y[tr_v]))
            for k, s in enumerate(te_v):
                r = dict(pid=pr["pid"], day=int(s), date=dates[s], y=float(y[s]), a=a_fold, x=float(x[s]),
                         n_train=int(len(tr_v)))
                for a in base:
                    r[f"pred_{a}"] = float(np.asarray(fold_pred[a], float)[k])
                for a, v in extra.items():
                    r[f"pred_{a}"] = float(v[k])
                if "m0" in arms or "m1" in arms:
                    r.update(lp); r["lp_z"] = float(zt[k])
                prow.append(r)
        if len(prow) >= 3:                                  # run_arms keeps a participant with >= 3 scored days
            rows += prow
            logs.append(dict(pid=pr["pid"], burn_in_used=B, purged_rows_summed_over_folds=n_purged,
                             first_train_max=int(folds[0][0].max()), first_test_day=int(folds[0][1].min())))
    out = pd.DataFrame(rows)
    print(f"  [{label or target}] {out['pid'].nunique() if len(out) else 0} participants, {len(out)} scored days, "
          f"{time.time() - t_start:.0f}s", flush=True)
    return out, pd.DataFrame(logs)


RUN_TIMES = {}


def read_exact(path, **kw):
    """Read a CSV so that every float is exactly the value that was written. pandas' default float parser can be
    off by one unit in the last place (about 1e-17), which breaks exact comparisons with archived files."""
    return pd.read_csv(path, float_precision="round_trip", **kw)


def run_saved(name, settings, participants=None, **kw):
    """results_v1.6/perday/<name>.csv (+ _foldlog.csv, .json). Loaded if it exists with the same specification;
    otherwise the settings are switched, the run is made and saved (a disconnect loses at most one run)."""
    path = os.path.join(PERDAY_DIR, f"{name}.csv")
    spec = json.loads(json.dumps(dict(name=name, settings=settings, tag_commit=PROVENANCE["tag_commit"],
                                      participants=[p["pid"] for p in (participants or pmdata_participants)],
                                      **{k: (list(v) if isinstance(v, (tuple, set)) else v) for k, v in kw.items()})))
    if os.path.isfile(path) and os.path.isfile(path.replace(".csv", ".json")):
        old = json.load(open(path.replace(".csv", ".json")))
        assert {k: v for k, v in old.items() if k != "seconds"} == spec, \
            f"{name}: the saved run has a different specification -- delete results_v1.6/perday/{name}.* and run again"
        print(f"  [{name}] loaded from Drive")
        return (read_exact(path, dtype={"pid": str, "date": str}),
                read_exact(path.replace(".csv", "_foldlog.csv"), dtype={"pid": str}))
    use_settings(**settings)
    t0 = time.time()
    pdf, log = run_arms_v16(participants or pmdata_participants, label=name, **kw)
    pdf.to_csv(path, index=False); log.to_csv(path.replace(".csv", "_foldlog.csv"), index=False)
    json.dump({**spec, "seconds": round(time.time() - t0, 1)}, open(path.replace(".csv", ".json"), "w"), indent=1)
    return pdf, log


# ---------------------------------------------------------------------------------------------- per-participant
def sp_(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float); ok = np.isfinite(u) & np.isfinite(v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(u[ok], v[ok])[0]) if ok.sum() >= 3 else np.nan


def rho_table(pdf, arms=None):
    """run_arms' per-participant output (pid, n_folds, one rho per arm) from a per-day file."""
    arms = list(arms or ARMS)
    rows = []
    for pid, g_ in pdf.groupby("pid", sort=False):
        r = dict(pid=pid, n_folds=len(g_))
        for a in arms:
            r[a] = sp_(g_["y"], g_[f"pred_{a}"]) if f"pred_{a}" in g_.columns else np.nan   # run_arms' argument order
        rows.append(r)
    return pd.DataFrame(rows, columns=["pid", "n_folds"] + arms)


def persistence_table(pdf, label):
    """T3-P per participant: today's value vs the target on the scored days that have today's value."""
    rows = []
    for pid, g_ in pdf.groupby("pid", sort=False):
        h = g_[np.isfinite(g_["x"])]
        rows.append(dict(target=label, pid=pid, scored_test_days=len(g_), days_used=len(h),
                         persistence_rho=sp_(h["x"], h["y"]) if len(h) >= 3 else np.nan))
    return pd.DataFrame(rows)


def eligibility_log(pdf, tgt, min_distinct=3):
    """T3-2's eligibility log (same columns), from a per-day file."""
    out = []
    for p in pmdata_participants:
        pid, n = p["pid"], len(p["days_df"])
        t0 = min(10, max(5, n // 3)); n_test = max(0, n - (t0 + G))
        g_ = pdf[pdf["pid"] == pid]
        yv = g_["y"].to_numpy(float); te = g_["day"].to_numpy(int)
        n_sc, n_dist = len(yv), len(np.unique(yv))
        dts = pd.to_datetime(p["days_df"]["date"]).reset_index(drop=True)
        cnt, nun = W4_DAY.get((pid, tgt), (pd.Series(dtype=int), pd.Series(dtype=int)))
        tdays = [(dts[s] + pd.Timedelta(days=1)).strftime("%Y-%m-%d") for s in te]
        w4c = int(sum(cnt.get(d, 0) >= 2 for d in tdays)); w4d = int(sum(nun.get(d, 0) >= 2 for d in tdays))
        if n_sc >= MF and n_dist >= min_distinct:
            reason = ""
        elif n_sc < MF:
            reason = f"fewer than {MF} scored test folds ({n_sc})"
        else:
            reason = f"fewer than {min_distinct} distinct {tgt} values on the scored test days ({n_dist}: {sorted(set(yv.tolist()))})"
        out.append(dict(target=tgt, pid=pid, rows=n, test_rows=n_test,
                        rows_with_next_day_value=int(np.isfinite(TASK3_Y[(pid, tgt)]).sum()),
                        scored_test_folds=n_sc, test_days_without_next_day_value=n_test - n_sc,
                        distinct_values_on_scored_days=n_dist, scored_days_where_W4_chose_among_2plus_values=w4c,
                        scored_days_where_those_values_differed=w4d, eligible=reason == "", exclusion_reason=reason))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------- tables (v1.4 code)
def task1_tables(corr_self, corr_raw):
    """V12-6 of v1.4, unchanged: Table 2 with the bounded-null columns, and absolute rho per arm."""
    rows = []
    for tgt_label, df_ in [("self-derived", corr_self), ("raw-feature", corr_raw)]:
        block = [paired_row(df_, a, b, lab, tgt_label) for a, b, lab in COMPARISONS]
        qs = bh([r["p"] for r in block])
        for r, q in zip(block, qs):
            r["q"] = q
        rows += block
        rows.append({**paired_row(df_, "v3", "vsigned", "V3 vs V-signed", tgt_label), "q": np.nan})
    t2 = pd.DataFrame(rows)
    is_raw = t2["target"] == "raw-feature"
    t2["tost_equivalent_at_SESOI"] = np.where(is_raw, (t2["ci90_lo"] > -SESOI) & (t2["ci90_hi"] < SESOI), "n/a")
    t2["advantage_ge_SESOI_rejected"] = np.where(is_raw, t2["ci90_hi"] < SESOI, "n/a")
    self_adv = t2[~is_raw].set_index("comparison")
    t2["self_derived_advantage"] = np.where(is_raw, t2["comparison"].map(self_adv["mean_delta_rho"]), np.nan)
    t2["self_derived_advantage_q"] = np.where(is_raw, t2["comparison"].map(self_adv["q"]), np.nan)
    t2["artifact_excluded"] = np.where(is_raw, t2["ci95_hi"] < t2["self_derived_advantage"], "n/a")
    return t2, abs_rho_table([("self-derived", corr_self), ("raw-feature", corr_raw)])


def abs_rho_table(pairs, arms=None):
    out = []
    for tgt_label, df_ in pairs:
        for a in (arms or ARMS):
            v = df_[a].dropna().values
            lo, hi, _ = _boot(v, np.mean, 0.95)
            try:
                p0 = float(wilcoxon(v).pvalue)
            except ValueError:
                p0 = np.nan
            out.append(dict(arm=ARM_LABEL[a], target=tgt_label, n=len(v), mean_rho=float(v.mean()) if len(v) else np.nan,
                            ci95_lo=lo, ci95_hi=hi, p_vs_zero=p0))
    return pd.DataFrame(out)


def format_task1_t2(t2):
    """task1_table2_formatted.csv as in v1.4 (artifact column n/a for V3 vs V-signed)."""
    f = format_t2(t2)
    f.loc[t2["comparison"].values == "V3 vs V-signed", "Artifact excluded"] = "n/a"
    return f


def swap_shift(self_df, raw_df):
    """v1.4 exploratory target-swap shift (X-5), unchanged definition."""
    ms = self_df[["pid"] + ARMS].merge(raw_df[["pid"] + ARMS], on="pid", suffixes=("_self", "_raw"))
    pp = ms[["pid"]].copy(); rows = []
    for a, b, lab in COMPARISONS:
        d = ((ms[f"{a}_self"] - ms[f"{b}_self"]) - (ms[f"{a}_raw"] - ms[f"{b}_raw"])).values
        pp[lab] = d
        d = d[np.isfinite(d)]
        lo, hi, meth = _boot(d, np.mean, 0.95)
        try:
            pv = float(wilcoxon(d).pvalue)
        except ValueError:
            pv = np.nan
        rows.append(dict(comparison=lab, n=len(d), mean_shift=float(d.mean()), ci95_lo=lo, ci95_hi=hi, ci_method=meth,
                         n_positive=int((d > 0).sum()), p=pv))
    sw = pd.DataFrame(rows); sw["q"] = bh(sw["p"].values)
    return sw, pp


def format_swap(sw):
    return pd.DataFrame({"Comparison": sw["comparison"], "n": sw["n"],
                         "Mean shift [95% CI]": [_ci(m, l, h) for m, l, h in zip(sw["mean_shift"], sw["ci95_lo"], sw["ci95_hi"])],
                         "Positive/n": [f"{a}/{b}" for a, b in zip(sw["n_positive"], sw["n"])],
                         "P": [_f(v) for v in sw["p"]], "q (BH)": [_f(v) for v in sw["q"]]})


def mean_ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    lo, hi, meth = _boot(v, np.mean, 0.95)
    return (float(v.mean()) if len(v) else np.nan), lo, hi, len(v), meth


def one_sample(v, **lab):
    """Mean, BCa 95% CI and one-sample Wilcoxon P (used for gaps, changes, coefficients)."""
    m, lo, hi, n_, meth = mean_ci(v)
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    try:
        p0 = float(wilcoxon(v).pvalue) if len(v) >= 3 and not np.allclose(v, 0) else np.nan
    except ValueError:
        p0 = np.nan
    return dict(**lab, n=n_, mean=m, ci95_lo=lo, ci95_hi=hi, ci_method=meth, p=p0)


def fmt_one_sample(t, extra=()):
    d = {c: t[c] for c in t.columns if c not in ("mean", "ci95_lo", "ci95_hi", "ci_method", "p", "q") and c not in extra}
    d["Mean [95% CI]"] = [_ci(m, l, h) for m, l, h in zip(t["mean"], t["ci95_lo"], t["ci95_hi"])]
    d["P"] = [_f(v) for v in t["p"]]
    if "q" in t.columns:
        d["q (BH)"] = [_f(v) for v in t["q"]]
    return pd.DataFrame(d)


# ---------------------------------------------------------------------------------------------- bookkeeping
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(df, name, formatted=None):
    df.to_csv(os.path.join(RESULTS_V16_DIR, name), index=False)
    if formatted is not None:
        formatted.to_csv(os.path.join(RESULTS_V16_DIR, name.replace(".csv", "_formatted.csv")), index=False)
    return df


def update_manifest():
    """Every file in results_v1.6 with its SHA-256 and the tag commit it was produced under (plan, ground rules)."""
    path = os.path.join(RESULTS_V16_DIR, "manifest_v1_6.csv")
    old = pd.read_csv(path, dtype=str).set_index("file") if os.path.isfile(path) else pd.DataFrame()
    rows = []
    for root, _d, files in os.walk(RESULTS_V16_DIR):
        for fn in sorted(files):
            full = os.path.join(root, fn); rel = os.path.relpath(full, RESULTS_V16_DIR)
            if rel in ("manifest_v1_6.csv", "GO_FULL_RUN"):
                continue
            sha = sha256_file(full)
            keep = len(old) and rel in old.index and old.loc[rel, "sha256"] == sha
            rows.append(dict(file=rel, sha256=sha, tag=TAG, tag_commit=old.loc[rel, "tag_commit"] if keep else PROVENANCE["tag_commit"],
                             recorded_utc=old.loc[rel, "recorded_utc"] if keep else
                             datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")))
    pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(rows)


class section:
    """Times a notebook section; the time is kept in run_times_v1_6.json (only when something was computed)."""
    def __init__(self, name):
        self.name = name
    def __enter__(self):
        self.t0 = time.time(); return self
    def __exit__(self, *exc):
        if exc[0] is None:
            path = os.path.join(RESULTS_V16_DIR, "run_times_v1_6.json")
            rt = json.load(open(path)) if os.path.isfile(path) else {}
            rt.setdefault(self.name, []).append(dict(seconds=round(time.time() - self.t0, 1), host=platform.node(),
                                                    finished=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")))
            json.dump(rt, open(path, "w"), indent=1)
            update_manifest()
        return False
