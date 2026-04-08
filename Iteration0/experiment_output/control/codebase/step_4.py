# filename: codebase/step_4.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import glob
from datetime import datetime
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt

def load_latest_theta_file(data_dir):
    pattern = os.path.join(data_dir, "theta_library_step3_*.npz")
    files = glob.glob(pattern)
    if len(files) == 0:
        raise FileNotFoundError("No Step 3 Theta library files found in " + data_dir + ". Please run Step 3 first.")
    latest = max(files, key=os.path.getmtime)
    data = np.load(latest, allow_pickle=True)
    return latest, data

def fit_lasso_cv(Theta, y, cv_splits, n_alphas, max_iter):
    from sklearn.linear_model import LassoCV
    from sklearn.metrics import r2_score, mean_squared_error
    model = LassoCV(cv=cv_splits, n_alphas=n_alphas, max_iter=max_iter, fit_intercept=False, random_state=None)
    model.fit(Theta, y)
    y_pred = model.predict(Theta)
    rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
    r2 = float(r2_score(y, y_pred))
    metrics = {"rmse": rmse, "r2": r2}
    return model, y_pred, metrics

def sindy_with_identity_library(Theta, y, term_names, threshold, max_iter):
    try:
        import pysindy as ps
        from pysindy.feature_library import IdentityLibrary
        from pysindy.optimizers import STLSQ
        X = Theta
        x_dot = y.reshape(-1, 1)
        lib = IdentityLibrary(n_features=X.shape[1])
        opt = STLSQ(threshold=threshold, max_iter=max_iter, alpha=0.0, normalize_columns=False)
        model = ps.SINDy(feature_library=lib, optimizer=opt, feature_names=list(term_names))
        model.fit(X=X, t=1.0, x_dot=x_dot)
        coefs = model.coefficients().ravel()
        return coefs, {"available": True, "message": "PySINDy fit completed."}
    except Exception as e:
        return None, {"available": False, "message": "PySINDy not available or failed with exception: " + str(e)}

def summarize_active_terms(coefs, term_names, threshold):
    mask = np.abs(coefs) > threshold
    idx = np.where(mask)[0]
    if idx.size == 0:
        return np.array([], dtype=np.int64), [], np.array([], dtype=coefs.dtype)
    abs_vals = np.abs(coefs[idx])
    order = np.argsort(-abs_vals)
    idx_sorted = idx[order]
    names_sorted = [term_names[i] for i in idx_sorted]
    coefs_sorted = coefs[idx_sorted]
    return idx_sorted, names_sorted, coefs_sorted

def plot_lasso_cv_mse(models_dict, timestamp, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=False)
    keys = ["rho", "v_x", "v_y", "v_z"]
    titles = ["rho target", "v_x target", "v_y target", "v_z target"]
    for k, ax, title in zip(keys, axes.ravel(), titles):
        model = models_dict[k]
        alphas = model.alphas_
        mse_mean = np.mean(model.mse_path_, axis=1)
        ax.plot(alphas, mse_mean, color="tab:blue", linewidth=1.5)
        ax.axvline(model.alpha_, color="tab:red", linestyle="--", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("alpha (dimensionless)")
        ax.set_ylabel("mean CV-MSE ((arb. units/time)^2)")
        ax.set_title("LassoCV MSE vs alpha - " + title)
        ax.grid(True, which="both", alpha=0.3)
    for ax in axes[-1]:
        for label in ax.get_xticklabels():
            label.set_rotation(30)
    plt.tight_layout()
    filepath = os.path.join(out_dir, "lasso_cv_mse_1_" + timestamp + ".png")
    plt.savefig(filepath, dpi=300)
    plt.close(fig)
    return filepath

def plot_top_coefficients_bars(active_info, timestamp, out_dir, top_k):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=False)
    keys = ["rho", "v_x", "v_y", "v_z"]
    titles = ["rho equation", "v_x equation", "v_y equation", "v_z equation"]
    for k, ax, title in zip(keys, axes.ravel(), titles):
        names = active_info[k]["names"]
        coefs = active_info[k]["coefs"]
        if len(names) == 0:
            ax.text(0.5, 0.5, "No active terms", ha="center", va="center")
            ax.set_axis_off()
            continue
        abs_order = np.argsort(-np.abs(coefs))
        sel = abs_order[:min(top_k, len(coefs))]
        names_sel = [names[i] for i in sel]
        coefs_sel = coefs[sel]
        y_pos = np.arange(len(names_sel))
        ax.barh(y_pos, coefs_sel, color="tab:green", alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names_sel)
        ax.invert_yaxis()
        ax.set_xlabel("coefficient (dimensionless)")
        ax.set_title("Top terms - " + title)
        ax.grid(True, which="both", axis="x", alpha=0.3)
    plt.tight_layout()
    filepath = os.path.join(out_dir, "coefficients_bars_1_" + timestamp + ".png")
    plt.savefig(filepath, dpi=300)
    plt.close(fig)
    return filepath

def jaccard_similarity(set_a, set_b):
    if len(set_a) == 0 and len(set_b) == 0:
        return 0.0
    inter = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return float(inter) / float(union)

if __name__ == '__main__':
    np.set_printoptions(suppress=True, linewidth=200, precision=6)
    data_dir = "data/"
    latest_path, data = load_latest_theta_file(data_dir)
    Theta = data["Theta"].astype(np.float64, copy=False)
    Y_rho = data["Y_rho"].astype(np.float64, copy=False)
    Y_vx = data["Y_vx"].astype(np.float64, copy=False)
    Y_vy = data["Y_vy"].astype(np.float64, copy=False)
    Y_vz = data["Y_vz"].astype(np.float64, copy=False)
    term_names_arr = data["term_names"]
    term_names = [str(s) for s in term_names_arr.tolist()]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print("Loaded Theta library from " + latest_path)
    print("Theta shape (n_samples, n_terms): " + str(Theta.shape))
    print("Number of terms: " + str(len(term_names)))
    targets = {"rho": Y_rho, "v_x": Y_vx, "v_y": Y_vy, "v_z": Y_vz}
    models = {}
    metrics_all = {}
    active_all = {}
    alphas_all = {}
    mse_path_all = {}
    cv_splits = 3
    n_alphas = 30
    max_iter = 20000
    for key in ["rho", "v_x", "v_y", "v_z"]:
        y = targets[key]
        model, y_pred, metrics = fit_lasso_cv(Theta, y, cv_splits=cv_splits, n_alphas=n_alphas, max_iter=max_iter)
        models[key] = model
        metrics_all[key] = metrics
        alphas_all[key] = model.alphas_
        mse_path_all[key] = model.mse_path_
        idx_sorted, names_sorted, coefs_sorted = summarize_active_terms(model.coef_, term_names, threshold=1e-10)
        active_all[key] = {"indices": idx_sorted, "names": names_sorted, "coefs": coefs_sorted}
    print("Sparse regression results using LassoCV:")
    for key in ["rho", "v_x", "v_y", "v_z"]:
        model = models[key]
        act = active_all[key]
        print("Target " + key + ":")
        print("  Selected alpha: " + str(model.alpha_))
        print("  Number of active terms: " + str(len(act["names"])))
        if len(act["names"]) > 0:
            print("  Active terms (sorted by |coef|):")
            for n, c in zip(act["names"], act["coefs"]):
                print("    " + n + " : " + str(c))
        print("  Fit metrics on all samples -> RMSE: " + str(metrics_all[key]["rmse"]) + ", R2: " + str(metrics_all[key]["r2"]))
    sindy_threshold = 1e-3
    sindy_max_iter = 20
    sindy_coefs = {}
    sindy_info = {}
    for key in ["rho", "v_x", "v_y", "v_z"]:
        coefs, info = sindy_with_identity_library(Theta, targets[key], term_names, threshold=sindy_threshold, max_iter=sindy_max_iter)
        sindy_coefs[key] = coefs
        sindy_info[key] = info
    for key in ["rho", "v_x", "v_y", "v_z"]:
        info = sindy_info[key]
        if info["available"]:
            idx_sindy, names_sindy, coefs_sindy = summarize_active_terms(sindy_coefs[key], term_names, threshold=1e-12)
            idx_lasso = set(active_all[key]["indices"].tolist())
            idx_sindy_set = set(idx_sindy.tolist())
            inter = len(idx_lasso.intersection(idx_sindy_set))
            jacc = jaccard_similarity(idx_lasso, idx_sindy_set)
            print("PySINDy comparison for " + key + ":")
            print("  PySINDy active terms count: " + str(len(idx_sindy)))
            print("  Intersection with LassoCV active terms: " + str(inter))
            print("  Jaccard similarity: " + str(jacc))
        else:
            print("PySINDy not available for " + key + " -> " + info["message"])
    out_npz = os.path.join(data_dir, "discovered_equations_step4_" + timestamp + ".npz")
    save_dict = {}
    save_dict["term_names"] = np.array(term_names)
    for key in ["rho", "v_x", "v_y", "v_z"]:
        save_dict[key + "_alpha"] = np.array(models[key].alpha_)
        save_dict[key + "_coef_full"] = models[key].coef_.astype(np.float64, copy=False)
        save_dict[key + "_active_indices"] = active_all[key]["indices"].astype(np.int64, copy=False)
        save_dict[key + "_active_coefs"] = active_all[key]["coefs"].astype(np.float64, copy=False)
        save_dict[key + "_metrics_rmse"] = np.array(metrics_all[key]["rmse"])
        save_dict[key + "_metrics_r2"] = np.array(metrics_all[key]["r2"])
        save_dict[key + "_alphas"] = alphas_all[key].astype(np.float64, copy=False)
        save_dict[key + "_mse_path"] = mse_path_all[key].astype(np.float64, copy=False)
        if sindy_info[key]["available"] and sindy_coefs[key] is not None:
            save_dict[key + "_sindy_coefs"] = sindy_coefs[key].astype(np.float64, copy=False)
        else:
            save_dict[key + "_sindy_coefs"] = np.array([])
    np.savez_compressed(out_npz, **save_dict)
    print("Discovered equations and coefficients saved to " + out_npz)
    mse_fig = plot_lasso_cv_mse(models, timestamp, data_dir)
    print(mse_fig)
    bars_fig = plot_top_coefficients_bars(active_all, timestamp, data_dir, top_k=15)
    print(bars_fig)