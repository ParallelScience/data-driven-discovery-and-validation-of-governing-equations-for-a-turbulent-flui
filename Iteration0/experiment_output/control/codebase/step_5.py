# filename: codebase/step_5.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import glob
from datetime import datetime

def load_latest_file_by_pattern(pattern):
    files = glob.glob(pattern)
    if len(files) == 0:
        raise FileNotFoundError("No files found for pattern " + pattern)
    latest = max(files, key=os.path.getmtime)
    return latest

def ols_with_se(X, y):
    n, p = X.shape
    beta, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
    y_hat = np.matmul(X, beta)
    resid = y - y_hat
    rss = float(np.dot(resid, resid))
    dof = n - p
    if dof > 0:
        sigma2 = rss / float(dof)
    else:
        sigma2 = np.nan
    XT_X = np.matmul(X.T, X)
    try:
        XT_X_inv = np.linalg.pinv(XT_X)
        cov = XT_X_inv * sigma2
        stderr = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except Exception:
        stderr = np.full(p, np.nan, dtype=float)
    y_mean = float(np.mean(y))
    tss = float(np.dot(y - y_mean, y - y_mean))
    if tss > 0.0:
        r2 = 1.0 - rss / tss
    else:
        r2 = np.nan
    rmse = float(np.sqrt(rss / float(n))) if n > 0 else np.nan
    metrics = {"rss": rss, "rmse": rmse, "r2": r2, "dof": int(dof), "n": int(n), "p": int(p)}
    return beta, stderr, metrics

def physical_sign_checks(term_names, coefs):
    checks = []
    name_to_coef = {}
    for n, c in zip(term_names, coefs):
        name_to_coef[n] = c
    diffusion_terms = ["lap_rho", "lap_vx", "lap_vy", "lap_vz"]
    for t in diffusion_terms:
        if t in name_to_coef:
            sgn = "positive" if name_to_coef[t] >= 0.0 else "negative"
            exp = "expected positive"
            status = "OK" if name_to_coef[t] >= 0.0 else "Warning"
            msg = t + " sign check -> coef " + sgn + " (" + exp + ") [" + status + "]"
            checks.append(msg)
    adv_terms = ["(v.grad)rho", "rho*div_v", "(v.grad)vx", "(v.grad)vy", "(v.grad)vz"]
    for t in adv_terms:
        if t in name_to_coef:
            sgn = "negative" if name_to_coef[t] <= 0.0 else "positive"
            exp = "expected negative"
            status = "OK" if name_to_coef[t] <= 0.0 else "Warning"
            msg = t + " sign check -> coef " + sgn + " (" + exp + ") [" + status + "]"
            checks.append(msg)
    return checks

def print_equation_with_uncertainties(target_name, indices, names, coefs, stderrs, metrics):
    print("Refined equation for " + target_name + " (d(" + target_name + ")/dt):")
    print("  Samples n: " + str(metrics["n"]) + ", Terms p: " + str(metrics["p"]) + ", DOF: " + str(metrics["dof"]))
    print("  Fit metrics -> RMSE: " + str(metrics["rmse"]) + ", R2: " + str(metrics["r2"]))
    if len(names) == 0:
        print("  No active terms to refine.")
        return
    abs_order = np.argsort(-np.abs(coefs))
    print("  Terms and coefficients (sorted by |coef|):")
    for j in abs_order:
        nm = names[j]
        cf = coefs[j]
        se = stderrs[j]
        print("    " + nm + " : coef " + str(cf) + " ; stderr " + str(se))
    checks = physical_sign_checks(names, coefs)
    if len(checks) > 0:
        print("  Physical sign checks:")
        for m in checks:
            print("    " + m)

def save_refined_results(path, term_names_full, results_dict):
    out = {}
    out["term_names_full"] = np.array(term_names_full)
    for key in ["rho", "v_x", "v_y", "v_z"]:
        entry = results_dict.get(key, None)
        if entry is None:
            continue
        out[key + "_active_indices"] = entry["active_indices"].astype(np.int64, copy=False)
        out[key + "_active_names"] = np.array(entry["active_names"])
        out[key + "_ols_coeffs"] = entry["ols_coeffs"].astype(np.float64, copy=False)
        out[key + "_std_errors"] = entry["std_errors"].astype(np.float64, copy=False)
        m = entry["metrics"]
        out[key + "_metrics_n"] = np.array(m["n"])
        out[key + "_metrics_p"] = np.array(m["p"])
        out[key + "_metrics_dof"] = np.array(m["dof"])
        out[key + "_metrics_rmse"] = np.array(m["rmse"])
        out[key + "_metrics_r2"] = np.array(m["r2"])
    np.savez_compressed(path, **out)

if __name__ == '__main__':
    np.set_printoptions(suppress=True, linewidth=200, precision=6)
    data_dir = "data/"
    theta_path = load_latest_file_by_pattern(os.path.join(data_dir, "theta_library_step3_*.npz"))
    eq_path = load_latest_file_by_pattern(os.path.join(data_dir, "discovered_equations_step4_*.npz"))
    theta_data = np.load(theta_path, allow_pickle=True)
    Theta = theta_data["Theta"].astype(np.float64, copy=False)
    Y_rho = theta_data["Y_rho"].astype(np.float64, copy=False)
    Y_vx = theta_data["Y_vx"].astype(np.float64, copy=False)
    Y_vy = theta_data["Y_vy"].astype(np.float64, copy=False)
    Y_vz = theta_data["Y_vz"].astype(np.float64, copy=False)
    term_names_arr = theta_data["term_names"]
    term_names_full = [str(s) for s in term_names_arr.tolist()]
    eq_data = np.load(eq_path, allow_pickle=True)
    results = {}
    targets = {"rho": Y_rho, "v_x": Y_vx, "v_y": Y_vy, "v_z": Y_vz}
    print("Loaded Theta library from " + theta_path)
    print("Loaded Lasso-selected active terms from " + eq_path)
    for key in ["rho", "v_x", "v_y", "v_z"]:
        active_idx_key = key + "_active_indices"
        if active_idx_key not in eq_data.files:
            print("Active indices not found for " + key + ". Skipping.")
            continue
        active_indices = eq_data[active_idx_key].astype(np.int64, copy=False)
        X = Theta[:, active_indices] if active_indices.size > 0 else None
        y = targets[key]
        if active_indices.size == 0:
            print("No active terms for " + key + ". Skipping OLS refinement.")
            results[key] = {"active_indices": np.array([], dtype=np.int64), "active_names": np.array([], dtype=str), "ols_coeffs": np.array([], dtype=np.float64), "std_errors": np.array([], dtype=np.float64), "metrics": {"n": int(Theta.shape[0]), "p": 0, "dof": int(Theta.shape[0]), "rmse": float(np.sqrt(np.mean(y * y))), "r2": float(0.0)}}
            continue
        beta, stderr, metrics = ols_with_se(X, y)
        active_names = [term_names_full[i] for i in active_indices.tolist()]
        print_equation_with_uncertainties(key, active_indices, active_names, beta, stderr, metrics)
        results[key] = {"active_indices": active_indices, "active_names": np.array(active_names), "ols_coeffs": beta, "std_errors": stderr, "metrics": metrics}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(data_dir, "refined_equations_step5_" + timestamp + ".npz")
    save_refined_results(out_path, term_names_full, results)
    print("Refined coefficients and uncertainties saved to " + out_path)