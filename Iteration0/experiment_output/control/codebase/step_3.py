# filename: codebase/step_3.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
from datetime import datetime
import glob

def load_latest_step2_file(data_dir):
    pattern = os.path.join(data_dir, "derivatives_fields_step2_*.npz")
    files = glob.glob(pattern)
    if len(files) == 0:
        raise FileNotFoundError("No Step 2 derivatives files found in " + data_dir + ". Please run Step 2 first.")
    latest = max(files, key=os.path.getmtime)
    return latest

def vectorize_subsample(arr, stride):
    return arr[:, ::stride, ::stride, ::stride].reshape(-1)

def stats_summary_1d(vec):
    return {"min": float(np.min(vec)), "max": float(np.max(vec)), "mean": float(np.mean(vec)), "std": float(np.std(vec))}

def compute_condition_number_from_gram(X):
    X64 = X.astype(np.float64, copy=False)
    gram = np.dot(X64.T, X64)
    w = np.linalg.eigvalsh(gram)
    w = np.sort(w)
    wmax = float(w[-1])
    wmin = float(w[0])
    if wmin <= 0.0:
        return np.inf
    return float(np.sqrt(wmax / wmin))

def build_theta_library(npz_path, stride):
    data = np.load(npz_path)
    vx_c = data["vx_c"]
    vy_c = data["vy_c"]
    vz_c = data["vz_c"]
    rho_c = data["rho_c"]
    dvx_dt = data["dvx_dt"]
    dvy_dt = data["dvy_dt"]
    dvz_dt = data["dvz_dt"]
    drho_dt = data["drho_dt"]
    rho_vec = vectorize_subsample(rho_c, stride).astype(np.float32, copy=False)
    vx_vec = vectorize_subsample(vx_c, stride).astype(np.float32, copy=False)
    vy_vec = vectorize_subsample(vy_c, stride).astype(np.float32, copy=False)
    vz_vec = vectorize_subsample(vz_c, stride).astype(np.float32, copy=False)
    Y_vx = vectorize_subsample(dvx_dt, stride).astype(np.float32, copy=False)
    Y_vy = vectorize_subsample(dvy_dt, stride).astype(np.float32, copy=False)
    Y_vz = vectorize_subsample(dvz_dt, stride).astype(np.float32, copy=False)
    Y_rho = vectorize_subsample(drho_dt, stride).astype(np.float32, copy=False)
    N_samples = rho_vec.shape[0]
    term_names = []
    cols = []
    ones_col = np.ones(N_samples, dtype=np.float32)
    cols.append(ones_col)
    term_names.append("1")
    cols.append(rho_vec)
    term_names.append("rho")
    cols.append(vx_vec)
    term_names.append("v_x")
    cols.append(vy_vec)
    term_names.append("v_y")
    cols.append(vz_vec)
    term_names.append("v_z")
    drho_dx = data["drho_dx"]
    drho_dy = data["drho_dy"]
    drho_dz = data["drho_dz"]
    drho_dx_vec = vectorize_subsample(drho_dx, stride).astype(np.float32, copy=False)
    drho_dy_vec = vectorize_subsample(drho_dy, stride).astype(np.float32, copy=False)
    drho_dz_vec = vectorize_subsample(drho_dz, stride).astype(np.float32, copy=False)
    cols.append(drho_dx_vec)
    term_names.append("drho_dx")
    cols.append(drho_dy_vec)
    term_names.append("drho_dy")
    cols.append(drho_dz_vec)
    term_names.append("drho_dz")
    dvx_dx = data["dvx_dx"]
    dvx_dy = data["dvx_dy"]
    dvx_dz = data["dvx_dz"]
    dvx_dx_vec = vectorize_subsample(dvx_dx, stride).astype(np.float32, copy=False)
    dvx_dy_vec = vectorize_subsample(dvx_dy, stride).astype(np.float32, copy=False)
    dvx_dz_vec = vectorize_subsample(dvx_dz, stride).astype(np.float32, copy=False)
    cols.append(dvx_dx_vec)
    term_names.append("dvx_dx")
    cols.append(dvx_dy_vec)
    term_names.append("dvx_dy")
    cols.append(dvx_dz_vec)
    term_names.append("dvx_dz")
    dvy_dx = data["dvy_dx"]
    dvy_dy = data["dvy_dy"]
    dvy_dz = data["dvy_dz"]
    dvy_dx_vec = vectorize_subsample(dvy_dx, stride).astype(np.float32, copy=False)
    dvy_dy_vec = vectorize_subsample(dvy_dy, stride).astype(np.float32, copy=False)
    dvy_dz_vec = vectorize_subsample(dvy_dz, stride).astype(np.float32, copy=False)
    cols.append(dvy_dx_vec)
    term_names.append("dvy_dx")
    cols.append(dvy_dy_vec)
    term_names.append("dvy_dy")
    cols.append(dvy_dz_vec)
    term_names.append("dvy_dz")
    dvz_dx = data["dvz_dx"]
    dvz_dy = data["dvz_dy"]
    dvz_dz = data["dvz_dz"]
    dvz_dx_vec = vectorize_subsample(dvz_dx, stride).astype(np.float32, copy=False)
    dvz_dy_vec = vectorize_subsample(dvz_dy, stride).astype(np.float32, copy=False)
    dvz_dz_vec = vectorize_subsample(dvz_dz, stride).astype(np.float32, copy=False)
    cols.append(dvz_dx_vec)
    term_names.append("dvz_dx")
    cols.append(dvz_dy_vec)
    term_names.append("dvz_dy")
    cols.append(dvz_dz_vec)
    term_names.append("dvz_dz")
    adv_rho_vec = vx_vec * drho_dx_vec + vy_vec * drho_dy_vec + vz_vec * drho_dz_vec
    cols.append(adv_rho_vec)
    term_names.append("(v.grad)rho")
    adv_vx_vec = vx_vec * dvx_dx_vec + vy_vec * dvx_dy_vec + vz_vec * dvx_dz_vec
    adv_vy_vec = vx_vec * dvy_dx_vec + vy_vec * dvy_dy_vec + vz_vec * dvy_dz_vec
    adv_vz_vec = vx_vec * dvz_dx_vec + vy_vec * dvz_dy_vec + vz_vec * dvz_dz_vec
    cols.append(adv_vx_vec)
    term_names.append("(v.grad)vx")
    cols.append(adv_vy_vec)
    term_names.append("(v.grad)vy")
    cols.append(adv_vz_vec)
    term_names.append("(v.grad)vz")
    vx2 = vx_vec * vx_vec
    vy2 = vy_vec * vy_vec
    vz2 = vz_vec * vz_vec
    vxy = vx_vec * vy_vec
    vxz = vx_vec * vz_vec
    vyz = vy_vec * vz_vec
    cols.append(vx2)
    term_names.append("vx*vx")
    cols.append(vy2)
    term_names.append("vy*vy")
    cols.append(vz2)
    term_names.append("vz*vz")
    cols.append(vxy)
    term_names.append("vx*vy")
    cols.append(vxz)
    term_names.append("vx*vz")
    cols.append(vyz)
    term_names.append("vy*vz")
    cols.append(rho_vec * vx_vec)
    term_names.append("rho*vx")
    cols.append(rho_vec * vy_vec)
    term_names.append("rho*vy")
    cols.append(rho_vec * vz_vec)
    term_names.append("rho*vz")
    d2rho_dxx_vec = vectorize_subsample(data["d2rho_dxx"], stride).astype(np.float32, copy=False)
    d2rho_dyy_vec = vectorize_subsample(data["d2rho_dyy"], stride).astype(np.float32, copy=False)
    d2rho_dzz_vec = vectorize_subsample(data["d2rho_dzz"], stride).astype(np.float32, copy=False)
    d2rho_dxdy_vec = vectorize_subsample(data["d2rho_dxdy"], stride).astype(np.float32, copy=False)
    d2rho_dxdz_vec = vectorize_subsample(data["d2rho_dxdz"], stride).astype(np.float32, copy=False)
    d2rho_dydz_vec = vectorize_subsample(data["d2rho_dydz"], stride).astype(np.float32, copy=False)
    cols.append(d2rho_dxx_vec)
    term_names.append("d2rho_dxx")
    cols.append(d2rho_dyy_vec)
    term_names.append("d2rho_dyy")
    cols.append(d2rho_dzz_vec)
    term_names.append("d2rho_dzz")
    cols.append(d2rho_dxdy_vec)
    term_names.append("d2rho_dxdy")
    cols.append(d2rho_dxdz_vec)
    term_names.append("d2rho_dxdz")
    cols.append(d2rho_dydz_vec)
    term_names.append("d2rho_dydz")
    d2vx_dxx_vec = vectorize_subsample(data["d2vx_dxx"], stride).astype(np.float32, copy=False)
    d2vx_dyy_vec = vectorize_subsample(data["d2vx_dyy"], stride).astype(np.float32, copy=False)
    d2vx_dzz_vec = vectorize_subsample(data["d2vx_dzz"], stride).astype(np.float32, copy=False)
    d2vx_dxdy_vec = vectorize_subsample(data["d2vx_dxdy"], stride).astype(np.float32, copy=False)
    d2vx_dxdz_vec = vectorize_subsample(data["d2vx_dxdz"], stride).astype(np.float32, copy=False)
    d2vx_dydz_vec = vectorize_subsample(data["d2vx_dydz"], stride).astype(np.float32, copy=False)
    cols.append(d2vx_dxx_vec)
    term_names.append("d2vx_dxx")
    cols.append(d2vx_dyy_vec)
    term_names.append("d2vx_dyy")
    cols.append(d2vx_dzz_vec)
    term_names.append("d2vx_dzz")
    cols.append(d2vx_dxdy_vec)
    term_names.append("d2vx_dxdy")
    cols.append(d2vx_dxdz_vec)
    term_names.append("d2vx_dxdz")
    cols.append(d2vx_dydz_vec)
    term_names.append("d2vx_dydz")
    d2vy_dxx_vec = vectorize_subsample(data["d2vy_dxx"], stride).astype(np.float32, copy=False)
    d2vy_dyy_vec = vectorize_subsample(data["d2vy_dyy"], stride).astype(np.float32, copy=False)
    d2vy_dzz_vec = vectorize_subsample(data["d2vy_dzz"], stride).astype(np.float32, copy=False)
    d2vy_dxdy_vec = vectorize_subsample(data["d2vy_dxdy"], stride).astype(np.float32, copy=False)
    d2vy_dxdz_vec = vectorize_subsample(data["d2vy_dxdz"], stride).astype(np.float32, copy=False)
    d2vy_dydz_vec = vectorize_subsample(data["d2vy_dydz"], stride).astype(np.float32, copy=False)
    cols.append(d2vy_dxx_vec)
    term_names.append("d2vy_dxx")
    cols.append(d2vy_dyy_vec)
    term_names.append("d2vy_dyy")
    cols.append(d2vy_dzz_vec)
    term_names.append("d2vy_dzz")
    cols.append(d2vy_dxdy_vec)
    term_names.append("d2vy_dxdy")
    cols.append(d2vy_dxdz_vec)
    term_names.append("d2vy_dxdz")
    cols.append(d2vy_dydz_vec)
    term_names.append("d2vy_dydz")
    d2vz_dxx_vec = vectorize_subsample(data["d2vz_dxx"], stride).astype(np.float32, copy=False)
    d2vz_dyy_vec = vectorize_subsample(data["d2vz_dyy"], stride).astype(np.float32, copy=False)
    d2vz_dzz_vec = vectorize_subsample(data["d2vz_dzz"], stride).astype(np.float32, copy=False)
    d2vz_dxdy_vec = vectorize_subsample(data["d2vz_dxdy"], stride).astype(np.float32, copy=False)
    d2vz_dxdz_vec = vectorize_subsample(data["d2vz_dxdz"], stride).astype(np.float32, copy=False)
    d2vz_dydz_vec = vectorize_subsample(data["d2vz_dydz"], stride).astype(np.float32, copy=False)
    cols.append(d2vz_dxx_vec)
    term_names.append("d2vz_dxx")
    cols.append(d2vz_dyy_vec)
    term_names.append("d2vz_dyy")
    cols.append(d2vz_dzz_vec)
    term_names.append("d2vz_dzz")
    cols.append(d2vz_dxdy_vec)
    term_names.append("d2vz_dxdy")
    cols.append(d2vz_dxdz_vec)
    term_names.append("d2vz_dxdz")
    cols.append(d2vz_dydz_vec)
    term_names.append("d2vz_dydz")
    lap_rho_vec = vectorize_subsample(data["lap_rho"], stride).astype(np.float32, copy=False)
    lap_vx_vec = vectorize_subsample(data["lap_vx"], stride).astype(np.float32, copy=False)
    lap_vy_vec = vectorize_subsample(data["lap_vy"], stride).astype(np.float32, copy=False)
    lap_vz_vec = vectorize_subsample(data["lap_vz"], stride).astype(np.float32, copy=False)
    cols.append(lap_rho_vec)
    term_names.append("lap_rho")
    cols.append(lap_vx_vec)
    term_names.append("lap_vx")
    cols.append(lap_vy_vec)
    term_names.append("lap_vy")
    cols.append(lap_vz_vec)
    term_names.append("lap_vz")
    div_v_vec = vectorize_subsample(data["div_v"], stride).astype(np.float32, copy=False)
    cols.append(div_v_vec)
    term_names.append("div_v")
    cols.append(rho_vec * div_v_vec)
    term_names.append("rho*div_v")
    curl_x_vec = vectorize_subsample(data["curl_x"], stride).astype(np.float32, copy=False)
    curl_y_vec = vectorize_subsample(data["curl_y"], stride).astype(np.float32, copy=False)
    curl_z_vec = vectorize_subsample(data["curl_z"], stride).astype(np.float32, copy=False)
    cols.append(curl_x_vec)
    term_names.append("curl_x")
    cols.append(curl_y_vec)
    term_names.append("curl_y")
    cols.append(curl_z_vec)
    term_names.append("curl_z")
    flux_x_vec = rho_vec * dvx_dx_vec + vx_vec * drho_dx_vec
    flux_y_vec = rho_vec * dvy_dy_vec + vy_vec * drho_dy_vec
    flux_z_vec = rho_vec * dvz_dz_vec + vz_vec * drho_dz_vec
    cols.append(flux_x_vec)
    term_names.append("d(rho*vx)/dx")
    cols.append(flux_y_vec)
    term_names.append("d(rho*vy)/dy")
    cols.append(flux_z_vec)
    term_names.append("d(rho*vz)/dz")
    Theta = np.column_stack(cols).astype(np.float32, copy=False)
    finite_mask = np.isfinite(Theta).all(axis=1)
    finite_mask = finite_mask & np.isfinite(Y_rho) & np.isfinite(Y_vx) & np.isfinite(Y_vy) & np.isfinite(Y_vz)
    Theta = Theta[finite_mask]
    Y_rho = Y_rho[finite_mask]
    Y_vx = Y_vx[finite_mask]
    Y_vy = Y_vy[finite_mask]
    Y_vz = Y_vz[finite_mask]
    cond_pre = compute_condition_number_from_gram(Theta)
    Theta64 = Theta.astype(np.float64, copy=False)
    gram = np.dot(Theta64.T, Theta64)
    diag = np.diag(gram)
    col_norms = np.sqrt(diag)
    zero_mask = col_norms <= 1e-20
    safe_col_norms = col_norms.copy()
    safe_col_norms[zero_mask] = 1.0
    Theta_norm = Theta / safe_col_norms.astype(np.float32, copy=False)
    cond_post = compute_condition_number_from_gram(Theta_norm)
    meta = {"stride": int(stride), "N_samples_before_mask": int(N_samples), "N_samples_after_mask": int(Theta_norm.shape[0]), "n_terms": int(Theta_norm.shape[1]), "cond_pre": float(cond_pre), "cond_post": float(cond_post), "col_norms_pre_min": float(np.min(col_norms)), "col_norms_pre_median": float(np.median(col_norms)), "col_norms_pre_max": float(np.max(col_norms)), "zero_norm_indices": np.where(zero_mask)[0].astype(np.int32)}
    return Theta_norm.astype(np.float32, copy=False), Y_rho, Y_vx, Y_vy, Y_vz, term_names, meta

if __name__ == '__main__':
    data_dir = "data/"
    np.set_printoptions(suppress=True, linewidth=200, precision=6)
    latest_path = load_latest_step2_file(data_dir)
    stride_space = 4
    Theta_norm, Y_rho, Y_vx, Y_vy, Y_vz, term_names, meta = build_theta_library(latest_path, stride_space)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(data_dir, "theta_library_step3_" + timestamp + ".npz")
    np.savez_compressed(out_path, Theta=Theta_norm, Y_rho=Y_rho, Y_vx=Y_vx, Y_vy=Y_vy, Y_vz=Y_vz, term_names=np.array(term_names), stride=np.array(meta["stride"], dtype=np.int32), N_samples_before_mask=np.array(meta["N_samples_before_mask"], dtype=np.int32), N_samples_after_mask=np.array(meta["N_samples_after_mask"], dtype=np.int32), n_terms=np.array(meta["n_terms"], dtype=np.int32), cond_pre=np.array(meta["cond_pre"], dtype=np.float64), cond_post=np.array(meta["cond_post"], dtype=np.float64), col_norms_pre_min=np.array(meta["col_norms_pre_min"], dtype=np.float64), col_norms_pre_median=np.array(meta["col_norms_pre_median"], dtype=np.float64), col_norms_pre_max=np.array(meta["col_norms_pre_max"], dtype=np.float64), zero_norm_indices=meta["zero_norm_indices"])
    print("Loaded Step 2 derivatives file: " + latest_path)
    print("Spatial subsampling stride: " + str(stride_space))
    print("Theta dimensions after masking (rows, cols): " + str(Theta_norm.shape))
    print("Condition number before normalization: " + str(meta["cond_pre"]))
    print("Condition number after normalization: " + str(meta["cond_post"]))
    print("Column L2-norms before normalization -> min: " + str(meta["col_norms_pre_min"]) + ", median: " + str(meta["col_norms_pre_median"]) + ", max: " + str(meta["col_norms_pre_max"]))
    if meta["zero_norm_indices"].size > 0:
        print("Zero-norm column indices (dropped from normalization scaling): " + str(meta["zero_norm_indices"]))
    print("Target derivative statistics:")
    print("  d(rho)/dt -> " + str(stats_summary_1d(Y_rho)))
    print("  d(vx)/dt  -> " + str(stats_summary_1d(Y_vx)))
    print("  d(vy)/dt  -> " + str(stats_summary_1d(Y_vy)))
    print("  d(vz)/dt  -> " + str(stats_summary_1d(Y_vz)))
    print("Total terms in library: " + str(len(term_names)))
    print("Term list (index: name):")
    for i, name in enumerate(term_names):
        print("  " + str(i) + ": " + name)
    print("Theta library and targets saved to " + out_path)