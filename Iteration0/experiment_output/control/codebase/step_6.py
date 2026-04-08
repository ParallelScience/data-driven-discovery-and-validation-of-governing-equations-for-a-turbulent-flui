# filename: codebase/step_6.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import glob
import numpy as np
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt
from datetime import datetime

def load_latest_file_by_pattern(pattern):
    files = glob.glob(pattern)
    if len(files) == 0:
        raise FileNotFoundError("No files found for pattern " + pattern)
    latest = max(files, key=os.path.getmtime)
    return latest

def build_wavenumbers(Nx, Ny, Nz, L):
    dx = L / float(Nx)
    dy = L / float(Ny)
    dz = L / float(Nz)
    kx_1d = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky_1d = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)
    kz_1d = 2.0 * np.pi * np.fft.fftfreq(Nz, d=dz)
    kx, ky, kz = np.meshgrid(kx_1d, ky_1d, kz_1d, indexing="ij")
    ikx = 1j * kx
    iky = 1j * ky
    ikz = 1j * kz
    kx2 = kx * kx
    ky2 = ky * ky
    kz2 = kz * kz
    k2 = kx2 + ky2 + kz2
    kxky = kx * ky
    kxkz = kx * kz
    kykz = ky * kz
    return {"kx": kx, "ky": ky, "kz": kz, "ikx": ikx, "iky": iky, "ikz": ikz, "kx2": kx2, "ky2": ky2, "kz2": kz2, "k2": k2, "kxky": kxky, "kxkz": kxkz, "kykz": kykz}

def vectorize_subsample(arr, stride):
    return arr[:, ::stride, ::stride, ::stride].reshape(-1)

def rebuild_library_column_norms(step2_path, stride):
    data = np.load(step2_path)
    vx_c = data["vx_c"].astype(np.float32, copy=False)
    vy_c = data["vy_c"].astype(np.float32, copy=False)
    vz_c = data["vz_c"].astype(np.float32, copy=False)
    rho_c = data["rho_c"].astype(np.float32, copy=False)
    dvx_dt = data["dvx_dt"].astype(np.float32, copy=False)
    dvy_dt = data["dvy_dt"].astype(np.float32, copy=False)
    dvz_dt = data["dvz_dt"].astype(np.float32, copy=False)
    drho_dt = data["drho_dt"].astype(np.float32, copy=False)
    rho_vec = vectorize_subsample(rho_c, stride)
    vx_vec = vectorize_subsample(vx_c, stride)
    vy_vec = vectorize_subsample(vy_c, stride)
    vz_vec = vectorize_subsample(vz_c, stride)
    Y_vx = vectorize_subsample(dvx_dt, stride)
    Y_vy = vectorize_subsample(dvy_dt, stride)
    Y_vz = vectorize_subsample(dvz_dt, stride)
    Y_rho = vectorize_subsample(drho_dt, stride)
    cols = []
    term_names = []
    cols.append(np.ones_like(rho_vec, dtype=np.float32))
    term_names.append("1")
    cols.append(rho_vec)
    term_names.append("rho")
    cols.append(vx_vec)
    term_names.append("v_x")
    cols.append(vy_vec)
    term_names.append("v_y")
    cols.append(vz_vec)
    term_names.append("v_z")
    drho_dx = data["drho_dx"].astype(np.float32, copy=False)
    drho_dy = data["drho_dy"].astype(np.float32, copy=False)
    drho_dz = data["drho_dz"].astype(np.float32, copy=False)
    cols.append(vectorize_subsample(drho_dx, stride))
    term_names.append("drho_dx")
    cols.append(vectorize_subsample(drho_dy, stride))
    term_names.append("drho_dy")
    cols.append(vectorize_subsample(drho_dz, stride))
    term_names.append("drho_dz")
    dvx_dx = data["dvx_dx"].astype(np.float32, copy=False)
    dvx_dy = data["dvx_dy"].astype(np.float32, copy=False)
    dvx_dz = data["dvx_dz"].astype(np.float32, copy=False)
    cols.append(vectorize_subsample(dvx_dx, stride))
    term_names.append("dvx_dx")
    cols.append(vectorize_subsample(dvx_dy, stride))
    term_names.append("dvx_dy")
    cols.append(vectorize_subsample(dvx_dz, stride))
    term_names.append("dvx_dz")
    dvy_dx = data["dvy_dx"].astype(np.float32, copy=False)
    dvy_dy = data["dvy_dy"].astype(np.float32, copy=False)
    dvy_dz = data["dvy_dz"].astype(np.float32, copy=False)
    cols.append(vectorize_subsample(dvy_dx, stride))
    term_names.append("dvy_dx")
    cols.append(vectorize_subsample(dvy_dy, stride))
    term_names.append("dvy_dy")
    cols.append(vectorize_subsample(dvy_dz, stride))
    term_names.append("dvy_dz")
    dvz_dx = data["dvz_dx"].astype(np.float32, copy=False)
    dvz_dy = data["dvz_dy"].astype(np.float32, copy=False)
    dvz_dz = data["dvz_dz"].astype(np.float32, copy=False)
    cols.append(vectorize_subsample(dvz_dx, stride))
    term_names.append("dvz_dx")
    cols.append(vectorize_subsample(dvz_dy, stride))
    term_names.append("dvz_dy")
    cols.append(vectorize_subsample(dvz_dz, stride))
    term_names.append("dvz_dz")
    adv_rho = vx_c * data["drho_dx"] + vy_c * data["drho_dy"] + vz_c * data["drho_dz"]
    cols.append(vectorize_subsample(adv_rho.astype(np.float32, copy=False), stride))
    term_names.append("(v.grad)rho")
    adv_vx = vx_c * data["dvx_dx"] + vy_c * data["dvx_dy"] + vz_c * data["dvx_dz"]
    adv_vy = vx_c * data["dvy_dx"] + vy_c * data["dvy_dy"] + vz_c * data["dvy_dz"]
    adv_vz = vx_c * data["dvz_dx"] + vy_c * data["dvz_dy"] + vz_c * data["dvz_dz"]
    cols.append(vectorize_subsample(adv_vx.astype(np.float32, copy=False), stride))
    term_names.append("(v.grad)vx")
    cols.append(vectorize_subsample(adv_vy.astype(np.float32, copy=False), stride))
    term_names.append("(v.grad)vy")
    cols.append(vectorize_subsample(adv_vz.astype(np.float32, copy=False), stride))
    term_names.append("(v.grad)vz")
    cols.append(vx_vec * vx_vec)
    term_names.append("vx*vx")
    cols.append(vy_vec * vy_vec)
    term_names.append("vy*vy")
    cols.append(vz_vec * vz_vec)
    term_names.append("vz*vz")
    cols.append(vx_vec * vy_vec)
    term_names.append("vx*vy")
    cols.append(vx_vec * vz_vec)
    term_names.append("vx*vz")
    cols.append(vy_vec * vz_vec)
    term_names.append("vy*vz")
    cols.append(rho_vec * vx_vec)
    term_names.append("rho*vx")
    cols.append(rho_vec * vy_vec)
    term_names.append("rho*vy")
    cols.append(rho_vec * vz_vec)
    term_names.append("rho*vz")
    cols.append(vectorize_subsample(data["d2rho_dxx"].astype(np.float32, copy=False), stride))
    term_names.append("d2rho_dxx")
    cols.append(vectorize_subsample(data["d2rho_dyy"].astype(np.float32, copy=False), stride))
    term_names.append("d2rho_dyy")
    cols.append(vectorize_subsample(data["d2rho_dzz"].astype(np.float32, copy=False), stride))
    term_names.append("d2rho_dzz")
    cols.append(vectorize_subsample(data["d2rho_dxdy"].astype(np.float32, copy=False), stride))
    term_names.append("d2rho_dxdy")
    cols.append(vectorize_subsample(data["d2rho_dxdz"].astype(np.float32, copy=False), stride))
    term_names.append("d2rho_dxdz")
    cols.append(vectorize_subsample(data["d2rho_dydz"].astype(np.float32, copy=False), stride))
    term_names.append("d2rho_dydz")
    cols.append(vectorize_subsample(data["d2vx_dxx"].astype(np.float32, copy=False), stride))
    term_names.append("d2vx_dxx")
    cols.append(vectorize_subsample(data["d2vx_dyy"].astype(np.float32, copy=False), stride))
    term_names.append("d2vx_dyy")
    cols.append(vectorize_subsample(data["d2vx_dzz"].astype(np.float32, copy=False), stride))
    term_names.append("d2vx_dzz")
    cols.append(vectorize_subsample(data["d2vx_dxdy"].astype(np.float32, copy=False), stride))
    term_names.append("d2vx_dxdy")
    cols.append(vectorize_subsample(data["d2vx_dxdz"].astype(np.float32, copy=False), stride))
    term_names.append("d2vx_dxdz")
    cols.append(vectorize_subsample(data["d2vx_dydz"].astype(np.float32, copy=False), stride))
    term_names.append("d2vx_dydz")
    cols.append(vectorize_subsample(data["d2vy_dxx"].astype(np.float32, copy=False), stride))
    term_names.append("d2vy_dxx")
    cols.append(vectorize_subsample(data["d2vy_dyy"].astype(np.float32, copy=False), stride))
    term_names.append("d2vy_dyy")
    cols.append(vectorize_subsample(data["d2vy_dzz"].astype(np.float32, copy=False), stride))
    term_names.append("d2vy_dzz")
    cols.append(vectorize_subsample(data["d2vy_dxdy"].astype(np.float32, copy=False), stride))
    term_names.append("d2vy_dxdy")
    cols.append(vectorize_subsample(data["d2vy_dxdz"].astype(np.float32, copy=False), stride))
    term_names.append("d2vy_dxdz")
    cols.append(vectorize_subsample(data["d2vy_dydz"].astype(np.float32, copy=False), stride))
    term_names.append("d2vy_dydz")
    cols.append(vectorize_subsample(data["d2vz_dxx"].astype(np.float32, copy=False), stride))
    term_names.append("d2vz_dxx")
    cols.append(vectorize_subsample(data["d2vz_dyy"].astype(np.float32, copy=False), stride))
    term_names.append("d2vz_dyy")
    cols.append(vectorize_subsample(data["d2vz_dzz"].astype(np.float32, copy=False), stride))
    term_names.append("d2vz_dzz")
    cols.append(vectorize_subsample(data["d2vz_dxdy"].astype(np.float32, copy=False), stride))
    term_names.append("d2vz_dxdy")
    cols.append(vectorize_subsample(data["d2vz_dxdz"].astype(np.float32, copy=False), stride))
    term_names.append("d2vz_dxdz")
    cols.append(vectorize_subsample(data["d2vz_dydz"].astype(np.float32, copy=False), stride))
    term_names.append("d2vz_dydz")
    cols.append(vectorize_subsample(data["lap_rho"].astype(np.float32, copy=False), stride))
    term_names.append("lap_rho")
    cols.append(vectorize_subsample(data["lap_vx"].astype(np.float32, copy=False), stride))
    term_names.append("lap_vx")
    cols.append(vectorize_subsample(data["lap_vy"].astype(np.float32, copy=False), stride))
    term_names.append("lap_vy")
    cols.append(vectorize_subsample(data["lap_vz"].astype(np.float32, copy=False), stride))
    term_names.append("lap_vz")
    div_v = (data["dvx_dx"] + data["dvy_dy"] + data["dvz_dz"]).astype(np.float32, copy=False)
    cols.append(vectorize_subsample(div_v, stride))
    term_names.append("div_v")
    cols.append(rho_vec * vectorize_subsample(div_v, stride))
    term_names.append("rho*div_v")
    curl_x = (data["dvz_dy"] - data["dvy_dz"]).astype(np.float32, copy=False)
    curl_y = (data["dvx_dz"] - data["dvz_dx"]).astype(np.float32, copy=False)
    curl_z = (data["dvy_dx"] - data["dvx_dy"]).astype(np.float32, copy=False)
    cols.append(vectorize_subsample(curl_x, stride))
    term_names.append("curl_x")
    cols.append(vectorize_subsample(curl_y, stride))
    term_names.append("curl_y")
    cols.append(vectorize_subsample(curl_z, stride))
    term_names.append("curl_z")
    flux_x = rho_c * data["dvx_dx"] + vx_c * data["drho_dx"]
    flux_y = rho_c * data["dvy_dy"] + vy_c * data["drho_dy"]
    flux_z = rho_c * data["dvz_dz"] + vz_c * data["drho_dz"]
    cols.append(vectorize_subsample(flux_x.astype(np.float32, copy=False), stride))
    term_names.append("d(rho*vx)/dx")
    cols.append(vectorize_subsample(flux_y.astype(np.float32, copy=False), stride))
    term_names.append("d(rho*vy)/dy")
    cols.append(vectorize_subsample(flux_z.astype(np.float32, copy=False), stride))
    term_names.append("d(rho*vz)/dz")
    Theta_pre = np.column_stack(cols).astype(np.float64, copy=False)
    finite_mask = np.isfinite(Theta_pre).all(axis=1)
    finite_mask = finite_mask & np.isfinite(Y_rho) & np.isfinite(Y_vx) & np.isfinite(Y_vy) & np.isfinite(Y_vz)
    Theta_masked = Theta_pre[finite_mask]
    col_norms = np.sqrt(np.sum(Theta_masked * Theta_masked, axis=0))
    col_norms[np.isnan(col_norms) | (col_norms <= 0.0)] = 1.0
    return term_names, col_norms

def categorize_terms(active_names, active_coefs, term_to_norm):
    linear_set = set(["rho","v_x","v_y","v_z","drho_dx","drho_dy","drho_dz","dvx_dx","dvx_dy","dvx_dz","dvy_dx","dvy_dy","dvy_dz","dvz_dx","dvz_dy","dvz_dz","d2rho_dxx","d2rho_dyy","d2rho_dzz","d2rho_dxdy","d2rho_dxdz","d2rho_dydz","d2vx_dxx","d2vx_dyy","d2vx_dzz","d2vx_dxdy","d2vx_dxdz","d2vx_dydz","d2vy_dxx","d2vy_dyy","d2vy_dzz","d2vy_dxdy","d2vy_dxdz","d2vy_dydz","d2vz_dxx","d2vz_dyy","d2vz_dzz","d2vz_dxdy","d2vz_dxdz","d2vz_dydz","lap_rho","lap_vx","lap_vy","lap_vz","div_v","curl_x","curl_y","curl_z"])
    nonlinear_set = set(["(v.grad)rho","(v.grad)vx","(v.grad)vy","(v.grad)vz","vx*vx","vy*vy","vz*vz","vx*vy","vx*vz","vy*vz","rho*vx","rho*vy","rho*vz","rho*div_v","d(rho*vx)/dx","d(rho*vy)/dy","d(rho*vz)/dz"])
    linear = []
    nonlinear = []
    constant_coef = None
    for n, c in zip(active_names, active_coefs):
        norm = term_to_norm.get(n, 1.0)
        scale = c / float(norm)
        if n == "1":
            constant_coef = float(scale)
        elif n in linear_set:
            linear.append((n, float(scale)))
        elif n in nonlinear_set:
            nonlinear.append((n, float(scale)))
        else:
            nonlinear.append((n, float(scale)))
    return {"linear": linear, "nonlinear": nonlinear, "constant": constant_coef}

def build_linear_operator_matrices(Nx, Ny, Nz, wav, per_eq_linear):
    ikx = wav["ikx"]; iky = wav["iky"]; ikz = wav["ikz"]
    kx2 = wav["kx2"]; ky2 = wav["ky2"]; kz2 = wav["kz2"]; k2 = wav["k2"]
    kxky = wav["kxky"]; kxkz = wav["kxkz"]; kykz = wav["kykz"]
    A = np.zeros((Nx, Ny, Nz, 4, 4), dtype=np.complex128)
    def add_op(target_idx, src_idx, factor, coef):
        A[..., target_idx, src_idx] += coef * factor
    name_to_ops = {}
    name_to_ops["rho"] = lambda coef: add_op(0, 0, np.ones_like(k2, dtype=np.complex128), coef)
    name_to_ops["v_x"] = lambda coef: add_op(1, 1, np.ones_like(k2, dtype=np.complex128), coef)
    name_to_ops["v_y"] = lambda coef: add_op(2, 2, np.ones_like(k2, dtype=np.complex128), coef)
    name_to_ops["v_z"] = lambda coef: add_op(3, 3, np.ones_like(k2, dtype=np.complex128), coef)
    name_to_ops["drho_dx"] = lambda coef: add_op(0, 0, ikx, coef)
    name_to_ops["drho_dy"] = lambda coef: add_op(0, 0, iky, coef)
    name_to_ops["drho_dz"] = lambda coef: add_op(0, 0, ikz, coef)
    name_to_ops["dvx_dx"] = lambda coef: add_op(1, 1, ikx, coef)
    name_to_ops["dvx_dy"] = lambda coef: add_op(1, 1, iky, coef)
    name_to_ops["dvx_dz"] = lambda coef: add_op(1, 1, ikz, coef)
    name_to_ops["dvy_dx"] = lambda coef: add_op(2, 2, ikx, coef)
    name_to_ops["dvy_dy"] = lambda coef: add_op(2, 2, iky, coef)
    name_to_ops["dvy_dz"] = lambda coef: add_op(2, 2, ikz, coef)
    name_to_ops["dvz_dx"] = lambda coef: add_op(3, 3, ikx, coef)
    name_to_ops["dvz_dy"] = lambda coef: add_op(3, 3, iky, coef)
    name_to_ops["dvz_dz"] = lambda coef: add_op(3, 3, ikz, coef)
    name_to_ops["d2rho_dxx"] = lambda coef: add_op(0, 0, -kx2, coef)
    name_to_ops["d2rho_dyy"] = lambda coef: add_op(0, 0, -ky2, coef)
    name_to_ops["d2rho_dzz"] = lambda coef: add_op(0, 0, -kz2, coef)
    name_to_ops["d2rho_dxdy"] = lambda coef: add_op(0, 0, -kxky, coef)
    name_to_ops["d2rho_dxdz"] = lambda coef: add_op(0, 0, -kxkz, coef)
    name_to_ops["d2rho_dydz"] = lambda coef: add_op(0, 0, -kykz, coef)
    name_to_ops["d2vx_dxx"] = lambda coef: add_op(1, 1, -kx2, coef)
    name_to_ops["d2vx_dyy"] = lambda coef: add_op(1, 1, -ky2, coef)
    name_to_ops["d2vx_dzz"] = lambda coef: add_op(1, 1, -kz2, coef)
    name_to_ops["d2vx_dxdy"] = lambda coef: add_op(1, 1, -kxky, coef)
    name_to_ops["d2vx_dxdz"] = lambda coef: add_op(1, 1, -kxkz, coef)
    name_to_ops["d2vx_dydz"] = lambda coef: add_op(1, 1, -kykz, coef)
    name_to_ops["d2vy_dxx"] = lambda coef: add_op(2, 2, -kx2, coef)
    name_to_ops["d2vy_dyy"] = lambda coef: add_op(2, 2, -ky2, coef)
    name_to_ops["d2vy_dzz"] = lambda coef: add_op(2, 2, -kz2, coef)
    name_to_ops["d2vy_dxdy"] = lambda coef: add_op(2, 2, -kxky, coef)
    name_to_ops["d2vy_dxdz"] = lambda coef: add_op(2, 2, -kxkz, coef)
    name_to_ops["d2vy_dydz"] = lambda coef: add_op(2, 2, -kykz, coef)
    name_to_ops["d2vz_dxx"] = lambda coef: add_op(3, 3, -kx2, coef)
    name_to_ops["d2vz_dyy"] = lambda coef: add_op(3, 3, -ky2, coef)
    name_to_ops["d2vz_dzz"] = lambda coef: add_op(3, 3, -kz2, coef)
    name_to_ops["d2vz_dxdy"] = lambda coef: add_op(3, 3, -kxky, coef)
    name_to_ops["d2vz_dxdz"] = lambda coef: add_op(3, 3, -kxkz, coef)
    name_to_ops["d2vz_dydz"] = lambda coef: add_op(3, 3, -kykz, coef)
    name_to_ops["lap_rho"] = lambda coef: add_op(0, 0, -k2, coef)
    name_to_ops["lap_vx"] = lambda coef: add_op(1, 1, -k2, coef)
    name_to_ops["lap_vy"] = lambda coef: add_op(2, 2, -k2, coef)
    name_to_ops["lap_vz"] = lambda coef: add_op(3, 3, -k2, coef)
    def op_div_v(coef, target_idx):
        add_op(target_idx, 1, ikx, coef)
        add_op(target_idx, 2, iky, coef)
        add_op(target_idx, 3, ikz, coef)
    def op_curl_x(coef, target_idx):
        add_op(target_idx, 3, iky, coef)
        add_op(target_idx, 2, -ikz, coef)
    def op_curl_y(coef, target_idx):
        add_op(target_idx, 1, ikz, coef)
        add_op(target_idx, 3, -ikx, coef)
    def op_curl_z(coef, target_idx):
        add_op(target_idx, 2, ikx, coef)
        add_op(target_idx, 1, -iky, coef)
    key_to_idx = {"rho": 0, "v_x": 1, "v_y": 2, "v_z": 3}
    for key in ["rho", "v_x", "v_y", "v_z"]:
        eq_linear = per_eq_linear.get(key, [])
        tgt = key_to_idx[key]
        for name, coef in eq_linear:
            if name in name_to_ops:
                name_to_ops[name](coef)
            elif name == "div_v":
                op_div_v(coef, tgt)
            elif name == "curl_x":
                op_curl_x(coef, tgt)
            elif name == "curl_y":
                op_curl_y(coef, tgt)
            elif name == "curl_z":
                op_curl_z(coef, tgt)
            else:
                pass
    A_flat = A.reshape(-1, 4, 4)
    return A_flat

def compute_first_derivatives_from_hat(u_hat, wav):
    ikx = wav["ikx"]; iky = wav["iky"]; ikz = wav["ikz"]
    irho_dx = np.fft.ifftn(u_hat["rho"] * ikx, axes=(0,1,2)).real
    irho_dy = np.fft.ifftn(u_hat["rho"] * iky, axes=(0,1,2)).real
    irho_dz = np.fft.ifftn(u_hat["rho"] * ikz, axes=(0,1,2)).real
    ivx_dx = np.fft.ifftn(u_hat["v_x"] * ikx, axes=(0,1,2)).real
    ivx_dy = np.fft.ifftn(u_hat["v_x"] * iky, axes=(0,1,2)).real
    ivx_dz = np.fft.ifftn(u_hat["v_x"] * ikz, axes=(0,1,2)).real
    ivy_dx = np.fft.ifftn(u_hat["v_y"] * ikx, axes=(0,1,2)).real
    ivy_dy = np.fft.ifftn(u_hat["v_y"] * iky, axes=(0,1,2)).real
    ivy_dz = np.fft.ifftn(u_hat["v_y"] * ikz, axes=(0,1,2)).real
    ivz_dx = np.fft.ifftn(u_hat["v_z"] * ikx, axes=(0,1,2)).real
    ivz_dy = np.fft.ifftn(u_hat["v_z"] * iky, axes=(0,1,2)).real
    ivz_dz = np.fft.ifftn(u_hat["v_z"] * ikz, axes=(0,1,2)).real
    div_v = ivx_dx + ivy_dy + ivz_dz
    return {"drho_dx": irho_dx, "drho_dy": irho_dy, "drho_dz": irho_dz, "dvx_dx": ivx_dx, "dvx_dy": ivx_dy, "dvx_dz": ivx_dz, "dvy_dx": ivy_dx, "dvy_dy": ivy_dy, "dvy_dz": ivy_dz, "dvz_dx": ivz_dx, "dvz_dy": ivz_dy, "dvz_dz": ivz_dz, "div_v": div_v}

def compute_nonlinear_terms(fields, derivs, per_eq_nonlin, constants):
    rho = fields["rho"]; vx = fields["v_x"]; vy = fields["v_y"]; vz = fields["v_z"]
    drho_dx = derivs["drho_dx"]; drho_dy = derivs["drho_dy"]; drho_dz = derivs["drho_dz"]
    dvx_dx = derivs["dvx_dx"]; dvx_dy = derivs["dvx_dy"]; dvx_dz = derivs["dvx_dz"]
    dvy_dx = derivs["dvy_dx"]; dvy_dy = derivs["dvy_dy"]; dvy_dz = derivs["dvy_dz"]
    dvz_dx = derivs["dvz_dx"]; dvz_dy = derivs["dvz_dy"]; dvz_dz = derivs["dvz_dz"]
    div_v = derivs["div_v"]
    adv_rho = vx * drho_dx + vy * drho_dy + vz * drho_dz
    adv_vx = vx * dvx_dx + vy * dvx_dy + vz * dvx_dz
    adv_vy = vx * dvy_dx + vy * dvy_dy + vz * dvy_dz
    adv_vz = vx * dvz_dx + vy * dvz_dy + vz * dvz_dz
    flux_x = rho * dvx_dx + vx * drho_dx
    flux_y = rho * dvy_dy + vy * drho_dy
    flux_z = rho * dvz_dz + vz * drho_dz
    out = {}
    for key in ["rho","v_x","v_y","v_z"]:
        nl = np.zeros_like(rho, dtype=np.float64)
        const = constants.get(key, None)
        if const is not None:
            nl += const
        terms = per_eq_nonlin.get(key, [])
        for name, coef in terms:
            if name == "(v.grad)rho": nl += coef * adv_rho
            elif name == "(v.grad)vx": nl += coef * adv_vx
            elif name == "(v.grad)vy": nl += coef * adv_vy
            elif name == "(v.grad)vz": nl += coef * adv_vz
            elif name == "vx*vx": nl += coef * (vx * vx)
            elif name == "vy*vy": nl += coef * (vy * vy)
            elif name == "vz*vz": nl += coef * (vz * vz)
            elif name == "vx*vy": nl += coef * (vx * vy)
            elif name == "vx*vz": nl += coef * (vx * vz)
            elif name == "vy*vz": nl += coef * (vy * vz)
            elif name == "rho*vx": nl += coef * (rho * vx)
            elif name == "rho*vy": nl += coef * (rho * vy)
            elif name == "rho*vz": nl += coef * (rho * vz)
            elif name == "rho*div_v": nl += coef * (rho * div_v)
            elif name == "d(rho*vx)/dx": nl += coef * flux_x
            elif name == "d(rho*vy)/dy": nl += coef * flux_y
            elif name == "d(rho*vz)/dz": nl += coef * flux_z
            else: pass
        out[key] = nl
    return out

def precompute_cn_matrices(A_flat, dt):
    Nk = A_flat.shape[0]
    I = np.eye(4, dtype=np.complex128)[None, :, :].repeat(Nk, axis=0)
    M_minus = I - (dt * 0.5) * A_flat
    M_plus = I + (dt * 0.5) * A_flat
    M_inv = np.zeros_like(M_minus)
    for i in range(Nk):
        M_inv[i] = np.linalg.inv(M_minus[i])
    return M_plus, M_inv

def batched_apply(M, V):
    return np.einsum("nij,nj->ni", M, V)

def compute_rmse(a, b):
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = np.mean(diff * diff)
    return float(np.sqrt(mse))

def make_validation_figure(sim_fields_t, gt_fields_t, L, timestamp, out_dir, means_time, means_time_gt, times_list):
    keys = ["rho", "v_x", "v_y", "v_z"]
    titles = ["rho", "v_x", "v_y", "v_z"]
    Nz = sim_fields_t["rho"].shape[2]
    z_index = Nz // 2
    extent = [0.0, L, 0.0, L]
    vmins = []; vmaxs = []
    for k in keys:
        sim_slice = sim_fields_t[k][:, :, z_index]
        gt_slice = gt_fields_t[k][:, :, z_index]
        data_concat = np.concatenate([sim_slice.ravel(), gt_slice.ravel()])
        vmins.append(np.percentile(data_concat, 1.0))
        vmaxs.append(np.percentile(data_concat, 99.0))
    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(14, 18), constrained_layout=False)
    gs = gridspec.GridSpec(5, 2, figure=fig)
    axes = []
    for i in range(4):
        ax1 = fig.add_subplot(gs[i, 0])
        ax2 = fig.add_subplot(gs[i, 1])
        axes.append((ax1, ax2))
    ax_ts = fig.add_subplot(gs[4, :])
    for i, k in enumerate(keys):
        sim_slice = sim_fields_t[k][:, :, z_index]
        gt_slice = gt_fields_t[k][:, :, z_index]
        im1 = axes[i][0].imshow(sim_slice.T, origin="lower", extent=extent, cmap="viridis", vmin=vmins[i], vmax=vmaxs[i], aspect="equal")
        axes[i][0].set_title(titles[i] + " simulated at final time")
        axes[i][0].set_xlabel("x (arb. length)")
        axes[i][0].set_ylabel("y (arb. length)")
        axes[i][0].grid(True, which="both", alpha=0.3)
        cbar1 = fig.colorbar(im1, ax=axes[i][0])
        cbar1.set_label(titles[i] + " (arb. units)")
        im2 = axes[i][1].imshow(gt_slice.T, origin="lower", extent=extent, cmap="viridis", vmin=vmins[i], vmax=vmaxs[i], aspect="equal")
        axes[i][1].set_title(titles[i] + " ground truth at final time")
        axes[i][1].set_xlabel("x (arb. length)")
        axes[i][1].set_ylabel("y (arb. length)")
        axes[i][1].grid(True, which="both", alpha=0.3)
        cbar2 = fig.colorbar(im2, ax=axes[i][1])
        cbar2.set_label(titles[i] + " (arb. units)")
    t_arr = np.array(times_list, dtype=np.int64)
    colors = {"rho": "tab:red", "v_x": "tab:blue", "v_y": "tab:orange", "v_z": "tab:green"}
    for k in keys:
        ax_ts.plot(t_arr, means_time[k], label=k + " sim", color=colors[k], linestyle="-", linewidth=1.5)
        ax_ts.plot(t_arr, means_time_gt[k], label=k + " gt", color=colors[k], linestyle="--", linewidth=1.5)
    ax_ts.set_xlabel("time index")
    ax_ts.set_ylabel("spatial mean (arb. units)")
    ax_ts.set_title("Temporal evolution of spatial means (simulation vs. ground truth)")
    ax_ts.grid(True, which="both", alpha=0.3)
    ax_ts.legend(loc="best")
    plt.tight_layout()
    filepath = os.path.join(out_dir, "validation_1_" + timestamp + ".png")
    plt.savefig(filepath, dpi=300)
    plt.close(fig)
    return filepath

def make_rmse_figure(times_list, rmse_series, timestamp, out_dir):
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), constrained_layout=False)
    colors = {"rho": "tab:red", "v_x": "tab:blue", "v_y": "tab:orange", "v_z": "tab:green"}
    t_arr = np.array(times_list, dtype=np.int64)
    for k in ["rho","v_x","v_y","v_z"]:
        ax.plot(t_arr, rmse_series[k], label=k, color=colors[k], linewidth=1.8)
    ax.set_xlabel("time index")
    ax.set_ylabel("RMSE (arb. units)")
    ax.set_title("Temporal evolution of RMSE")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")
    plt.tight_layout()
    filepath = os.path.join(out_dir, "rmse_1_" + timestamp + ".png")
    plt.savefig(filepath, dpi=300)
    plt.close(fig)
    return filepath

if __name__ == '__main__':
    np.set_printoptions(suppress=True, linewidth=200, precision=6)
    data_dir = "data/"
    try:
        theta_path = load_latest_file_by_pattern(os.path.join(data_dir, "theta_library_step3_*.npz"))
        refined_path = load_latest_file_by_pattern(os.path.join(data_dir, "refined_equations_step5_*.npz"))
        step2_path = load_latest_file_by_pattern(os.path.join(data_dir, "derivatives_fields_step2_*.npz"))
        vars_path = load_latest_file_by_pattern(os.path.join(data_dir, "variables_separated_*.npz"))
    except Exception as e:
        print("File loading error: " + str(e))
        sys.exit(1)
    theta_data = np.load(theta_path, allow_pickle=True)
    term_names_arr = theta_data["term_names"]
    term_names = [str(s) for s in term_names_arr.tolist()]
    stride = int(theta_data["stride"])
    refined = np.load(refined_path, allow_pickle=True)
    term_to_index = {}
    for i, n in enumerate(term_names):
        term_to_index[n] = i
    term_names_rebuilt, col_norms = rebuild_library_column_norms(step2_path, stride)
    if len(term_names_rebuilt) != len(term_names):
        print("Mismatch in term names length between Step 3 and rebuild.")
        sys.exit(1)
    for a, b in zip(term_names, term_names_rebuilt):
        if a != b:
            print("Term name mismatch: " + a + " vs " + b)
            sys.exit(1)
    term_to_norm = {}
    for i, n in enumerate(term_names):
        term_to_norm[n] = float(col_norms[i])
    with np.load(vars_path) as npz:
        vx_all = np.array(npz["vx"], dtype=np.float64)
        vy_all = np.array(npz["vy"], dtype=np.float64)
        vz_all = np.array(npz["vz"], dtype=np.float64)
        rho_all = np.array(npz["rho"], dtype=np.float64)
    T, Nx_full, Ny_full, Nz_full = vx_all.shape
    L = 1.0
    sx = stride
    sy = stride
    sz = stride
    Nx = Nx_full // sx
    Ny = Ny_full // sy
    Nz = Nz_full // sz
    times_eval = list(range(1, 9))
    rho_gt = rho_all[times_eval, ::sx, ::sy, ::sz]
    vx_gt = vx_all[times_eval, ::sx, ::sy, ::sz]
    vy_gt = vy_all[times_eval, ::sx, ::sy, ::sz]
    vz_gt = vz_all[times_eval, ::sx, ::sy, ::sz]
    fields = {"rho": rho_all[1, ::sx, ::sy, ::sz].copy(), "v_x": vx_all[1, ::sx, ::sy, ::sz].copy(), "v_y": vy_all[1, ::sx, ::sy, ::sz].copy(), "v_z": vz_all[1, ::sx, ::sy, ::sz].copy()}
    wav = build_wavenumbers(Nx, Ny, Nz, L)
    per_eq_info = {}
    constants = {}
    for key in ["rho","v_x","v_y","v_z"]:
        active_names = refined[key + "_active_names"].tolist() if (key + "_active_names") in refined.files else []
        active_coefs = refined[key + "_ols_coeffs"] if (key + "_ols_coeffs") in refined.files else np.array([], dtype=np.float64)
        cat = categorize_terms(active_names, active_coefs, term_to_norm)
        per_eq_info[key] = cat
        constants[key] = cat["constant"]
    per_eq_linear = {k: per_eq_info[k]["linear"] for k in per_eq_info.keys()}
    per_eq_nonlinear = {k: per_eq_info[k]["nonlinear"] for k in per_eq_info.keys()}
    A_flat = build_linear_operator_matrices(Nx, Ny, Nz, wav, per_eq_linear)
    N_substeps_per_unit = 20
    dt = 1.0 / float(N_substeps_per_unit)
    try:
        M_plus, M_inv = precompute_cn_matrices(A_flat, dt)
    except Exception as e:
        print("Matrix precomputation failed: " + str(e))
        sys.exit(1)
    Nk = A_flat.shape[0]
    def pack_U_hat(u_hat_dict):
        return np.stack([u_hat_dict["rho"].ravel(), u_hat_dict["v_x"].ravel(), u_hat_dict["v_y"].ravel(), u_hat_dict["v_z"].ravel()], axis=1)
    def unpack_U_hat(U_flat):
        shape = (Nx, Ny, Nz)
        rho_hat = U_flat[:, 0].reshape(shape)
        vx_hat = U_flat[:, 1].reshape(shape)
        vy_hat = U_flat[:, 2].reshape(shape)
        vz_hat = U_flat[:, 3].reshape(shape)
        return {"rho": rho_hat, "v_x": vx_hat, "v_y": vy_hat, "v_z": vz_hat}
    means_sim = {"rho": [], "v_x": [], "v_y": [], "v_z": []}
    means_gt = {"rho": [], "v_x": [], "v_y": [], "v_z": []}
    rmse_series = {"rho": [], "v_x": [], "v_y": [], "v_z": []}
    current_time_index = 1
    initial_gt = {"rho": rho_gt[0], "v_x": vx_gt[0], "v_y": vy_gt[0], "v_z": vz_gt[0]}
    for k in ["rho","v_x","v_y","v_z"]:
        means_sim[k].append(float(np.mean(fields[k])))
        means_gt[k].append(float(np.mean(initial_gt[k])))
        rmse_series[k].append(compute_rmse(fields[k], initial_gt[k]))
    total_units = 7
    for unit in range(total_units):
        for step in range(N_substeps_per_unit):
            u_hat = {"rho": np.fft.fftn(fields["rho"], axes=(0,1,2)), "v_x": np.fft.fftn(fields["v_x"], axes=(0,1,2)), "v_y": np.fft.fftn(fields["v_y"], axes=(0,1,2)), "v_z": np.fft.fftn(fields["v_z"], axes=(0,1,2))}
            derivs = compute_first_derivatives_from_hat(u_hat, wav)
            nl_real = compute_nonlinear_terms(fields, derivs, per_eq_nonlinear, constants)
            nl_hat = {"rho": np.fft.fftn(nl_real["rho"], axes=(0,1,2)), "v_x": np.fft.fftn(nl_real["v_x"], axes=(0,1,2)), "v_y": np.fft.fftn(nl_real["v_y"], axes=(0,1,2)), "v_z": np.fft.fftn(nl_real["v_z"], axes=(0,1,2))}
            U_flat = pack_U_hat(u_hat)
            N_flat = pack_U_hat(nl_hat)
            RHS = batched_apply(M_plus, U_flat) + dt * N_flat
            U_new = batched_apply(M_inv, RHS)
            uh = unpack_U_hat(U_new)
            fields["rho"] = np.fft.ifftn(uh["rho"], axes=(0,1,2)).real
            fields["v_x"] = np.fft.ifftn(uh["v_x"], axes=(0,1,2)).real
            fields["v_y"] = np.fft.ifftn(uh["v_y"], axes=(0,1,2)).real
            fields["v_z"] = np.fft.ifftn(uh["v_z"], axes=(0,1,2)).real
        current_time_index += 1
        idx = current_time_index - 1
        gt_now = {"rho": rho_gt[idx - 1], "v_x": vx_gt[idx - 1], "v_y": vy_gt[idx - 1], "v_z": vz_gt[idx - 1]}
        for k in ["rho","v_x","v_y","v_z"]:
            means_sim[k].append(float(np.mean(fields[k])))
            means_gt[k].append(float(np.mean(gt_now[k])))
            rmse_series[k].append(compute_rmse(fields[k], gt_now[k]))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_gt = {"rho": rho_gt[-1], "v_x": vx_gt[-1], "v_y": vy_gt[-1], "v_z": vz_gt[-1]}
    fig_path = make_validation_figure(fields, final_gt, L, timestamp, data_dir, means_sim, means_gt, times_eval)
    print(fig_path)
    rmse_fig_path = make_rmse_figure(times_eval, rmse_series, timestamp, data_dir)
    print(rmse_fig_path)
    print("Simulation configuration:")
    print("  Grid size (Nx, Ny, Nz): " + str((Nx, Ny, Nz)) + " ; stride: " + str(stride))
    print("  Time step per unit: " + str(N_substeps_per_unit) + " substeps ; dt: " + str(dt) + " ; total steps: " + str(total_units * N_substeps_per_unit))
    print("Final RMSE at time index 8:")
    print("  rho: " + str(rmse_series["rho"][-1]))
    print("  v_x: " + str(rmse_series["v_x"][-1]))
    print("  v_y: " + str(rmse_series["v_y"][-1]))
    print("  v_z: " + str(rmse_series["v_z"][-1]))
    def series_to_str(times, vals):
        parts = []
        for t, v in zip(times, vals):
            parts.append("(" + str(t) + ", " + str(v) + ")")
        return "[" + ", ".join(parts) + "]"
    print("RMSE temporal evolution (time index, RMSE):")
    print("  rho: " + series_to_str(times_eval, rmse_series["rho"]))
    print("  v_x: " + series_to_str(times_eval, rmse_series["v_x"]))
    print("  v_y: " + series_to_str(times_eval, rmse_series["v_y"]))
    print("  v_z: " + series_to_str(times_eval, rmse_series["v_z"]))
    print("Spatial means at t=1 (gt vs sim) and t=8 (gt vs sim):")
    print("  rho: t=1 -> gt " + str(means_gt["rho"][0]) + " ; sim " + str(means_sim["rho"][0]) + " ; t=8 -> gt " + str(means_gt["rho"][-1]) + " ; sim " + str(means_sim["rho"][-1]))
    print("  v_x: t=1 -> gt " + str(means_gt["v_x"][0]) + " ; sim " + str(means_sim["v_x"][0]) + " ; t=8 -> gt " + str(means_gt["v_x"][-1]) + " ; sim " + str(means_sim["v_x"][-1]))
    print("  v_y: t=1 -> gt " + str(means_gt["v_y"][0]) + " ; sim " + str(means_sim["v_y"][0]) + " ; t=8 -> gt " + str(means_gt["v_y"][-1]) + " ; sim " + str(means_sim["v_y"][-1]))
    print("  v_z: t=1 -> gt " + str(means_gt["v_z"][0]) + " ; sim " + str(means_sim["v_z"][0]) + " ; t=8 -> gt " + str(means_gt["v_z"][-1]) + " ; sim " + str(means_sim["v_z"][-1]))