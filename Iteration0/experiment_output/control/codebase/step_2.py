# filename: codebase/step_2.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
from datetime import datetime
import glob
import os
import time

def load_latest_separated_variables(data_dir, fallback_raw_path):
    pattern = os.path.join(data_dir, "variables_separated_*.npz")
    files = glob.glob(pattern)
    if len(files) > 0:
        latest = max(files, key=os.path.getmtime)
        with np.load(latest) as npz:
            vx = np.array(npz["vx"], dtype=np.float32)
            vy = np.array(npz["vy"], dtype=np.float32)
            vz = np.array(npz["vz"], dtype=np.float32)
            rho = np.array(npz["rho"], dtype=np.float32)
        print("Loaded separated variables from " + latest)
        return vx, vy, vz, rho
    data = np.load(fallback_raw_path)
    if data.ndim != 5 or data.shape[1] != 4:
        raise ValueError("Raw data must have shape (T, 4, Nx, Ny, Nz). Found shape " + str(data.shape))
    vx = np.array(data[:, 0, ...], dtype=np.float32)
    vy = np.array(data[:, 1, ...], dtype=np.float32)
    vz = np.array(data[:, 2, ...], dtype=np.float32)
    rho = np.array(data[:, 3, ...], dtype=np.float32)
    print("Loaded raw system data from " + fallback_raw_path + " and separated variables.")
    return vx, vy, vz, rho

def central_temporal_derivative(arr):
    if arr.shape[0] < 3:
        raise ValueError("Temporal derivative requires at least 3 time slices; got " + str(arr.shape[0]))
    ddt64 = (arr[2:].astype(np.float64) - arr[:-2].astype(np.float64)) * 0.5
    return ddt64.astype(np.float32)

def build_wavenumbers(Nx, Ny, Nz, L):
    dx = L / float(Nx)
    dy = L / float(Ny)
    dz = L / float(Nz)
    kx_1d = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky_1d = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)
    kz_1d = 2.0 * np.pi * np.fft.fftfreq(Nz, d=dz)
    kx, ky, kz = np.meshgrid(kx_1d, ky_1d, kz_1d, indexing="ij")
    return kx, ky, kz

def spectral_derivatives_field(f, kx, ky, kz):
    Nt = f.shape[0]
    F = np.fft.fftn(f.astype(np.float64), axes=(1, 2, 3))
    ikx = 1j * kx
    iky = 1j * ky
    ikz = 1j * kz
    kx2 = kx * kx
    ky2 = ky * ky
    kz2 = kz * kz
    k2 = kx2 + ky2 + kz2
    dF_dx = F * ikx
    dF_dy = F * iky
    dF_dz = F * ikz
    dF_dxx = F * (-kx2)
    dF_dyy = F * (-ky2)
    dF_dzz = F * (-kz2)
    dF_dxdy = F * (-(kx * ky))
    dF_dxdz = F * (-(kx * kz))
    dF_dydz = F * (-(ky * kz))
    dF_lap = F * (-k2)
    dx = np.fft.ifftn(dF_dx, axes=(1, 2, 3)).real.astype(np.float32)
    dy = np.fft.ifftn(dF_dy, axes=(1, 2, 3)).real.astype(np.float32)
    dz = np.fft.ifftn(dF_dz, axes=(1, 2, 3)).real.astype(np.float32)
    dxx = np.fft.ifftn(dF_dxx, axes=(1, 2, 3)).real.astype(np.float32)
    dyy = np.fft.ifftn(dF_dyy, axes=(1, 2, 3)).real.astype(np.float32)
    dzz = np.fft.ifftn(dF_dzz, axes=(1, 2, 3)).real.astype(np.float32)
    dxdy = np.fft.ifftn(dF_dxdy, axes=(1, 2, 3)).real.astype(np.float32)
    dxdz = np.fft.ifftn(dF_dxdz, axes=(1, 2, 3)).real.astype(np.float32)
    dydz = np.fft.ifftn(dF_dydz, axes=(1, 2, 3)).real.astype(np.float32)
    lap = np.fft.ifftn(dF_lap, axes=(1, 2, 3)).real.astype(np.float32)
    d1 = {"dx": dx, "dy": dy, "dz": dz}
    d2 = {"dxx": dxx, "dyy": dyy, "dzz": dzz, "dxdy": dxdy, "dxdz": dxdz, "dydz": dydz}
    return d1, d2, lap

def stats_summary(arr):
    return {"min": float(np.min(arr)), "max": float(np.max(arr)), "mean": float(np.mean(arr)), "std": float(np.std(arr))}

if __name__ == '__main__':
    data_dir = "data/"
    raw_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Brandeis/Fluids/data/system.npy"
    vx, vy, vz, rho = load_latest_separated_variables(data_dir, raw_path)
    T, Nx, Ny, Nz = vx.shape
    L = 1.0
    dx = L / float(Nx)
    dt_effective = 1.0
    dvx_dt = central_temporal_derivative(vx)
    dvy_dt = central_temporal_derivative(vy)
    dvz_dt = central_temporal_derivative(vz)
    drho_dt = central_temporal_derivative(rho)
    vx_c = vx[1:-1].astype(np.float32)
    vy_c = vy[1:-1].astype(np.float32)
    vz_c = vz[1:-1].astype(np.float32)
    rho_c = rho[1:-1].astype(np.float32)
    kx, ky, kz = build_wavenumbers(Nx, Ny, Nz, L)
    rho_d1, rho_d2, rho_lap = spectral_derivatives_field(rho_c, kx, ky, kz)
    vx_d1, vx_d2, vx_lap = spectral_derivatives_field(vx_c, kx, ky, kz)
    vy_d1, vy_d2, vy_lap = spectral_derivatives_field(vy_c, kx, ky, kz)
    vz_d1, vz_d2, vz_lap = spectral_derivatives_field(vz_c, kx, ky, kz)
    div_v = (vx_d1["dx"] + vy_d1["dy"] + vz_d1["dz"]).astype(np.float32)
    curl_x = (vz_d1["dy"] - vy_d1["dz"]).astype(np.float32)
    curl_y = (vx_d1["dz"] - vz_d1["dx"]).astype(np.float32)
    curl_z = (vy_d1["dx"] - vx_d1["dy"]).astype(np.float32)
    curl_mag = np.sqrt(curl_x.astype(np.float64) ** 2 + curl_y.astype(np.float64) ** 2 + curl_z.astype(np.float64) ** 2).astype(np.float32)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(data_dir, "derivatives_fields_step2_" + timestamp + ".npz")
    np.savez_compressed(out_path, L=np.array(L, dtype=np.float32), dx=np.array(dx, dtype=np.float32), dt_effective=np.array(dt_effective, dtype=np.float32), time_indices_used=np.arange(1, T - 1, dtype=np.int32), vx_c=vx_c, vy_c=vy_c, vz_c=vz_c, rho_c=rho_c, dvx_dt=dvx_dt, dvy_dt=dvy_dt, dvz_dt=dvz_dt, drho_dt=drho_dt, drho_dx=rho_d1["dx"], drho_dy=rho_d1["dy"], drho_dz=rho_d1["dz"], d2rho_dxx=rho_d2["dxx"], d2rho_dyy=rho_d2["dyy"], d2rho_dzz=rho_d2["dzz"], d2rho_dxdy=rho_d2["dxdy"], d2rho_dxdz=rho_d2["dxdz"], d2rho_dydz=rho_d2["dydz"], lap_rho=rho_lap, dvx_dx=vx_d1["dx"], dvx_dy=vx_d1["dy"], dvx_dz=vx_d1["dz"], d2vx_dxx=vx_d2["dxx"], d2vx_dyy=vx_d2["dyy"], d2vx_dzz=vx_d2["dzz"], d2vx_dxdy=vx_d2["dxdy"], d2vx_dxdz=vx_d2["dxdz"], d2vx_dydz=vx_d2["dydz"], lap_vx=vx_lap, dvy_dx=vy_d1["dx"], dvy_dy=vy_d1["dy"], dvy_dz=vy_d1["dz"], d2vy_dxx=vy_d2["dxx"], d2vy_dyy=vy_d2["dyy"], d2vy_dzz=vy_d2["dzz"], d2vy_dxdy=vy_d2["dxdy"], d2vy_dxdz=vy_d2["dxdz"], d2vy_dydz=vy_d2["dydz"], lap_vy=vy_lap, dvz_dx=vz_d1["dx"], dvz_dy=vz_d1["dy"], dvz_dz=vz_d1["dz"], d2vz_dxx=vz_d2["dxx"], d2vz_dyy=vz_d2["dyy"], d2vz_dzz=vz_d2["dzz"], d2vz_dxdy=vz_d2["dxdy"], d2vz_dxdz=vz_d2["dxdz"], d2vz_dydz=vz_d2["dydz"], lap_vz=vz_lap, div_v=div_v, curl_x=curl_x, curl_y=curl_y, curl_z=curl_z)
    print("Derivatives and central-slice fields saved to " + out_path)
    print("Grid size (Nx, Ny, Nz): " + str((Nx, Ny, Nz)) + ", L: " + str(L) + ", dx: " + str(dx))
    print("Time slices used for derivatives (indices in original data): 1.." + str(T - 2) + " (count " + str(T - 2) + ")")
    print("Temporal derivative stats:")
    print("  dvx_dt -> " + str(stats_summary(dvx_dt)))
    print("  dvy_dt -> " + str(stats_summary(dvy_dt)))
    print("  dvz_dt -> " + str(stats_summary(dvz_dt)))
    print("  drho_dt -> " + str(stats_summary(drho_dt)))
    print("Key spatial field stats over interior time slices:")
    print("  div_v -> " + str(stats_summary(div_v)))
    print("  lap_vx -> " + str(stats_summary(vx_lap)))
    print("  lap_vy -> " + str(stats_summary(vy_lap)))
    print("  lap_vz -> " + str(stats_summary(vz_lap)))
    print("  lap_rho -> " + str(stats_summary(rho_lap)))
    print("  |curl(v)| -> " + str(stats_summary(curl_mag)))