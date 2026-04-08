# filename: codebase/step_1.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt
from datetime import datetime

def load_system_data(path):
    data = np.load(path, mmap_mode=None)
    shape = data.shape
    if len(shape) != 5:
        raise ValueError("Data must be 5D with shape (T, 4, Nx, Ny, Nz); got shape " + str(shape))
    T, vars_n, Nx, Ny, Nz = shape
    if vars_n != 4:
        raise ValueError("Second axis must have size 4 corresponding to v_x, v_y, v_z, rho; got " + str(vars_n))
    return data, T, vars_n, Nx, Ny, Nz

def separate_variables(data):
    vx = data[:, 0, ...]
    vy = data[:, 1, ...]
    vz = data[:, 2, ...]
    rho = data[:, 3, ...]
    return vx, vy, vz, rho

def compute_spatial_stats(vx, vy, vz, rho):
    T = vx.shape[0]
    means = np.zeros((T, 4), dtype=np.float64)
    stds = np.zeros((T, 4), dtype=np.float64)
    for t in range(T):
        means[t, 0] = np.mean(vx[t])
        means[t, 1] = np.mean(vy[t])
        means[t, 2] = np.mean(vz[t])
        means[t, 3] = np.mean(rho[t])
        stds[t, 0] = np.std(vx[t])
        stds[t, 1] = np.std(vy[t])
        stds[t, 2] = np.std(vz[t])
        stds[t, 3] = np.std(rho[t])
    return means, stds

def heatmap_grid_central_slices(vx, vy, vz, rho, times, z_index, L, filename, cmap):
    vars_list = [rho, vx, vy, vz]
    var_names = ["rho", "v_x", "v_y", "v_z"]
    extent = [0.0, L, 0.0, L]
    all_planes = []
    for i in range(4):
        planes = []
        for t in times:
            planes.append(vars_list[i][t, :, :, z_index])
        all_planes.append(np.concatenate([p.ravel() for p in planes]))
    vmins = []
    vmaxs = []
    for i in range(4):
        vmins.append(np.percentile(all_planes[i], 1.0))
        vmaxs.append(np.percentile(all_planes[i], 99.0))
    fig, axes = plt.subplots(len(times), 4, figsize=(16, 12), constrained_layout=False)
    if len(times) == 1:
        axes = np.expand_dims(axes, axis=0)
    for i, t in enumerate(times):
        for j in range(4):
            ax = axes[i, j]
            data2d = vars_list[j][t, :, :, z_index]
            im = ax.imshow(data2d.T, origin="lower", extent=extent, cmap=cmap, vmin=vmins[j], vmax=vmaxs[j], aspect="equal")
            ax.set_title(var_names[j] + " at t=" + str(t) + ", z=" + str(z_index))
            ax.set_xlabel("x (arb. length)")
            ax.set_ylabel("y (arb. length)")
            ax.grid(True, which="both", alpha=0.2)
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label(var_names[j] + " (arb. units)")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)

def time_stats_plot(means, stds, filename):
    T = means.shape[0]
    t = np.arange(T)
    labels = ["v_x", "v_y", "v_z", "rho"]
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=False)
    for i in range(4):
        axes[0].plot(t, means[:, i], label=labels[i], color=colors[i], linewidth=1.5)
    axes[0].set_xlabel("time index")
    axes[0].set_ylabel("spatial mean (arb. units)")
    axes[0].set_title("Temporal evolution of spatial means")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(loc="best")
    for i in range(4):
        axes[1].plot(t, stds[:, i], label=labels[i], color=colors[i], linewidth=1.5)
    axes[1].set_xlabel("time index")
    axes[1].set_ylabel("spatial std (arb. units)")
    axes[1].set_title("Temporal evolution of spatial standard deviations")
    axes[1].grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)

def histograms_at_time(vx, vy, vz, rho, time_index, filename):
    vars_list = [rho, vx, vy, vz]
    var_names = ["rho", "v_x", "v_y", "v_z"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=False)
    axes = axes.ravel()
    for i in range(4):
        ax = axes[i]
        values = vars_list[i][time_index].ravel()
        finite_mask = np.isfinite(values)
        values = values[finite_mask]
        ax.hist(values, bins=100, color="tab:blue", alpha=0.75)
        ax.set_yscale("log")
        ax.set_xlabel(var_names[i] + " (arb. units)")
        ax.set_ylabel("count")
        ax.set_title(var_names[i] + " histogram at t=" + str(time_index))
        ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)

def quiver_with_density_contours(vx, vy, rho, time_index, z_index, L, filename, step):
    Nx = vx.shape[1]
    Ny = vx.shape[2]
    x = np.linspace(0.0, L, Nx, endpoint=False)
    y = np.linspace(0.0, L, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")
    vx_slice = vx[time_index, :, :, z_index]
    vy_slice = vy[time_index, :, :, z_index]
    rho_slice = rho[time_index, :, :, z_index]
    fig, ax = plt.subplots(1, 1, figsize=(10, 8), constrained_layout=False)
    cs = ax.contour(X, Y, rho_slice, levels=10, cmap="viridis")
    cbar = fig.colorbar(cs, ax=ax)
    cbar.set_label("rho (arb. units)")
    ax.quiver(X[::step, ::step], Y[::step, ::step], vx_slice[::step, ::step], vy_slice[::step, ::step], color="k", scale=None, width=0.0025)
    ax.set_xlabel("x (arb. length)")
    ax.set_ylabel("y (arb. length)")
    ax.set_title("Velocity field with density contours at t=" + str(time_index))
    ax.set_xlim(0.0, L)
    ax.set_ylim(0.0, L)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close(fig)

def save_separated_variables(vx, vy, vz, rho, filepath):
    np.savez_compressed(filepath, vx=vx, vy=vy, vz=vz, rho=rho)

if __name__ == '__main__':
    input_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Brandeis/Fluids/data/system.npy"
    data, T, vars_n, Nx, Ny, Nz = load_system_data(input_path)
    vx, vy, vz, rho = separate_variables(data)
    L = 1.0
    dx = L / float(Nx)
    np.set_printoptions(suppress=True, linewidth=200, precision=6)
    means, stds = compute_spatial_stats(vx, vy, vz, rho)
    print("Data shape (T, V, Nx, Ny, Nz): " + str((T, vars_n, Nx, Ny, Nz)))
    print("Spatial means vs time (columns: v_x, v_y, v_z, rho):\n" + str(means))
    print("Spatial standard deviations vs time (columns: v_x, v_y, v_z, rho):\n" + str(stds))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = "data/"
    z_index = Nz // 2
    times_to_plot = [0, 4, T - 1]
    heatmap_path = os.path.join(out_dir, "heatmaps_central_slices_" + timestamp + ".png")
    heatmap_grid_central_slices(vx, vy, vz, rho, times_to_plot, z_index, L, heatmap_path, "viridis")
    print(heatmap_path)
    stats_path = os.path.join(out_dir, "temporal_stats_" + timestamp + ".png")
    time_stats_plot(means, stds, stats_path)
    print(stats_path)
    hist_path = os.path.join(out_dir, "histograms_t4_" + timestamp + ".png")
    histograms_at_time(vx, vy, vz, rho, times_to_plot[1], hist_path)
    print(hist_path)
    quiver_path = os.path.join(out_dir, "quiver_density_t4_" + timestamp + ".png")
    quiver_with_density_contours(vx, vy, rho, times_to_plot[1], z_index, L, quiver_path, step=4)
    print(quiver_path)
    save_path = os.path.join(out_dir, "variables_separated_" + timestamp + ".npz")
    save_separated_variables(vx, vy, vz, rho, save_path)
    print("Separated variables saved to " + save_path)