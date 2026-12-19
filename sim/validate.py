"""Validation suite for the R1 Quadrotor & Fault Simulator.

Run via:
    python -m sim.validate

Saves diagnostic plots to results/sim_validation/ using the headless Agg backend.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.params import QuadParams
from sim.plant import QuadrotorPlant
from sim.controller import CascadedPIDController
from sim.wind import WindModel
from sim.trajectories import get_reference
from sim.faults import fault_gamma


OUT_DIR = os.path.join("results", "sim_validation")


def test1_open_loop_physics() -> None:
    print("=" * 72)
    print("TEST 1: Open-Loop Physics & Allocation Matrix Verification")
    print("=" * 72)

    P = QuadParams()
    M = P.M()
    M_inv = P.M_inv()

    rank_M = int(np.linalg.matrix_rank(M))
    det_M = float(np.linalg.det(M))
    det_expected = -8.0 * (P.l ** 2) * P.c_tau
    inv_err = float(np.max(np.abs(M @ M_inv - np.eye(4))))

    print(f"  rank(M)      = {rank_M} (expected 4)")
    print(f"  det(M)       = {det_M:.10f} (expected -8*l^2*c_tau = {det_expected:.10f})")
    print(f"  |M@M_inv-I|  = {inv_err:.3e}")

    assert rank_M == 4, f"Expected rank 4, got {rank_M}"
    assert np.isclose(det_M, det_expected, rtol=1e-12, atol=1e-15), (
        f"det(M) mismatch: {det_M} vs {det_expected}"
    )
    assert inv_err < 1e-12, f"M_inv error too large: {inv_err}"

    # Free-fall physics (u = 0, zero initial motor thrust):
    # 1a. Zero-drag free-fall: z(t) = z0 - 0.5*g*t^2, vz(t) = -g*t, a_b = [0, 0, 0]
    P_nodrag = QuadParams(kd=0.0)
    plant_ff0 = QuadrotorPlant(P_nodrag, seed=0, noise_scale=0.0)
    plant_ff0.T[:] = 0.0
    x = plant_ff0.initial_state(z0=10.0)
    dt = 0.01
    T_ff = 1.0
    n_ff = int(round(T_ff / dt))
    for _ in range(n_ff):
        x, imu, crashed = plant_ff0.step(x, np.zeros(4), np.ones(4), np.zeros(3), dt)
        assert not crashed
    z_exact_nodrag = 10.0 - 0.5 * P_nodrag.g * (T_ff ** 2)
    vz_exact_nodrag = -P_nodrag.g * T_ff
    err_z0 = abs(x[2] - z_exact_nodrag)
    err_vz0 = abs(x[5] - vz_exact_nodrag)
    err_az0 = abs(imu[2] - 0.0)
    print(
        f"  Free-fall (kd=0, 1.0s): z={x[2]:.6f} m (err={err_z0:.2e}), "
        f"vz={x[5]:.6f} m/s (err={err_vz0:.2e}), az_imu={imu[2]:.2e}"
    )
    assert err_z0 < 1e-10 and err_vz0 < 1e-10 and err_az0 < 1e-12

    # 1b. Nominal-drag free-fall: exact analytical solution with linear drag kd
    plant_ff = QuadrotorPlant(P, seed=0, noise_scale=0.0)
    plant_ff.T[:] = 0.0
    x = plant_ff.initial_state(z0=10.0)
    for _ in range(n_ff):
        x, imu, crashed = plant_ff.step(x, np.zeros(4), np.ones(4), np.zeros(3), dt)
        assert not crashed
    vt = P.m * P.g / P.kd
    lam = P.kd / P.m
    vz_exact = -vt * (1.0 - np.exp(-lam * T_ff))
    z_exact = 10.0 - vt * T_ff + (vt / lam) * (1.0 - np.exp(-lam * T_ff))
    az_exact = -(P.kd / P.m) * vz_exact
    err_z = abs(x[2] - z_exact)
    err_vz = abs(x[5] - vz_exact)
    err_az = abs(imu[2] - az_exact)
    print(
        f"  Free-fall (kd={P.kd}, 1.0s): z={x[2]:.6f} m (err={err_z:.2e}), "
        f"vz={x[5]:.6f} m/s (err={err_vz:.2e}), az_imu={imu[2]:.6f} (err={err_az:.2e})"
    )
    assert err_z < 1e-8 and err_vz < 1e-8 and err_az < 1e-8

    # Exact noiseless hover equilibrium
    plant_hov = QuadrotorPlant(P, seed=0, noise_scale=0.0)
    x = plant_hov.initial_state(z0=1.0)
    u_hov = np.full(4, P.hover_thrust, dtype=float)
    for _ in range(200):
        x, imu, crashed = plant_hov.step(x, u_hov, np.ones(4), np.zeros(3), dt)
        assert not crashed
    pos_err = float(np.linalg.norm(x[0:3] - np.array([0.0, 0.0, 1.0])))
    vel_err = float(np.linalg.norm(x[3:6]))
    att_err = float(np.linalg.norm(x[6:12]))
    az_err = abs(imu[2] - P.g)
    print(
        f"  Noiseless hover (2.0s): pos_err={pos_err:.2e}, vel_err={vel_err:.2e}, "
        f"att/rate_err={att_err:.2e}, |az - g|={az_err:.2e}"
    )
    assert pos_err < 1e-12 and vel_err < 1e-12 and att_err < 1e-12 and az_err < 1e-12
    assert np.allclose(imu, np.array([0.0, 0.0, P.g, 0.0, 0.0, 0.0]), atol=1e-12)

    # Per-motor fault sensitivity signs (da_z, dp, dq, dr) for Motors 1..4
    expected_signs = {
        1: (-1, +1, +1, -1),  # FR (CCW)
        2: (-1, -1, +1, +1),  # FL (CW)
        3: (-1, -1, -1, -1),  # BL (CCW)
        4: (-1, +1, -1, +1),  # BR (CW)
    }
    print("  Per-motor LOE (gamma_i=0.5) sensitivity signs (da_z, dp, dq, dr):")
    for m_idx in (1, 2, 3, 4):
        plant_f = QuadrotorPlant(P, seed=0, noise_scale=0.0)
        x0 = plant_f.initial_state(z0=1.0)
        g_vec = fault_gamma(t=1.0, motor=m_idx, severity=0.5, t_f=0.0, fault_type="step")
        x1, imu1, _ = plant_f.step(x0, u_hov, g_vec, np.zeros(3), dt)
        da_z = imu1[2] - P.g
        dp, dq, dr = imu1[3], imu1[4], imu1[5]
        signs = tuple(int(np.sign(val)) for val in (da_z, dp, dq, dr))
        sym = tuple("+" if s > 0 else "-" for s in signs)
        print(
            f"    Motor {m_idx}: da_z={da_z:+.4f}, dp={dp:+.4f}, dq={dq:+.4f}, dr={dr:+.4f} "
            f"-> signs {sym} (expected {expected_signs[m_idx]})"
        )
        assert signs == expected_signs[m_idx], (
            f"Motor {m_idx} sign mismatch: got {signs}, expected {expected_signs[m_idx]}"
        )
    print("  [PASS] Test 1 passed.\n")


def _step_metrics(t: np.ndarray, y: np.ndarray, y0: float, y_ref: float, t_step: float):
    """Compute 2% settling time (after t_step), overshoot %, and steady-state error."""
    mask = t >= t_step
    t_rel = t[mask] - t_step
    y_post = y[mask]
    delta = y_ref - y0
    if abs(delta) < 1e-9:
        return 0.0, 0.0, abs(float(y_post[-1] - y_ref))

    # Overshoot %
    if delta > 0:
        peak = float(np.max(y_post))
        overshoot_pct = max(0.0, (peak - y_ref) / abs(delta) * 100.0)
    else:
        trough = float(np.min(y_post))
        overshoot_pct = max(0.0, (y_ref - trough) / abs(delta) * 100.0)

    # 2% settling time: last time |y - y_ref| > 0.02 * |delta|
    band = 0.02 * abs(delta)
    outside = np.where(np.abs(y_post - y_ref) > band)[0]
    if len(outside) == 0:
        t_settle = 0.0
    elif outside[-1] == len(y_post) - 1:
        t_settle = float("nan")
    else:
        t_settle = float(t_rel[outside[-1] + 1])

    ss_err = float(abs(np.mean(y_post[-50:]) - y_ref))
    return t_settle, overshoot_pct, ss_err


def test2_closed_loop_hover_and_step() -> None:
    print("=" * 72)
    print("TEST 2: Closed-Loop Hover & 3D Step Response")
    print("=" * 72)

    P = QuadParams()
    dt = 0.01

    # 2a. Hover check (nominal sensor noise, 5 s)
    plant_h = QuadrotorPlant(P, seed=0, noise_scale=1.0)
    ctrl_h = CascadedPIDController(P, dt=dt)
    x = plant_h.initial_state(z0=1.0)
    hov_errs = []
    for k in range(500):
        ref = get_reference("hover", k * dt, z0=1.0)
        u = ctrl_h.act(x, ref)
        x, _, crashed = plant_h.step(x, u, np.ones(4), np.zeros(3), dt)
        assert not crashed, "Crashed during hover!"
        hov_errs.append(np.linalg.norm(x[0:3] - ref["pos"]))
    print(f"  Hover (5.0s): max 3D pos err = {max(hov_errs):.3e} m, crashed = False")

    # 2b. 3D Step response: [0, 0, 1.0] -> [1.0, -1.0, 1.5] at t = 0.5 s
    t_step = 0.5
    target = (1.0, -1.0, 1.5)
    T_end = 6.0
    n = int(round(T_end / dt))

    plant = QuadrotorPlant(P, seed=0, noise_scale=0.0)
    ctrl = CascadedPIDController(P, dt=dt)
    x = plant.initial_state(z0=1.0)

    T_arr = np.zeros(n)
    X_arr = np.zeros((n, 12))
    R_arr = np.zeros((n, 3))
    U_arr = np.zeros((n, 4))

    for k in range(n):
        t = k * dt
        ref = get_reference("step", t, z0=1.0, step_target=target, t_step=t_step)
        u = ctrl.act(x, ref)
        x, _, crashed = plant.step(x, u, np.ones(4), np.zeros(3), dt)
        assert not crashed, f"Crashed during 3D step at t={t:.2f}s"
        T_arr[k] = t + dt
        X_arr[k] = x
        R_arr[k] = ref["pos"]
        U_arr[k] = u

    y0_vec = [0.0, 0.0, 1.0]
    axes_names = ["x", "y", "z"]
    for i, ax_name in enumerate(axes_names):
        ts, os_pct, sse = _step_metrics(T_arr, X_arr[:, i], y0_vec[i], target[i], t_step)
        print(
            f"  Step {ax_name} ({y0_vec[i]:+.1f} -> {target[i]:+.1f} m): "
            f"t_settle(2%) = {ts:.3f} s, overshoot = {os_pct:.2f} %, ss_err = {sse:.3e} m"
        )
        assert not np.isnan(ts) and ts < 3.5, f"Axis {ax_name} failed to settle cleanly: {ts}"
        assert sse < 1e-2, f"Axis {ax_name} steady-state error too large: {sse}"

    max_u_ratio = float(np.max(U_arr) / P.u_max)
    print(f"  max(u) / u_max = {max_u_ratio:.4f} (max(u) = {np.max(U_arr):.3f} N, u_max = {P.u_max:.3f} N)")

    # Save val_step.png
    fig, axs = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True)
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for i, (lbl, col) in enumerate(zip(["x (E)", "y (N)", "z (U)"], colors)):
        axs[0].plot(T_arr, X_arr[:, i], color=col, label=lbl)
        axs[0].plot(T_arr, R_arr[:, i], color=col, linestyle="--", alpha=0.65)
    axs[0].axvline(t_step, color="k", linestyle=":", alpha=0.5, label="step onset")
    axs[0].set_ylabel("Position (m)")
    axs[0].set_title("Test 2: Closed-Loop 3D Step Response (solid=actual, dashed=ref)")
    axs[0].legend(loc="right", ncol=2)
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(T_arr, np.rad2deg(X_arr[:, 6]), label=r"$\phi$ (roll)")
    axs[1].plot(T_arr, np.rad2deg(X_arr[:, 7]), label=r"$\theta$ (pitch)")
    axs[1].plot(T_arr, np.rad2deg(X_arr[:, 8]), label=r"$\psi$ (yaw)")
    axs[1].set_ylabel("Attitude (deg)")
    axs[1].legend(loc="right")
    axs[1].grid(True, alpha=0.3)

    for m_idx in range(4):
        axs[2].plot(T_arr, U_arr[:, m_idx], label=f"u{m_idx + 1}")
    axs[2].axhline(P.u_max, color="r", linestyle="--", alpha=0.7, label="u_max")
    axs[2].axhline(P.hover_thrust, color="k", linestyle=":", alpha=0.5, label="hover")
    axs[2].set_ylabel("Motor Thrust (N)")
    axs[2].set_xlabel("Time (s)")
    axs[2].legend(loc="right", ncol=3)
    axs[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "val_step.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved {os.path.join(OUT_DIR, 'val_step.png')}")
    print("  [PASS] Test 2 passed.\n")


def _run_figure8(seed: int, with_wind: bool, T_end: float = 10.0, dt: float = 0.01):
    P = QuadParams()
    plant = QuadrotorPlant(P, seed=seed, noise_scale=1.0)
    ctrl = CascadedPIDController(P, dt=dt)
    gusts = None
    if with_wind:
        gusts = [
            {"t_start": 2.5, "duration": 1.2, "amp": [3.5, -2.0, 0.5]},
            {"t_start": 6.2, "duration": 1.0, "amp": [-2.5, 3.0, -0.4]},
        ]
    wind_model = WindModel(
        enabled=with_wind,
        tau=1.5,
        sigma=(1.2, 1.2, 0.4),
        gusts=gusts,
        seed=100 + seed,
    )

    n = int(round(T_end / dt))
    x = plant.initial_state(z0=1.0)
    T_arr = np.zeros(n)
    X_arr = np.zeros((n, 12))
    R_arr = np.zeros((n, 3))
    W_arr = np.zeros((n, 3))
    crashed_any = False

    for k in range(n):
        t = k * dt
        ref = get_reference("figure8", t, z0=1.0)
        u = ctrl.act(x, ref)
        w = wind_model.step(dt, t=t)
        x, _, crashed = plant.step(x, u, np.ones(4), w, dt)
        T_arr[k] = t + dt
        X_arr[k] = x
        R_arr[k] = ref["pos"]
        W_arr[k] = w
        if crashed:
            crashed_any = True
            break

    pos_err = np.linalg.norm(X_arr[:, 0:3] - R_arr, axis=1)
    rmse_3d = float(np.sqrt(np.mean(pos_err ** 2)))
    max_tilt_deg = float(np.rad2deg(np.max(np.maximum(np.abs(X_arr[:, 6]), np.abs(X_arr[:, 7])))))
    return dict(
        t=T_arr, x=X_arr, ref=R_arr, wind=W_arr,
        pos_err=pos_err, rmse_3d=rmse_3d, max_tilt_deg=max_tilt_deg, crashed=crashed_any
    )


def test3_figure8_tracking() -> None:
    print("=" * 72)
    print("TEST 3: Figure-8 Tracking (5 Seeds: Nominal vs. OU Wind + Gusts)")
    print("=" * 72)

    seeds = [0, 1, 2, 3, 4]
    nom_runs = [_run_figure8(s, with_wind=False) for s in seeds]
    wnd_runs = [_run_figure8(s, with_wind=True) for s in seeds]

    nom_crashes = sum(r["crashed"] for r in nom_runs)
    wnd_crashes = sum(r["crashed"] for r in wnd_runs)
    assert nom_crashes == 0 and wnd_crashes == 0, (
        f"Unexpected crashes: nominal={nom_crashes}, wind+gust={wnd_crashes}"
    )

    nom_rmse = [r["rmse_3d"] for r in nom_runs]
    wnd_rmse = [r["rmse_3d"] for r in wnd_runs]
    nom_tilt = [r["max_tilt_deg"] for r in nom_runs]
    wnd_tilt = [r["max_tilt_deg"] for r in wnd_runs]

    print(
        f"  Nominal (5 seeds):      crashes = {nom_crashes}/5 | "
        f"3D RMSE = {np.mean(nom_rmse):.4f} +/- {np.std(nom_rmse):.4f} m | "
        f"max tilt = {np.mean(nom_tilt):.2f} +/- {np.std(nom_tilt):.2f} deg"
    )
    print(
        f"  OU Wind+Gusts (5 seeds): crashes = {wnd_crashes}/5 | "
        f"3D RMSE = {np.mean(wnd_rmse):.4f} +/- {np.std(wnd_rmse):.4f} m | "
        f"max tilt = {np.mean(wnd_tilt):.2f} +/- {np.std(wnd_tilt):.2f} deg"
    )

    # Save val_figure8.png using seed 0 representative traces
    r_nom, r_wnd = nom_runs[0], wnd_runs[0]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.5))

    axs[0].plot(r_nom["ref"][:, 0], r_nom["ref"][:, 1], "k--", lw=1.5, label="Reference")
    axs[0].plot(r_nom["x"][:, 0], r_nom["x"][:, 1], "tab:blue", label="Nominal")
    axs[0].plot(r_wnd["x"][:, 0], r_wnd["x"][:, 1], "tab:orange", alpha=0.85, label="OU Wind + Gusts")
    axs[0].set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    axs[0].set_title("XY Figure-8 Path (Seed 0)")
    axs[0].axis("equal")
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(r_nom["t"], r_nom["pos_err"], "tab:blue", label=f"Nominal (RMSE={r_nom['rmse_3d']:.3f}m)")
    axs[1].plot(r_wnd["t"], r_wnd["pos_err"], "tab:orange", label=f"Wind+Gust (RMSE={r_wnd['rmse_3d']:.3f}m)")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("3D Position Error (m)")
    axs[1].set_title("3D Tracking Error")
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)

    tilt_nom = np.rad2deg(np.maximum(np.abs(r_nom["x"][:, 6]), np.abs(r_nom["x"][:, 7])))
    tilt_wnd = np.rad2deg(np.maximum(np.abs(r_wnd["x"][:, 6]), np.abs(r_wnd["x"][:, 7])))
    wind_spd = np.linalg.norm(r_wnd["wind"], axis=1)
    ax_t = axs[2]
    ax_t.plot(r_nom["t"], tilt_nom, "tab:blue", label="Tilt Nominal (deg)")
    ax_t.plot(r_wnd["t"], tilt_wnd, "tab:orange", label="Tilt Wind+Gust (deg)")
    ax_t.set_xlabel("Time (s)")
    ax_t.set_ylabel("Max |roll, pitch| (deg)")
    ax_t.set_title("Tilt Angle & Wind Speed")
    ax_t.grid(True, alpha=0.3)
    ax_w = ax_t.twinx()
    ax_w.plot(r_wnd["t"], wind_spd, "tab:gray", alpha=0.5, linestyle="--", label="|wind| (m/s)")
    ax_w.set_ylabel("Wind Speed (m/s)", color="tab:gray")
    lines1, labels1 = ax_t.get_legend_handles_labels()
    lines2, labels2 = ax_w.get_legend_handles_labels()
    ax_t.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "val_figure8.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved {os.path.join(OUT_DIR, 'val_figure8.png')}")
    print("  [PASS] Test 3 passed.\n")


def test4_fault_sweep() -> None:
    print("=" * 72)
    print("TEST 4: Step Fault Sweep on Motor 1 (t_f = 3.0 s)")
    print("=" * 72)

    P = QuadParams()
    dt = 0.01
    t_f = 3.0
    T_end = 6.0
    n = int(round(T_end / dt))
    gammas = [0.0, 0.25, 0.50, 0.70]
    profiles = ["hover", "figure8"]

    results = {}
    print(f"  {'Profile':<10} {'gamma':>6} {'t_tilt60 - t_f (ms)':>22} {'t_crash - t_f (ms)':>22}")
    print("  " + "-" * 64)

    for prof in profiles:
        results[prof] = {}
        for g_val in gammas:
            plant = QuadrotorPlant(P, seed=0, noise_scale=1.0)
            ctrl = CascadedPIDController(P, dt=dt)
            x = plant.initial_state(z0=1.0)

            t_list, tilt_list, z_list = [], [], []
            t_tilt60 = float("nan")
            t_crash = float("nan")

            for k in range(n):
                t = k * dt
                ref = get_reference(prof, t, z0=1.0)
                u = ctrl.act(x, ref)
                g_vec = fault_gamma(t, motor=1, severity=g_val, t_f=t_f, fault_type="step")
                x, _, crashed = plant.step(x, u, g_vec, np.zeros(3), dt)

                t_cur = t + dt
                tilt_deg = float(np.rad2deg(max(abs(x[6]), abs(x[7]))))
                t_list.append(t_cur)
                tilt_list.append(tilt_deg)
                z_list.append(float(x[2]))

                if np.isnan(t_tilt60) and t_cur >= t_f and tilt_deg > 60.0:
                    t_tilt60 = t_cur
                if crashed:
                    t_crash = t_cur
                    break

            dt60_str = "N/A" if np.isnan(t_tilt60) else f"{(t_tilt60 - t_f) * 1e3:.1f}"
            dtcr_str = "N/A" if np.isnan(t_crash) else f"{(t_crash - t_f) * 1e3:.1f}"
            print(f"  {prof:<10} {g_val:>6.2f} {dt60_str:>22} {dtcr_str:>22}")

            results[prof][g_val] = dict(
                t=np.asarray(t_list),
                tilt=np.asarray(tilt_list),
                z=np.asarray(z_list),
                t_tilt60=t_tilt60,
                t_crash=t_crash,
            )

    # Save val_fault_sweep.png
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    colors = {0.0: "tab:red", 0.25: "tab:orange", 0.50: "tab:purple", 0.70: "tab:blue"}

    for row, prof in enumerate(profiles):
        for g_val in gammas:
            res = results[prof][g_val]
            t_rel = res["t"] - t_f
            lbl = f"gamma={g_val:.2f}"
            axs[row, 0].plot(t_rel, res["tilt"], color=colors[g_val], label=lbl)
            axs[row, 1].plot(t_rel, res["z"], color=colors[g_val], label=lbl)

        axs[row, 0].axvline(0.0, color="k", linestyle=":", alpha=0.6)
        axs[row, 0].axhline(60.0, color="tab:gray", linestyle="--", alpha=0.7, label="60 deg alarm")
        axs[row, 0].axhline(75.0, color="k", linestyle="--", alpha=0.7, label="75 deg crash")
        axs[row, 0].set_ylabel("Max |roll, pitch| (deg)")
        axs[row, 0].set_title(f"{prof.capitalize()}: Tilt After Motor 1 Fault")
        axs[row, 0].set_xlim(-0.5, 3.0)
        axs[row, 0].set_ylim(0.0, 90.0)
        axs[row, 0].legend(loc="upper left", fontsize=8)
        axs[row, 0].grid(True, alpha=0.3)

        axs[row, 1].axvline(0.0, color="k", linestyle=":", alpha=0.6)
        axs[row, 1].axhline(0.0, color="k", linestyle="--", alpha=0.7, label="ground (z=0)")
        axs[row, 1].set_ylabel("Altitude z (m)")
        axs[row, 1].set_title(f"{prof.capitalize()}: Altitude After Motor 1 Fault")
        axs[row, 1].set_xlim(-0.5, 3.0)
        axs[row, 1].legend(loc="lower left", fontsize=8)
        axs[row, 1].grid(True, alpha=0.3)

    axs[1, 0].set_xlabel("Time since fault t - t_f (s)")
    axs[1, 1].set_xlabel("Time since fault t - t_f (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "val_fault_sweep.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved {os.path.join(OUT_DIR, 'val_fault_sweep.png')}")
    print("  [PASS] Test 4 completed.\n")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    test1_open_loop_physics()
    test2_closed_loop_hover_and_step()
    test3_figure8_tracking()
    test4_fault_sweep()
    print("ALL VALIDATION CHECKS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
