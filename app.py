from flask import Flask, render_template, request, Response, jsonify
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sir_model import simulate_sir

app = Flask(__name__)

def to_int(v, d):
    try:
        return int(v)
    except (TypeError, ValueError):
        return d

def to_float(v, d):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d

@app.route("/")
def index():
    params = {
        "v": to_float(request.args.get("v"), 0.0),
        "N": to_int(request.args.get("N"), 100000),
        "I0": to_int(request.args.get("I0"), 10),
        "R0_init": to_int(request.args.get("R0_init"), 0),
        "beta": to_float(request.args.get("beta"), 0.3),
        "gamma": to_float(request.args.get("gamma"), 0.1),
        "days": to_int(request.args.get("days"), 160),
    }

    r0_text = "—"
    re0_text = "—"
    threshold = "—"
    error = None

    try:
        _, _, _, _, R0_basic, Re0 = simulate_sir(
            params["N"], params["I0"], params["R0_init"],
            params["beta"], params["gamma"], params["days"],
            v=params["v"]
        )

        r0_text = f"{R0_basic:.3f}"
        re0_text = f"{Re0:.3f}"
        threshold = "Outbreak grows (R₀ > 1)" if R0_basic > 1 else "Dies out (R₀ < 1)"

    except Exception as e:
        error = str(e)

    return render_template(
        "index.html",
        params=params,
        r0_text=r0_text,
        re0_text=re0_text,
        threshold=threshold,
        error=error
    )

    return render_template("index.html", params=params, r0_text=r0_text, re0_text=re0_text, threshold=threshold, error=error)

@app.route("/plot.png")
def plot_png():
    N = to_int(request.args.get("N"), 100000)
    I0 = to_int(request.args.get("I0"), 10)
    R0_init = to_int(request.args.get("R0_init"), 0)
    beta = to_float(request.args.get("beta"), 0.3)
    gamma = to_float(request.args.get("gamma"), 0.1)
    days = to_int(request.args.get("days"), 160)
    v = to_float(request.args.get("v"), 0.0)

    # Baseline simulation
    t, S, I, R, _, _ = simulate_sir(N, I0, R0_init, beta, gamma, days, v=v)

    # Reduced transmission (social distancing)
    reduced_beta = beta * 0.5
    t2, S2, I2, R2, _, _ = simulate_sir(N, I0, R0_init, reduced_beta, gamma, days, v=v)

    fig = plt.figure(figsize=(10, 5))
    plt.plot(t, I, label="Infected (Baseline β)", linewidth=2)
    plt.plot(t2, I2, linestyle="--", label="Infected (Reduced β)", linewidth=2)
    plt.xlabel("Days")
    plt.ylabel("Infected Individuals")
    plt.title("Flatten the Curve Comparison")
    plt.legend()
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    buf.seek(0)

    return Response(buf.getvalue(), mimetype="image/png")

@app.route("/phase.png")
def phase_png():
    N = to_int(request.args.get("N"), 100000)
    I0 = to_int(request.args.get("I0"), 10)
    R0_init = to_int(request.args.get("R0_init"), 0)
    beta = to_float(request.args.get("beta"), 0.3)
    gamma = to_float(request.args.get("gamma"), 0.1)

    S0 = N - I0 - R0_init
    if S0 <= 0:
        S0 = 1

    import numpy as np

    gmax = max(gamma * 3.0, 1.0)
    bmax = max(beta * 3.0, 1.0)

    g = np.linspace(0.0, gmax, 300)
    beta_r0_eq_1 = g
    beta_re0_eq_1 = g * (N / S0)

    fig = plt.figure(figsize=(7.5, 5.0))

    plt.plot(g, beta_r0_eq_1, label="R₀ = 1  (β = γ)")
    plt.plot(g, beta_re0_eq_1, linestyle="--", label="Rₑ(0) = 1  (β = γ·N/S₀)")
    plt.scatter([gamma], [beta], label="Current (γ, β)")

    plt.xlim(0, gmax)
    plt.ylim(0, bmax)
    plt.xlabel("Recovery rate γ")
    plt.ylabel("Transmission rate β")
    plt.title("β–γ Phase Diagram (Threshold Boundaries)")
    plt.legend()
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    buf.seek(0)

    return Response(buf.getvalue(), mimetype="image/png")

@app.route("/stats")
def stats():
    N = to_int(request.args.get("N"), 100000)
    I0 = to_int(request.args.get("I0"), 10)
    R0_init = to_int(request.args.get("R0_init"), 0)
    beta = to_float(request.args.get("beta"), 0.3)
    gamma = to_float(request.args.get("gamma"), 0.1)
    days = to_int(request.args.get("days"), 160)
    v = to_float(request.args.get("v"), 0.0)

    # Baseline
    t, S, I, R, R0_basic, Re0 = simulate_sir(N, I0, R0_init, beta, gamma, days, v=v)

    # Reduced transmission
    reduced_beta = beta * 0.5
    t2, S2, I2, R2, _, _ = simulate_sir(N, I0, R0_init, beta*0.5, gamma, days, v=v)

    # Peak calculations
    peak_I = float(I.max())
    peak_day = float(t[I.argmax()])

    peak_I2 = float(I2.max())
    peak_day2 = float(t2[I2.argmax()])

    reduction_pct = 0.0
    if peak_I > 0:
        reduction_pct = 100.0 * (peak_I - peak_I2) / peak_I

    return jsonify({
        "peak_I": peak_I,
        "peak_day": peak_day,
        "peak_I_reduced": peak_I2,
        "peak_day_reduced": peak_day2,
        "reduction_pct": reduction_pct,
        "R0": float(R0_basic),
        "Re0": float(Re0),
        "threshold": "R0>1" if R0_basic > 1 else "R0<1",
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)