import numpy as np
from scipy.integrate import odeint

def sirv_deriv(y, t, beta, gamma, v, N):
    S, I, R = y
    dSdt = -beta * S * I / N - v * S
    dIdt = beta * S * I / N - gamma * I
    dRdt = gamma * I + v * S
    return dSdt, dIdt, dRdt

def simulate_sir(N, I0, R0_init, beta, gamma, days, v=0.0):
    S0 = N - I0 - R0_init
    y0 = (S0, I0, R0_init)

    t = np.linspace(0, days, days * 10 + 1)

    sol = odeint(sirv_deriv, y0, t, args=(beta, gamma, v, N))
    S, I, R = sol.T

    R0_basic = beta / gamma if gamma != 0 else float("inf")
    Re0 = R0_basic * (S0 / N)  # effective reproduction at t=0

    return t, S, I, R, R0_basic, Re0