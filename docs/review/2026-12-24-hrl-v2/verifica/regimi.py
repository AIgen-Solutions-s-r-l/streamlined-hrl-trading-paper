"""Diagnostica indipendente sulla scala temporale dei regimi.

Esecuzione con Python 3 e NumPy, ad esempio python3 regimi.py
Fonte dei parametri: AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper,
commit cbda5814ad7afa311c9351762316e8c1e89669d8.
Si vedano manuscript/paper.tex, righe 656-660 e 1459-1486,
experiments/m1/m1/config.py:38-58 e simulator.py:63-85.

Non misura l'accuratezza di ELTRA, che stima il regime corrente.
Non è un backtest e non determina il guadagno massimo di una strategia.
"""

import numpy as np


states = ("bull", "bear", "sideways", "high-vol", "low-vol")
P = np.array([
    [0.85, 0.05, 0.05, 0.03, 0.02],
    [0.03, 0.85, 0.07, 0.03, 0.02],
    [0.10, 0.10, 0.70, 0.05, 0.05],
    [0.05, 0.10, 0.10, 0.70, 0.05],
    [0.15, 0.05, 0.15, 0.05, 0.60],
])
assert np.allclose(P.sum(axis=1), 1.) and (P >= 0).all()
pi = np.linalg.matrix_power(P, 1000)[0]
assert np.allclose(pi @ P, pi) and np.isclose(pi.sum(), 1.)

print("Ordine dei regimi:", ", ".join(states))
print("Distribuzione stazionaria:", pi)
print("Cambi attesi in 24 ore a regime:", 24 * (1 - pi @ P.diagonal()))
print("Accuratezza del classificatore costante a regime:", pi.max())
for h in (1, 4, 8, 12, 24):
    Q = np.linalg.matrix_power(P, h)
    # Distanza in variazione totale tra la distribuzione a h ore e pi.
    tv = np.abs(Q - pi).sum(axis=1) / 2
    # Predizione della classe più probabile dato il vero regime iniziale.
    acc = pi @ Q.max(axis=1)
    pred = [states[i] for i in Q.argmax(axis=1)]
    print(f"{h:2d} h   TV massima {tv.max():.6f}   accuratezza {acc:.6f}   classi {pred}")
print("P elevata alla 24:")
print(np.linalg.matrix_power(P, 24))

# Momenti condizionali nello scenario base senza trasformazioni.
# Al tempo di decisione il prezzo si trova al valore di riferimento S_0.
# Per ciascuno dei cinque possibili regimi correnti i si propaga esattamente
# la ricorrenza discreta del log-prezzo centrato X = log(S/S_0).
# Il regime passa prima da i a j. Poi X' = s_j X + b_j, dove b_j incorpora
# drift, shock gaussiano e salto gaussiano con indicatore di Bernoulli.
# a e v sono la media e la varianza di b_j condizionate a j.
dt = 1 / 8760
mu = np.array([0.15, -0.20, 0., 0.05, 0.08])
sigma = np.array([0.4, 0.6, 0.3, 0.8, 0.2])
kappa = np.array([0.1, 0.15, 0.3, 0.05, 0.2])
intensity = np.array([10., 15., 5., 25., 2.])
jump_mean = np.array([0.02, -0.03, 0., 0., 0.01])
jump_sd = np.array([0.01, 0.015, 0.008, 0.025, 0.005])
s = 1 - kappa * dt
pj = -np.expm1(-intensity * dt)
a = mu * dt + s * pj * jump_mean
v = sigma**2 * dt + s**2 * (pj * jump_sd**2 + pj * (1 - pj) * jump_mean**2)

# q[i,j], m[i,j], u[i,j] sono E[X^k 1{R=j} | R_iniziale=i, X_iniziale=0]
# per k rispettivamente 0, 1, 2. La moltiplicazione per s, a e v agisce
# sulle colonne. Si trascurano solo gli arrotondamenti della simulazione.
q = np.eye(5)
m = np.zeros_like(q)
u = np.zeros_like(q)
for _ in range(24):
    q = q @ P
    u = (u @ P) * s**2 + 2 * s * a * (m @ P) + q * (a**2 + v)
    m = (m @ P) * s + q * a
assert np.allclose(q, np.linalg.matrix_power(P, 24))
mean = m.sum(axis=1)
sd = np.sqrt(u.sum(axis=1) - mean**2)
print("Log-rendimento lordo a 24 ore in punti base, al prezzo di riferimento")
for regime, ex, std in zip(states, mean, sd):
    print(f"{regime:10s}   media {1e4 * ex:+.4f}   deviazione standard {1e4 * std:.4f}")
print("Differenza massima fra le medie in punti base:", np.ptp(mean) * 1e4)
