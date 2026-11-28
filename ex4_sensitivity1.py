import cantera as ct
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

fuel = 'CH4:0.6, C2H2:0.4'
oxid = 'O2:1, N2:3.76'
P0 = 5 * ct.one_atm
gas = ct.Solution('gri30.yaml')

def t_ign(phi, T0):
    gas.set_equivalence_ratio(phi, fuel, oxid); gas.TP = T0, P0
    r = ct.IdealGasConstPressureReactor(gas, clone=False)
    sim = ct.ReactorNet([r]); t, T = [0.0], [T0]
    while r.T < T0 + 600 and sim.time < 10:
        sim.step(); t.append(sim.time); T.append(r.T)
    return t[np.argmax(np.gradient(T, t))]

def sens(phi, T0, species='temperature'):
    tig = t_ign(phi, T0)
    gas.set_equivalence_ratio(phi, fuel, oxid); gas.TP = T0, P0
    r = ct.IdealGasConstPressureReactor(gas, clone=False)
    sim = ct.ReactorNet([r])
    for i in range(gas.n_reactions):
        r.add_sensitivity_reaction(i)
    sim.rtol, sim.atol = 1e-8, 1e-15
    sim.rtol_sensitivity, sim.atol_sensitivity = 1e-6, 1e-6
    k = r.component_index(species)
    smax = np.zeros(gas.n_reactions)
    t_hist, S_hist = [], []
    while sim.time < 1.5 * tig:
        sim.step()
        S = sim.sensitivities()[k, :]          # sensibilidade normalizada de 'species'
        smax = np.maximum(smax, np.abs(S))
        t_hist.append(sim.time); S_hist.append(S.copy())
    return tig, smax, np.array(t_hist), np.array(S_hist)

phis, Ts = [0.7, 1.0, 1.3], [1000, 1300]
resumo = []
for phi in phis:
    for T0 in Ts:
        tig, smax, th, Sh = sens(phi, T0)
        top = np.argsort(-smax)[:2]
        for rank, i in enumerate(top, 1):
            resumo.append(dict(phi=phi, T0=T0, tig_ms=tig*1e3, rank=rank,
                               reacao=gas.reaction(i).equation, idx=i, S_max=smax[i]))
        plt.figure()
        for i in top:
            plt.plot(th*1e3, Sh[:, i], label=gas.reaction(i).equation)
        plt.xlabel('Tempo (ms)'); plt.ylabel('Sensibilidade do OH')
        plt.title(f'φ={phi}, T0={T0} K, P=5 atm'); plt.legend(); plt.tight_layout()
        plt.savefig(f'sens_phi{phi}_T{T0}.png', dpi=200)

res = pd.DataFrame(resumo); print(res.to_string()); res.to_csv('sensibilidade_top2.csv', index=False)