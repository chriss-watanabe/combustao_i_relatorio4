import cantera as ct
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

ct.suppress_thermo_warnings()

# ---------------- Parâmetros ----------------
X = 6                                   # Grupo 6
x_CH4 = 0.1 * X
x_C2H2 = 1 - 0.1 * X
FUEL = f'CH4:{x_CH4:.2f}, C2H2:{x_C2H2:.2f}'
OXID = 'O2:1.0, N2:3.76'

PHIS = [0.7, 1.0, 1.3]
TEMPS = np.arange(900, 1501, 100)       # 900, 1000, ..., 1500 K
PRESSURES_ATM = [5, 20]
T_END = 20.0                            # s (máximo; a simulação para antes se igniciar)
STOP_RISE = 800                         # para quando T > T0 + 800 K
IGN_RISE = 400                          # aumento mínimo de T para considerar ignição

gas = ct.Solution('gri30.yaml')


def ignition_delay(phi, T0, P0):
    """Retorna o atraso de ignição (ms) pelo máximo dT/dt, ou NaN se não igniciou."""
    gas.set_equivalence_ratio(phi, fuel=FUEL, oxidizer=OXID)
    gas.TP = T0, P0

    r = ct.IdealGasConstPressureMoleReactor(gas, clone=False)
    sim = ct.ReactorNet([r])
    sim.preconditioner = ct.AdaptivePreconditioner()

    tt, TT = [], []
    while sim.time < T_END:
        sim.step()
        tt.append(1000 * sim.time)
        TT.append(r.T)
        if r.T > T0 + STOP_RISE:
            break

    tt, TT = np.array(tt), np.array(TT)
    if len(tt) < 3 or TT.max() - T0 < IGN_RISE:
        return np.nan
    return tt[np.argmax(np.gradient(TT, tt))]


# ---------------- Varredura ----------------
rows = []
for P_atm in PRESSURES_ATM:
    for phi in PHIS:
        for T0 in TEMPS:
            tau = ignition_delay(phi, T0, P_atm * ct.one_atm)
            rows.append(dict(P_atm=P_atm, phi=phi, T0=T0, IDT_ms=tau))
            print(f"P={P_atm} atm | φ={phi} | T0={T0} K -> IDT = {tau:.4f} ms")

df = pd.DataFrame(rows)
df.to_csv('idt_mecanismo_completo.csv', index=False)

# ---------------- Gráficos ----------------
# (a) IDT x T, um painel por pressão, uma curva por φ
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, P_atm in zip(axes, PRESSURES_ATM):
    for phi in PHIS:
        d = df[(df.P_atm == P_atm) & (df.phi == phi)]
        ax.semilogy(d.T0, d.IDT_ms, 'o-', label=f'φ = {phi}')
    ax.set(xlabel='Temperatura inicial (K)', title=f'P = {P_atm} atm')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
axes[0].set_ylabel('Atraso de ignição (ms)')
fig.suptitle(f'IDT - {x_CH4:.1f} CH4 + {x_C2H2:.1f} C2H2 / ar (GRI-Mech 3.0)')
fig.tight_layout()
fig.savefig('idt_vs_T.png', dpi=150)

# (b) Mesmo dado em formato Arrhenius (1000/T), comparando pressões
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
for ax, phi in zip(axes, PHIS):
    for P_atm in PRESSURES_ATM:
        d = df[(df.P_atm == P_atm) & (df.phi == phi)]
        ax.semilogy(10000 / d.T0, d.IDT_ms, '.', label=f'{P_atm} atm')
    ax.set(xlabel='10000/T (1/K)', title=f'φ = {phi}')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
axes[0].set_ylabel('Atraso de ignição (ms)')
fig.tight_layout()
fig.savefig('idt_arrhenius.png', dpi=150)
plt.show()

# Tabela pivotada para o relatório
print(df.pivot_table(index='T0', columns=['P_atm', 'phi'], values='IDT_ms').round(4))