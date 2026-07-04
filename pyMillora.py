"""
=============================================================
 SIM — Lab 01  |  Part D — Model Ampliat
 Opcions A (Demanda Variable), B (Capacitat Finita),
         C (Holding + Leapfrogging)
=============================================================
Ús:
    python3 pyMillora.py

Requeriments: simpy, numpy, scipy, matplotlib
"""

import simpy
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


# ============================================================
#  CONFIGURACIÓ GLOBAL
# ============================================================
SIM_TIME      = 480      # minuts (8 hores de servei)
N_BUSES       = 8        # nombre d'autobusos
N_STOPS       = 6        # nombre de parades
BUS_CAPACITY  = 50       # passatgers màxims per autobús (Opció B)
HOLDING_GAP   = 25       # interval mínim garantit a terminal, min (Opció C.1)
# Temps de trajecte: només (8,12), (16,20) o (18,22)
TRAVEL_TIMES  = [(18, 22), (8, 12), (16, 20), (8, 12), (18, 22), (16, 20)]
BOARD_TIME    = (0.3, 0.7)             # min per passatger pujant
# Fracció que baixa per parada — valors dins [0.05, 0.50], diferent a cada parada
ALIGHT_RATE   = [0.10, 0.40, 0.25, 0.50, 0.15, 0.05]
N_RUNS        = 10


# ============================================================
#  OPCIÓ A — FUNCIÓ DE DEMANDA VARIABLE
# ============================================================
def get_mean_interarrival(t: float, stop_id: int) -> float:
    """
    Temps mitjà entre arribades de passatgers (min) en funció del
    moment del dia (t) i de la parada.

    Jornada de 480 min ≡ 8 h  (p. ex. 7:00–15:00)
    ┌──────────────────┬────────────┬─────────────┬─────────────────────┐
    │ Període          │ t (min)    │ Base (min)  │ Descripció          │
    ├──────────────────┼────────────┼─────────────┼─────────────────────┤
    │ Off-peak matí    │  0 –  60   │    3.0      │ Poc moviment        │
    │ HP matinal       │ 60 – 120   │    0.8      │ Flux màxim          │
    │ Intermig         │120 – 300   │    2.0      │ Normal              │
    │ HP migdia        │300 – 360   │    1.0      │ Flux alt            │
    │ Hora vall tarda  │360 – 480   │    2.5      │ Tranquil            │
    └──────────────────┴────────────┴─────────────┴─────────────────────┘
    Factor de parada: central (stop 0) = 1.0×  |  perifèrica (stop 1) = 1.5×
    """
    if   t <  60: base = 3.0
    elif t < 120: base = 0.8
    elif t < 300: base = 2.0
    elif t < 360: base = 1.0
    else:         base = 2.5
    return base * (1.0 if stop_id == 0 else 1.5)


# ============================================================
#  CLASSE PRINCIPAL DE SIMULACIÓ
# ============================================================
class BusLineSim:
    """
    Model ampliat de la línia d'autobús (bucle tancat, N_STOPS parades).

    Flags
    -----
    variable_demand : Opció A  — taxa d'arribada variable (hores punta/vall)
    finite_capacity : Opció B  — capacitat finita; passatgers baixa a cada parada
    holding         : Opció C.1 — retenció regulada a la terminal
    leapfrog        : Opció C.2 — avançament si l'autobús de davant carrega
    """

    def __init__(
        self, seed: int = 0,
        variable_demand: bool = False,
        finite_capacity: bool = False,
        holding: bool         = False,
        leapfrog: bool        = False,
    ):
        self.seed            = seed
        self.variable_demand = variable_demand
        self.finite_capacity = finite_capacity
        self.holding         = holding
        self.leapfrog        = leapfrog

    # ── punt d'entrada ────────────────────────────────────────
    def run(self) -> dict:
        random.seed(self.seed)
        env = simpy.Environment()

        # Cues FIFO de passatgers: llista de temps d'arribada
        queues       = {i: []    for i in range(N_STOPS)}

        # Mètriques
        wait_times   = {i: []    for i in range(N_STOPS)}
        headways     = {i: []    for i in range(N_STOPS)}
        hw_history   = {i: []    for i in range(N_STOPS)}   # [(t, hw), ...]
        rejected     = {i: 0     for i in range(N_STOPS)}   # Opció B
        onboard_hist = []                                     # [(t, n), ...] Opció B

        # Estat compartit entre autobusos
        shared = {
            'last_arrival':  {i: -1.0  for i in range(N_STOPS)},
            'bus_loading':   {i: False for i in range(N_STOPS)},  # Opció C.2
            'last_term_dep': 0.0,                                  # Opció C.1
        }

        # Llançament de generadors de passatgers
        for s in range(N_STOPS):
            env.process(self._pax_gen(env, s, queues))

        # Dispatcher d'autobusos
        env.process(self._dispatcher(
            env, queues, wait_times, headways,
            hw_history, rejected, onboard_hist, shared))

        env.run(until=SIM_TIME)

        return {
            'wait_times':    wait_times,
            'headways':      headways,
            'hw_history':    hw_history,
            'rejected':      rejected,
            'onboard_hist':  onboard_hist,
            # Estadístics derivats
            'avg_wait':    {i: (np.mean(wait_times[i]) if wait_times[i] else 0.)
                            for i in range(N_STOPS)},
            'avg_headway': {i: (np.mean(headways[i])   if headways[i]   else 0.)
                            for i in range(N_STOPS)},
            'cv_headway':  {i: (np.std(headways[i]) / np.mean(headways[i])
                                if headways[i] and np.mean(headways[i]) > 0 else 0.)
                            for i in range(N_STOPS)},
            'total_rejected': sum(rejected.values()),
        }

    # ── generador de passatgers ────────────────────────────────
    def _pax_gen(self, env, stop_id, queues):
        while True:
            if self.variable_demand:
                # Exponencial no-estacionaria (Opció A)
                mu = get_mean_interarrival(env.now, stop_id)
                dt = random.expovariate(1.0 / mu)
            else:
                # Uniforme fixa (model base, com al prototip GPSS)
                dt = random.uniform(1, 3)
            yield env.timeout(dt)
            queues[stop_id].append(env.now)

    # ── dispatcher ─────────────────────────────────────────────
    def _dispatcher(self, env, queues, wait_times, headways,
                     hw_history, rejected, onboard_hist, shared):
        for bus_id in range(N_BUSES):
            yield env.timeout(30)   # bus 0 surt al minut 30, bus 1 al 60
            env.process(self._bus(
                env, bus_id, queues, wait_times, headways,
                hw_history, rejected, onboard_hist, shared))

    # ── procés d'autobús ───────────────────────────────────────
    def _bus(self, env, bus_id, queues, wait_times, headways,
              hw_history, rejected, onboard_hist, shared):
        on_board = 0   # passatgers a bord (persisteix entre iteracions del bucle)

        while True:

            # ═══════════════════════════════════════════════════
            #  HOLDING a la terminal / Parada 0  (Opció C.1)
            #  El bus espera si l'anterior ha sortit fa menys de
            #  HOLDING_GAP minuts.
            # ═══════════════════════════════════════════════════
            if self.holding:
                elapsed = env.now - shared['last_term_dep']
                if elapsed < HOLDING_GAP:
                    yield env.timeout(HOLDING_GAP - elapsed)
            shared['last_term_dep'] = env.now

            # ═══════════════════════════════════════════════════
            #  BUCLE DE PARADES
            # ═══════════════════════════════════════════════════
            for stop_id in range(N_STOPS):

                # ── Headway (interval entre autobusos consecutius) ──
                prev = shared['last_arrival'][stop_id]
                if prev >= 0.:
                    hw = env.now - prev
                    headways[stop_id].append(hw)
                    hw_history[stop_id].append((env.now, hw))
                shared['last_arrival'][stop_id] = env.now

                # ══════════════════════════════════════════════
                #  LEAPFROGGING  (Opció C.2)
                #  Si un altre autobús ja carrega a aquesta parada,
                #  saltem-la per separar els autobusos.
                # ══════════════════════════════════════════════
                if self.leapfrog and shared['bus_loading'][stop_id]:
                    # Baixades ràpides (sense temps d'espera addicional)
                    if self.finite_capacity and on_board > 0:
                        drop     = max(0, round(on_board * ALIGHT_RATE[stop_id]))
                        on_board = max(0, on_board - drop)
                    # Trajecte directe cap a la propera parada
                    yield env.timeout(random.uniform(*TRAVEL_TIMES[stop_id]))
                    continue  # saltar la càrrega normal

                # ── Marcar que estem carregant ──────────────────
                shared['bus_loading'][stop_id] = True

                # ══════════════════════════════════════════════
                #  BAIXADES  (Opció B)
                #  Una fracció aleatòria dels passatgers a bord baixa.
                # ══════════════════════════════════════════════
                if self.finite_capacity and on_board > 0:
                    frac     = random.uniform(ALIGHT_RATE[stop_id] * 0.7,
                                              ALIGHT_RATE[stop_id] * 1.3)
                    n_alight = min(on_board, max(0, round(on_board * frac)))
                    on_board -= n_alight
                    if n_alight > 0:
                        yield env.timeout(n_alight * random.uniform(0.2, 0.4))

                # ══════════════════════════════════════════════
                #  PUJADES
                #  Passatgers pugen d'un en un.
                #  Amb Opció B: si l'autobús és ple, la resta espera.
                # ══════════════════════════════════════════════
                while queues[stop_id]:
                    if self.finite_capacity and on_board >= BUS_CAPACITY:
                        # Comptem quants no han pogut embarcar (queden a la cua)
                        rejected[stop_id] += len(queues[stop_id])
                        break
                    arr_t     = queues[stop_id].pop(0)
                    wait_times[stop_id].append(env.now - arr_t)
                    on_board += 1
                    yield env.timeout(random.uniform(*BOARD_TIME))

                shared['bus_loading'][stop_id] = False

                # Registrar ocupació (Opció B)
                if self.finite_capacity:
                    onboard_hist.append((env.now, on_board))

                # ── Trajecte cap a la propera parada ───────────
                yield env.timeout(random.uniform(*TRAVEL_TIMES[stop_id]))


# ============================================================
#  UTILITATS D'EXPERIMENT
# ============================================================
def run_n(n: int = N_RUNS, **kwargs) -> list:
    """Executa n simulacions amb llavors 0, 10, 20, ..."""
    return [BusLineSim(seed=i * 10, **kwargs).run() for i in range(n)]


def metric(results: list, key: str, stop_id: int) -> list:
    """Extreu la llista d'una mètrica escalar per parada."""
    return [r[key][stop_id] for r in results]


# ============================================================
#  TESTS ESTADÍSTICS
# ============================================================
def ttest_report(a, b, label, alpha=0.05):
    t, p = stats.ttest_ind(a, b)
    sig  = "SÍ ***" if p < alpha else "NO"
    print(f"    {label:42s}  p={p:.4f}  sig? {sig}")
    return p


def comparison_table(base, ext, name):
    print(f"\n{'='*65}")
    print(f"  BASE  vs  {name}")
    print(f"{'='*65}")
    for s in range(N_STOPS):
        bw, ew = metric(base, 'avg_wait',    s), metric(ext, 'avg_wait',    s)
        bh, eh = metric(base, 'avg_headway', s), metric(ext, 'avg_headway', s)
        bc, ec = metric(base, 'cv_headway',  s), metric(ext, 'cv_headway',  s)
        print(f"\n  Parada {s}:")
        print(f"    Espera [min]    base={np.mean(bw):.2f}  ext={np.mean(ew):.2f}")
        ttest_report(bw, ew, f"T-test espera P{s}")
        print(f"    Headway [min]   base={np.mean(bh):.2f}  ext={np.mean(eh):.2f}")
        ttest_report(bh, eh, f"T-test headway P{s}")
        print(f"    CV headway      base={np.mean(bc):.4f}  ext={np.mean(ec):.4f}")
        ttest_report(bc, ec, f"T-test CV headway P{s}")


# ============================================================
#  VISUALITZACIONS
# ============================================================
def _stop_colors(n):
    """Genera n colors i etiquetes dinàmicament segons N_STOPS."""
    cmap = plt.cm.tab10
    colors = [cmap(i % 10) for i in range(n)]
    labels = [f'P{i}' for i in range(n)]
    return colors, labels


def _hw_ax(ax, res, title):
    """Dibuixa l'evolució temporal dels headways en un eix existent."""
    colors, labels = _stop_colors(N_STOPS)
    for s in range(N_STOPS):
        if res['hw_history'][s]:
            ts, hws = zip(*res['hw_history'][s])
            ax.plot(ts, hws, 'o-', ms=4, lw=1.2, color=colors[s], label=labels[s])
            ax.axhline(np.mean(hws), ls='--', lw=0.9, color=colors[s], alpha=0.6)
    ax.set_ylabel('Headway (min)')
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=max(1, N_STOPS // 3)); ax.grid(alpha=0.3)


def fig_headway_pair(res_base, res_ext, label_ext, fname):
    """Parella de gràfics headway: base (dalt) vs extensió (baix)."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    _hw_ax(axes[0], res_base[0], 'Model Base — Evolució dels Headways')
    _hw_ax(axes[1], res_ext[0],  f'{label_ext} — Evolució dels Headways')
    axes[-1].set_xlabel('Temps (min)')
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show(); print(f"  Guardat: {fname}")


def fig_demand_curve(fname='fig_opcio_A_demanda.png'):
    """Corba de taxa d'arribada al llarg del dia (Opció A)."""
    colors, labels = _stop_colors(N_STOPS)
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ts = np.linspace(0, SIM_TIME, 600)
    for s in range(N_STOPS):
        rates = [1.0 / get_mean_interarrival(t, s) for t in ts]
        ax.plot(ts, rates, lw=2.2, color=colors[s], label=labels[s])

    periods = [
        (0,   60,  'Off-peak\nmatí',  'lightgray'),
        (60,  120, 'HP matinal',       'lightgreen'),
        (120, 300, 'Intermig',         'lightgray'),
        (300, 360, 'HP migdia',        'lightgreen'),
        (360, 480, 'Hora vall',        'lightgray'),
    ]
    ymax = 1.0 / 0.8 * 1.2   # alçada màxima del gràfic
    for t0, t1, lbl, col in periods:
        ax.axvspan(t0, t1, alpha=0.25, color=col, zorder=0)
        ax.text((t0+t1)/2, ymax * 0.93, lbl,
                ha='center', va='top', fontsize=8)

    ax.set_xlabel('Temps de simulació (min)')
    ax.set_ylabel('Taxa d\'arribada (pax/min)')
    ax.set_title('Opció A — Demanda Variable al Llarg del Dia')
    ax.set_ylim(0, ymax); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show(); print(f"  Guardat: {fname}")


def fig_onboard_rejected(res_B_list, fname='fig_opcio_B.png'):
    """Ocupació a bord + passatgers no embarcats (Opció B)."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    ax = axes[0]
    if res_B_list[0]['onboard_hist']:
        ts, ns = zip(*res_B_list[0]['onboard_hist'])
        ax.step(ts, ns, where='post', lw=1.3, color='purple', label='Passatgers a bord')
    ax.axhline(BUS_CAPACITY, ls='--', color='red', lw=1.2,
               label=f'Capacitat màxima ({BUS_CAPACITY} pax)')
    ax.set_ylabel('Passatgers a bord')
    ax.set_title('Opció B — Evolució de l\'Ocupació (Run 0)')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = axes[1]
    total_rej = [r['total_rejected'] for r in res_B_list]
    ax.bar(range(len(total_rej)), total_rej,
           color='coral', edgecolor='darkred', alpha=0.85)
    ax.set_xlabel('Run')
    ax.set_ylabel('Passatgers no embarcats (rebuig acumulat)')
    ax.set_title(f'Opció B — Rebuigs per Run  '
                 f'(M = {np.mean(total_rej):.1f} ± {np.std(total_rej):.1f})')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show(); print(f"  Guardat: {fname}")


def fig_cv_comparison(scenarios: dict, fname='fig_cv_comparison.png'):
    """Barres del CV dels headways per escenari i parada (mesura de bunching)."""
    fig, ax = plt.subplots(figsize=(11, 5))
    n     = len(scenarios)
    x     = np.arange(N_STOPS)
    w     = 0.8 / n
    cols  = plt.cm.Set2(np.linspace(0, 0.9, n))
    for idx, (lbl, cv_vals) in enumerate(scenarios.items()):
        offset = idx * w - 0.4 + w / 2
        bars = ax.bar(x + offset, cv_vals, w, label=lbl,
                      color=cols[idx], alpha=0.85, edgecolor='white')
        for bar, val in zip(bars, cv_vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f'Parada {i}' for i in range(N_STOPS)])
    ax.set_ylabel('CV Headway (σ/μ)  ↓ menys bunching')
    ax.set_title('Comparació del Bunching entre Escenaris\n'
                 '(Coeficient de Variació del Headway — menor = autobusos més regulars)')
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show(); print(f"  Guardat: {fname}")


def fig_queue_vs_time(res_A, fname='fig_opcio_A_queues.png'):
    """Mida de la cua en el moment d'arribada del bus (per validar demanda variable)."""
    colors, labels = _stop_colors(N_STOPS)
    ncols = min(3, N_STOPS)
    nrows = (N_STOPS + ncols - 1) // ncols
    fig, axes_grid = plt.subplots(nrows, ncols,
                                   figsize=(6 * ncols, 4 * nrows),
                                   sharey=False)
    axes_flat = np.array(axes_grid).flatten()
    time_windows = [(0, 60, 'Off-peak\nmatí'), (60, 120, 'HP matinal'),
                    (120, 300, 'Intermig'), (300, 360, 'HP migdia'), (360, 480, 'Hora vall')]
    for stop_id in range(N_STOPS):
        all_hw, all_ts = [], []
        for r in res_A:
            for t, hw in r['hw_history'][stop_id]:
                all_hw.append(hw)
                all_ts.append(t)
        ax = axes_flat[stop_id]
        if not all_ts:
            ax.set_visible(False)
            continue
        ax.scatter(all_ts, all_hw, alpha=0.35, s=18, color=colors[stop_id])
        for t0, t1, lbl in time_windows:
            mask = [t0 <= t < t1 for t in all_ts]
            vals = [hw for hw, m in zip(all_hw, mask) if m]
            if vals:
                mid = (t0 + t1) / 2
                ax.plot(mid, np.mean(vals), 'D', ms=8, color='black')
                ax.annotate(f'{np.mean(vals):.1f}', (mid, np.mean(vals)),
                            textcoords='offset points', xytext=(0, 7),
                            ha='center', fontsize=8)
        ax.set_xlabel('Temps (min)')
        ax.set_ylabel('Headway (min)')
        ax.set_title(f'Opció A — Headways vs Temps  ({labels[stop_id]})')
        ax.grid(alpha=0.3)
    # Amagar subplots sobrants
    for idx in range(N_STOPS, len(axes_flat)):
        axes_flat[idx].set_visible(False)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show(); print(f"  Guardat: {fname}")


# ============================================================
#  EXECUCIÓ PRINCIPAL
# ============================================================
if __name__ == '__main__':
    print("=" * 65)
    print("  Part D — Model Ampliat: Opcions A, B i C")
    print("=" * 65)

    # ── Simular tots els escenaris ───────────────────────────
    print("\nExecutant simulacions base      ...", end='', flush=True)
    res_base = run_n()
    print(" fet.")

    print("Executant Opció A (dem. var.)   ...", end='', flush=True)
    res_A = run_n(variable_demand=True)
    print(" fet.")

    print("Executant Opció B (cap. finita) ...", end='', flush=True)
    res_B = run_n(finite_capacity=True)
    print(" fet.")

    print("Executant Opció C (hold+leap)   ...", end='', flush=True)
    res_C = run_n(holding=True, leapfrog=True)
    print(" fet.")

    print("Executant combinat A+B+C        ...", end='', flush=True)
    res_ABC = run_n(variable_demand=True, finite_capacity=True,
                    holding=True, leapfrog=True)
    print(" fet.\n")

    # ── Taules comparatives (Q10 — validació) ────────────────
    comparison_table(res_base, res_A,   "OPCIÓ A (demanda variable)")
    comparison_table(res_base, res_B,   "OPCIÓ B (capacitat finita)")
    comparison_table(res_base, res_C,   "OPCIÓ C (holding + leapfrog)")
    comparison_table(res_base, res_ABC, "COMBINAT A+B+C")

    # ── Estadístics addicionals Opció B ──────────────────────
    print("\n--- Opció B: Passatgers No Embarcats ---")
    rej_B = [r['total_rejected'] for r in res_B]
    print(f"  Total rebuigs per run: {np.mean(rej_B):.1f} ± {np.std(rej_B):.1f}")

    # ── Reducció de bunching amb Opció C ─────────────────────
    print("\n--- Opció C: Reducció del Bunching (CV Headway) ---")
    for s in range(N_STOPS):
        cv_b = np.mean(metric(res_base, 'cv_headway', s))
        cv_c = np.mean(metric(res_C,    'cv_headway', s))
        red  = (1 - cv_c / cv_b) * 100 if cv_b > 0 else 0
        print(f"  Parada {s}: CV base={cv_b:.4f}  →  CV Opció C={cv_c:.4f}  "
              f"(reducció {red:.1f}%)")

    # ── Gràfics (Q11) ────────────────────────────────────────
    print("\nGenerant gràfics...")

    fig_demand_curve('fig_opcio_A_demanda.png')
    fig_queue_vs_time(res_A, 'fig_opcio_A_queues.png')
    fig_headway_pair(res_base, res_A,
                     'Opció A (Demanda Variable)',
                     'fig_opcio_A_headways.png')

    fig_onboard_rejected(res_B, 'fig_opcio_B.png')
    fig_headway_pair(res_base, res_B,
                     'Opció B (Capacitat Finita)',
                     'fig_opcio_B_headways.png')

    fig_headway_pair(res_base, res_C,
                     'Opció C (Holding + Leapfrog)',
                     'fig_opcio_C_headways.png')

    scenarios = {
        'Base':    res_base,
        'Opció A': res_A,
        'Opció B': res_B,
        'Opció C': res_C,
        'A+B+C':   res_ABC,
    }
    cv_means = {
        name: [np.mean(metric(res, 'cv_headway', s)) for s in range(N_STOPS)]
        for name, res in scenarios.items()
    }
    fig_cv_comparison(cv_means, 'fig_cv_comparison.png')

    print("\n✅  Fet! Tots els gràfics guardats.")