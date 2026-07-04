"""
=============================================================
 Control remot del model (paràmetres + escenaris) i
 Exportació a CSV, JSON i Google Sheets

 Requeriments: simpy, numpy, scipy, matplotlib, gspread, google-auth
 Instal·lació: pip install simpy numpy scipy matplotlib gspread google-auth

 Ús:
   python3 lab05_controlador.py               # exporta CSV + JSON (per al dashboard)
   python3 lab05_controlador.py --sheets      # també puja a Google Sheets
=============================================================
"""

import sys
import csv
import json
import time
import numpy as np
from datetime import datetime
from pathlib import Path

# Import del model Lab01 (ha d'estar al mateix directori)
# Quan s'importa així, el bloc __main__ de pyMillora no s'executa
import pyMillora as _m

BusLineSim = _m.BusLineSim   # referència a la classe


#  CONTROL REMOT DEL MODEL
#  Funció que parcheja els globals del model i executa n rèpliques.
#  Permet modificar paràmetres i llançar escenaris automàticament.

# Paràmetres globals del model que podem controlar remotament
CONTROLLABLE_PARAMS = (
    'N_BUSES', 'N_STOPS', 'BUS_CAPACITY', 'HOLDING_GAP',
    'BOARD_TIME', 'SIM_TIME', 'TRAVEL_TIMES',
)

def set_model_params(**kwargs):
    """Modifica els paràmetres globals del model de simulació."""
    for key, val in kwargs.items():
        if key in CONTROLLABLE_PARAMS:
            setattr(_m, key, val)

def reset_model_params():
    """Restaura els paràmetres per defecte del model."""
    set_model_params(
        N_BUSES      = 8,
        BUS_CAPACITY = 50,
        HOLDING_GAP  = 25,
        BOARD_TIME   = (0.3, 0.7),
        SIM_TIME     = 480,
    )

def run_scenario(scenario: dict, n_runs: int = 10) -> list:
    """
    Executa n_runs rèpliques d'un escenari.
    Separa els paràmetres globals (que parcheja al mòdul) dels flags
    de la classe BusLineSim (variable_demand, finite_capacity, etc.).
    """
    # Paràmetres globals del mòdul
    global_params = {k: v for k, v in scenario.items()
                     if k in CONTROLLABLE_PARAMS}
    set_model_params(**global_params)

    # Flags de BusLineSim
    flag_params = {k: v for k, v in scenario.items()
                   if k in ('variable_demand', 'finite_capacity',
                             'holding', 'leapfrog')}

    results = []
    for i in range(n_runs):
        sim = BusLineSim(seed=i * 10, **flag_params)
        results.append(sim.run())
    return results


def aggregate(results: list, n_stops: int) -> dict:
    """Calcula estadístics agregats sobre les n_runs rèpliques."""
    def mean_stops(key):
        vals = [np.mean([r[key][s] for s in range(n_stops) if r[key][s] > 0])
                for r in results if any(r[key][s] > 0 for s in range(n_stops))]
        return float(np.mean(vals)) if vals else 0.0

    def std_stops(key):
        vals = [np.mean([r[key][s] for s in range(n_stops) if r[key][s] > 0])
                for r in results if any(r[key][s] > 0 for s in range(n_stops))]
        return float(np.std(vals)) if vals else 0.0

    return {
        'avg_wait_min': round(mean_stops('avg_wait'),    3),
        'std_wait_min': round(std_stops('avg_wait'),     3),
        'cv_bunching': round(mean_stops('cv_headway'),  4),
        'std_cv': round(std_stops('cv_headway'),   4),
        'avg_headway_min': round(mean_stops('avg_headway'), 3),
        'std_headway_min': round(std_stops('avg_headway'),  3),
        'avg_rejected': round(float(np.mean([r['total_rejected'] for r in results])), 1),
    }


#  DEFINICIÓ DELS ESCENARIS D'EXPERIMENT

SCENARIOS = []

# Grup 1: Variació del nombre d'autobusos
for n_buses in [2, 4, 6, 8, 10]:
    SCENARIOS.append({
        'nom': f'N_BUSES={n_buses}',
        'grup': 'Freqüència',
        'N_BUSES': n_buses,
        'BOARD_TIME': (0.3, 0.7),
        'variable_demand': False,
        'finite_capacity': False,
        'holding': False,
        'leapfrog': False,
    })

# Grup 2: Variació del temps d'embarcament
for label, bt in [('Rapid(0.3-0.7)', (0.3, 0.7)),
                   ('Mig(0.5-1.0)',   (0.5, 1.0)),
                   ('Lent(0.8-1.2)',  (0.8, 1.2))]:
    SCENARIOS.append({
        'nom': f'BOARD={label}',
        'grup': 'Embarcament',
        'N_BUSES': 8,
        'BOARD_TIME': bt,
        'variable_demand': False,
        'finite_capacity': False,
        'holding': False,
        'leapfrog': False,
    })

# Grup 3: Estratègies de regulació
for holding, leapfrog, label in [
    (False, False, 'Cap regulacio'),
    (True,  False, 'Holding'),
    (False, True,  'Leapfrogging'),
    (True,  True,  'Holding+Leapfrog'),
]:
    SCENARIOS.append({
        'nom': label,
        'grup': 'Regulacio',
        'N_BUSES': 8,
        'BOARD_TIME': (0.3, 0.7),
        'variable_demand': False,
        'finite_capacity': False,
        'holding': holding,
        'leapfrog': leapfrog,
    })

# Comparativa base vs òptim (resultat del Lab02)
for label, params in [
    ('Base',          dict(N_BUSES=4,  BOARD_TIME=(0.3,0.7),
                           holding=False, leapfrog=False,
                           variable_demand=False, finite_capacity=False)),
    ('Optim(A+C+D)',  dict(N_BUSES=8,  BOARD_TIME=(0.3,0.7),
                           holding=True,  leapfrog=True,
                           variable_demand=True,  finite_capacity=False)),
    ('Pitjor(B+lent)',dict(N_BUSES=4,  BOARD_TIME=(0.8,1.2),
                           holding=False, leapfrog=False,
                           variable_demand=False, finite_capacity=True)),
]:
    SCENARIOS.append({'nom': label, 'grup': 'Comparativa', **params})



#  EXECUCIÓ AUTOMÀTICA DE TOTS ELS ESCENARIS

def run_all_scenarios(n_runs: int = 10, verbose: bool = True) -> list:
    """Itera tots els escenaris i retorna una llista de dicts amb resultats."""
    all_rows = []
    total = len(SCENARIOS)

    if verbose:
        print("=" * 65)
        print("  Lab05 - Automatitzacio de Simulacions")
        print(f"  {total} escenaris x {n_runs} repliques = {total*n_runs} simulacions")
        print("=" * 65)

    for idx, scenario in enumerate(SCENARIOS, 1):
        nom  = scenario['nom']
        grup = scenario['grup']
        if verbose:
            print(f"  [{idx:02d}/{total}] {grup:15s} | {nom:25s} ...",
                  end='', flush=True)

        t0 = time.time()
        results = run_scenario(scenario, n_runs=n_runs)
        n_stops = scenario.get('N_STOPS', _m.N_STOPS)
        stats = aggregate(results, n_stops)
        elapsed = time.time() - t0

        row = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'escenari': nom,
            'grup': grup,
            'N_BUSES': scenario.get('N_BUSES', _m.N_BUSES),
            'BOARD_TIME_low': scenario.get('BOARD_TIME', _m.BOARD_TIME)[0],
            'BOARD_TIME_high': scenario.get('BOARD_TIME', _m.BOARD_TIME)[1],
            'holding': int(scenario.get('holding', False)),
            'leapfrog': int(scenario.get('leapfrog', False)),
            'variable_demand': int(scenario.get('variable_demand', False)),
            'finite_capacity': int(scenario.get('finite_capacity', False)),
            'n_runs': n_runs, **stats,
            'elapsed_s': round(elapsed, 2),
        }
        all_rows.append(row)

        if verbose:
            print(f" OK  espera={stats['avg_wait_min']:.2f}min "
                  f" CV={stats['cv_bunching']:.3f}  ({elapsed:.1f}s)")

    # Restaurem els globals per defecte
    reset_model_params()

    if verbose:
        print(f"\n  Fet! {total} escenaris completats.")

    return all_rows



#  EXPORTACIÓ A CSV

def export_csv(results: list, path: str = 'lab05_resultats.csv'):
    if not results:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\n  CSV guardat: {path}")



#  EXPORTACIÓ A JSON (per al dashboard HTML)


def export_json(results: list, path: str = 'lab05_resultats.json'):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  JSON guardat: {path}  (per al dashboard HTML)")



#  EXPORTACIÓ A GOOGLE SHEETS
#
#  Requereix 'credentials.json' (Service Account de Google Cloud):
#  1. https://console.cloud.google.com → nou projecte
#  2. Activar "Google Sheets API" i "Google Drive API"
#  3. Crear credencials → Compte de servei → descarregar JSON
#  4. Reanomenar 'credentials.json' al mateix directori
#  5. Compartir el full de Sheets amb l'email del compte de servei

SHEETS_NAME = "Lab05 - Simulacio Bus Bunching"

def export_to_sheets(results: list, creds_path: str = 'credentials.json'):
    """Puja els resultats a Google Sheets via Service Account."""
    if not Path(creds_path).exists():
        print(f"\n  No s'ha trobat '{creds_path}'.")
        print("  Segueix les instruccions al capçalera d'aquest fitxer.")
        return False
    try:
        import gspread
        from google.oauth2.service_account import Credentials

        scopes = ['https://www.googleapis.com/auth/spreadsheets', 'https://www.googleapis.com/auth/drive']
        creds  = Credentials.from_service_account_file(creds_path, scopes=scopes)
        client = gspread.authorize(creds)

        try:
            sh = client.open(SHEETS_NAME)
            sheet = sh.sheet1
            sheet.clear()
            print(f"\n  Actualitzant full: '{SHEETS_NAME}'")
        except gspread.SpreadsheetNotFound:
            sh = client.create(SHEETS_NAME)
            sheet = sh.sheet1
            print(f"\n  Nou full creat: '{SHEETS_NAME}'")

        if not results:
            return False

        headers = list(results[0].keys())
        sheet.append_row(headers)
        sheet.append_rows([[str(row.get(h, '')) for h in headers]
                           for row in results])

        url = f"https://docs.google.com/spreadsheets/d/{sh.id}"
        print(f"  Dades pujades! URL: {url}")
        return url

    except Exception as e:
        print(f"\n  Error pujant a Google Sheets: {e}")
        return False


#  PUNT D'ENTRADA

if __name__ == '__main__':
    use_sheets = '--sheets' in sys.argv
    n_runs = 10

    # Execució automàtica de tots els escenaris
    results = run_all_scenarios(n_runs=n_runs, verbose=True)

    # Exportar CSV i JSON
    export_csv(results,  'lab05_resultats.csv')
    export_json(results, 'lab05_resultats.json')

    # Google Sheets (opcional, cal --sheets i credentials.json)
    if use_sheets:
        export_to_sheets(results, 'credentials.json')
    else:
        print("\n  Per pujar a Google Sheets:")
        print("  python lab05_controlador.py --sheets")
        print("  (Requereix credentials.json - veure instruccions al fitxer)")

    print("\n  Obre 'lab05_dashboard.html' al navegador per veure els resultats.")