"""
=============================================================
 Servidor Flask
 Pont REST entre el dashboard HTML i el model de simulació

 Ús:
   python lab05_servidor.py
   Obre el navegador a: http://localhost:5000

 Endpoints:
   GET  /            → dashboard HTML
   POST /simular     → executa una simulació amb els paràmetres rebuts
   POST /escenaris   → executa tots els escenaris predefinits
   GET  /historial   → retorna l'historial de la sessió
   DELETE /historial → neteja l'historial
=============================================================
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, send_file
from datetime import datetime

import pyMillora as _m
from lab05_controlador import (
    run_scenario, aggregate,
    set_model_params, reset_model_params,
    SCENARIOS,
)

app     = Flask(__name__)
historial = []   # memòria de la sessió (es reseteja en reiniciar el servidor)

BOARD_PRESETS = {
    'rapid': (0.3, 0.7),
    'mig':   (0.5, 1.0),
    'lent':  (0.8, 1.2),
}

# Dashboard HTML
@app.route('/')
def index():
    return send_file('lab05_dashboard.html')

# Simulació individual
@app.route('/simular', methods=['POST'])
def simular():
    p   = request.get_json(force=True)
    bt  = BOARD_PRESETS.get(p.get('board_time', 'rapid'), (0.3, 0.7))

    scenario = {
        'N_BUSES':         int(p.get('n_buses',      8)),
        'BOARD_TIME':      bt,
        'HOLDING_GAP':     int(p.get('holding_gap',  25)),
        'variable_demand': bool(p.get('variable_demand', False)),
        'finite_capacity': bool(p.get('finite_capacity', False)),
        'holding':         bool(p.get('holding',     False)),
        'leapfrog':        bool(p.get('leapfrog',    False)),
    }
    n_runs = max(1, int(p.get('n_runs', 10)))

    try:
        results = run_scenario(scenario, n_runs=n_runs)
        stats   = aggregate(results, _m.N_STOPS)
    except Exception as e:
        reset_model_params()
        return jsonify({'ok': False, 'error': str(e)}), 500
    finally:
        reset_model_params()

    entry = {
        'id':         len(historial) + 1,
        'timestamp':  datetime.now().strftime('%H:%M:%S'),
        'n_buses':    scenario['N_BUSES'],
        'board_time': p.get('board_time', 'rapid'),
        'holding_gap':scenario['HOLDING_GAP'],
        'holding':    scenario['holding'],
        'leapfrog':   scenario['leapfrog'],
        'var_demand': scenario['variable_demand'],
        'fin_cap':    scenario['finite_capacity'],
        'n_runs':     n_runs,
        **stats,
    }
    historial.append(entry)
    return jsonify({'ok': True, 'entry': entry, 'historial': historial})

# Tots els escenaris predefinits
@app.route('/escenaris', methods=['POST'])
def escenaris():
    rows = []
    for sc in SCENARIOS:
        try:
            results = run_scenario(sc, n_runs=10)
            stats   = aggregate(results, sc.get('N_STOPS', _m.N_STOPS))
        except Exception:
            stats   = {k: 0.0 for k in ('avg_wait_min','std_wait_min',
                       'cv_bunching','std_cv','avg_headway_min',
                       'std_headway_min','avg_rejected')}
        rows.append({
            'escenari': sc['nom'],
            'grup':     sc['grup'],
            'N_BUSES':  sc.get('N_BUSES', 8),
            'holding':  int(sc.get('holding',  False)),
            'leapfrog': int(sc.get('leapfrog', False)),
            **stats,
        })
    reset_model_params()
    return jsonify({'ok': True, 'results': rows})

# Historial de la sessió
@app.route('/historial', methods=['GET'])
def get_historial():
    return jsonify(historial)

@app.route('/historial', methods=['DELETE'])
def clear_historial():
    historial.clear()
    return jsonify({'ok': True})

# Punt d'entrada
if __name__ == '__main__':
    print("=" * 55)
    print("  Lab05 - Servidor de Simulació Bus Bunching")
    print("  Obre el navegador a: http://localhost:5000")
    print("  Ctrl+C per aturar el servidor")
    print("=" * 55)
    app.run(debug=False, port=5000, threaded=False)