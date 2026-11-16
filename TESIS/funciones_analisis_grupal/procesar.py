import pandas as pd
from scipy import constants, signal, interpolate
import numpy as np
import requests

from funciones_analisis_individual.procesamiento import (inferir_detectores, load_data_from_url,
    load_channel, calculo_temperatura_electronica, calculo_tiempo_confinamiento, fases_desde_ip,
    get_offset_and_noise, find_pulse_peaks)
GOLEM = "http://golem.fjfi.cvut.cz/shots"



# ----- PROCESAMIENTO DE SHOTS -----

def cargar_shot(shot_no, imprimir=True):
    # Nos basamos en la función load_shot de la clase TokamakDataViewer
    """ Descarga y procesa en memoria RAM los datos de un disparo de GOLEM
    sin guardar archivos locales. Retorna el diccionario `shot_data`"""
    base_diag = f"{GOLEM}/{shot_no}/Diagnostics"

    # Primero cargamos los diagnósticos básicos (reutilizando load_data_from_url)
    bt_data = load_data_from_url(f"{base_diag}/BasicDiagnostics/Results/Bt.csv", ['time_ms', 'Bt'])
    ip_data = load_data_from_url(f"{base_diag}/BasicDiagnostics/Results/Ip.csv", ['time_ms', 'Ip'])
    u_loop_data = load_data_from_url(f"{base_diag}/BasicDiagnostics/Results/U_loop.csv", ['time_ms', 'U_loop'])
    ne_data = load_data_from_url(f"{base_diag}/Interferometry/ne_lav.csv", ['time_ms', 'ne'])
    # Luego calculamos temperatura electrónica (T_e) y tiempo de confinamiento de energía (tau_e)
    te_data = calculo_temperatura_electronica(ip_data, bt_data, u_loop_data)
    confinement_time_data = calculo_tiempo_confinamiento(ip_data, u_loop_data, ne_data)
    fases = fases_desde_ip(ip_data)

    # Finalmente cargamos CeBr y LYSO
    detectores = inferir_detectores(shot_no, imprimir=False)
    canal_cebr = detectores.get('CeBr-a') or detectores.get('CeBrA')
    canal_lyso = detectores.get('LYSO')
    t_cebr, v_cebr = load_channel(shot_no, canal_cebr)
    t_lyso, v_lyso = load_channel(shot_no, canal_lyso)
    
    # Imprimimos en pantalla
    if imprimir:
        bt_max = bt_data['Bt'].max() if not bt_data.empty else np.nan
        ip_max = ip_data['Ip'].max() if not ip_data.empty else np.nan
        ul_max = u_loop_data['U_loop'].max() if not u_loop_data.empty else np.nan
        ne_max = ne_data['ne'].max() if not ne_data.empty else np.nan
        if fases is not None:
            t_ini = fases['Start-Up'][0]
            t_fin = fases['Ramp-Down'][1]
            duracion_ms = t_fin - t_ini
            te_activo = te_data[(te_data['time_ms'] >= t_ini) & (te_data['time_ms'] <= t_fin)]
            tau_activo = confinement_time_data[
                (confinement_time_data['time_ms'] >= t_ini) & (confinement_time_data['time_ms'] <= t_fin)]
            te0_med = te_activo['Te_0'].median() if not te_activo.empty else np.nan
            te_avg_med = te_activo['Te_avg_a'].median() if not te_activo.empty else np.nan
            tau_med_us = tau_activo['tau'].median() * 1e6 if not tau_activo.empty else np.nan
        else:
            duracion_ms = te0_med = te_avg_med = tau_med_us = np.nan
        print(f"----- SHOT: {shot_no} (duración: {duracion_ms:.2f} ms) -----")
        print(f"  Bt_max     = {bt_max:.3f} T")
        print(f"  Ip_max     = {ip_max:.3f} kA")
        print(f"  U_loop_max = {ul_max:.3f} V")
        print(f"  ne_max     = {ne_max:.2e} m^-3")
        print(f"  Te_0 (med) = {te0_med:.1f} eV  |  Te_avg (med) = {te_avg_med:.1f} eV")
        print(f"  tau_e(med) = {tau_med_us:.1f} us")
        print(f"  CeBr-a (ch{canal_cebr}) : N = {len(t_cebr)} puntos")
        print(f"                t ∈ [{t_cebr.min()*1e3:.3f}, {t_cebr.max()*1e3:.3f}] ms")
        print(f"                volts ∈ [{v_cebr.min():.5f}, {v_cebr.max():.5f}] V")
        print(f"  LYSO (ch{canal_lyso}) : N = {len(t_lyso)} puntos")
        print(f"                t ∈ [{t_lyso.min()*1e3:.3f}, {t_lyso.max()*1e3:.3f}] ms")
        print(f"                volts ∈ [{v_lyso.min():.5f}, {v_lyso.max():.5f}] V")
    return {
        'Bt': bt_data,
        'Ip': ip_data,
        'U_loop': u_loop_data,
        'ne': ne_data,
        'Te': te_data,
        'confinement_time': confinement_time_data,
        'fases' : fases,
        'CeBr': (t_cebr, v_cebr),
        'LYSO' : (t_lyso, v_lyso)
    }

def procesar_grupo_shots(lista_shots, imprimir=True):
    """Procesa en memoria una lista de disparos y devuelve {shot_number: shot_data}."""
    # Creamos diccionario vacío
    datos_grupo = {}
    for shot in lista_shots:
        if imprimir:
            print(f"Cargando shot {shot}...")
        datos_grupo[shot] = cargar_shot(shot, imprimir=imprimir)
    return datos_grupo