import pandas as pd
from scipy import constants, signal, interpolate
import numpy as np
import requests

from funciones_analisis_individual.procesamiento import (inferir_detectores, load_data_from_url,
    load_channel, calculo_temperatura_electronica, calculo_tiempo_confinamiento, fases_desde_ip,
    get_offset_and_noise, find_pulse_peaks)
GOLEM = "http://golem.fjfi.cvut.cz/shots"



# ----- PROCESAMIENTO DE SHOTS -----

def contar_pulsos_por_fase(t_peaks_ms, fases):
    """Cuenta cuántos pulsos caen dentro de cada fase de Ip. Así, calcula la tasa (pulsos/ms) y duración (ms)"""
    conteos = {'Start-Up': 0, 'Flat-Top': 0, 'Ramp-Down': 0, 'Total': 0}
    duraciones = {'Start-Up': 0.0, 'Flat-Top': 0.0, 'Ramp-Down': 0.0, 'Total': 0.0}
    tasas = {'Start-Up': np.nan, 'Flat-Top': np.nan, 'Ramp-Down': np.nan, 'Total': np.nan}
    if fases is not None:
        for fase in ('Start-Up', 'Flat-Top', 'Ramp-Down'):
            if fase in fases and fases[fase] is not None:
                t_ini, t_fin = fases[fase]
                if not (np.isnan(t_ini) or np.isnan(t_fin)):
                    # Definimos bien los intérvalos
                    if fase == 'Ramp-Down':
                        mask = (t_peaks_ms >= t_ini) & (t_peaks_ms <= t_fin)
                    else:
                        mask = (t_peaks_ms >= t_ini) & (t_peaks_ms < t_fin)
                    conteos[fase] = int(np.sum(mask))
                    dt_fase = max(0.0, float(t_fin - t_ini))
                    duraciones[fase] = dt_fase
                    tasas[fase] = conteos[fase] / dt_fase if dt_fase > 0 else np.nan
        conteos['Total'] = conteos['Start-Up'] + conteos['Flat-Top'] + conteos['Ramp-Down']
        dt_total = max(0.0, float(fases['Ramp-Down'][1] - fases['Start-Up'][0]))
        duraciones['Total'] = dt_total
        tasas['Total'] = conteos['Total'] / dt_total if dt_total > 0 else np.nan
    return conteos, tasas, duraciones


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
    tau_data = calculo_tiempo_confinamiento(ip_data, u_loop_data, ne_data)
    fases = fases_desde_ip(ip_data)

    # Calculamos máximos, promedios y medianas:
    bt_max = bt_data['Bt'].max() if not bt_data.empty else np.nan
    ip_max = ip_data['Ip'].max() if not ip_data.empty else np.nan
    ul_max = u_loop_data['U_loop'].max() if not u_loop_data.empty else np.nan
    ne_max = ne_data['ne'].max() if not ne_data.empty else np.nan
    if fases is not None:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        duracion_ms = float(t_fin - t_ini)
        bt_act = bt_data[(bt_data['time_ms'] >= t_ini) & (bt_data['time_ms'] <= t_fin)]
        ip_act = ip_data[(ip_data['time_ms'] >= t_ini) & (ip_data['time_ms'] <= t_fin)]
        ul_act = u_loop_data[(u_loop_data['time_ms'] >= t_ini) & (u_loop_data['time_ms'] <= t_fin)]
        ne_act = ne_data[(ne_data['time_ms'] >= t_ini) & (ne_data['time_ms'] <= t_fin)]
        te_act = te_data[(te_data['time_ms'] >= t_ini) & (te_data['time_ms'] <= t_fin)]
        tau_act = tau_data[(tau_data['time_ms'] >= t_ini) & (tau_data['time_ms'] <= t_fin)]
        bt_mean = float(bt_act['Bt'].mean()) if not bt_act.empty else np.nan
        ip_mean = float(ip_act['Ip'].mean()) if not ip_act.empty else np.nan
        ul_mean = float(ul_act['U_loop'].mean()) if not ul_act.empty else np.nan
        ul_med = float(ul_act['U_loop'].median()) if not ul_act.empty else np.nan
        ne_mean = float(ne_act['ne'].mean()) if not ne_act.empty else np.nan
        te0_med = float(te_act['Te_0'].median()) if not te_act.empty else np.nan
        te_avg_med = float(te_act['Te_avg_a'].median()) if not te_act.empty else np.nan
        tau_med_us = float(tau_act['tau'].median() * 1e6) if not tau_act.empty else np.nan
    else:
        t_ini = t_fin = duracion_ms = np.nan
        bt_mean = ip_mean = ul_mean = ul_med = ne_mean = np.nan
        te0_med = te_avg_med = tau_med_us = np.nan

    # Finalmente cargamos CeBr y LYSO
    detectores = inferir_detectores(shot_no, imprimir=False)
    canal_cebr = detectores.get('CeBr-a') or detectores.get('CeBrA')
    canal_lyso = detectores.get('LYSO')
    t_cebr, v_cebr = load_channel(shot_no, canal_cebr)
    t_lyso, v_lyso = load_channel(shot_no, canal_lyso)
    # y vemos el conteo de pulsos HXR por fase
    if len(t_cebr) > 0:
        off_cebr, rms_cebr = get_offset_and_noise(t_cebr, v_cebr)
        _, t_picos_cebr = find_pulse_peaks(True, t_cebr, v_cebr, off_cebr, rms_cebr)
        conteos_cebr, tasas_cebr, duraciones_fases = contar_pulsos_por_fase(t_picos_cebr * 1e3, fases)
    else:
        conteos_cebr, tasas_cebr, duraciones_fases = contar_pulsos_por_fase(np.array([]), fases)
    if len(t_lyso) > 0:
        off_lyso, rms_lyso = get_offset_and_noise(t_lyso, v_lyso)
        _, t_picos_lyso = find_pulse_peaks(False, t_lyso, v_lyso, off_lyso, rms_lyso)
        conteos_lyso, tasas_lyso, _ = contar_pulsos_por_fase(t_picos_lyso * 1e3, fases)
    else:
        conteos_lyso, tasas_lyso, _ = contar_pulsos_por_fase(np.array([]), fases)  
    
    # Imprimimos en pantalla
    if imprimir:
        print(f"----- SHOT: {shot_no} -----")
        print(f"  Bt_max     = {bt_max:.3f} T        |  Bt_mean     = {bt_mean:.3f} T")
        print(f"  Ip_max     = {ip_max:.3f} kA       |  Ip_mean     = {ip_mean:.3f} kA")
        print(f"  U_loop_max = {ul_max:.2f} V        |  U_loop_mean = {ul_mean:.2f} V  (med: {ul_med:.2f} V)")
        print(f"  ne_max     = {ne_max:.2e} m^-3  |  ne_mean = {ne_mean:.2e} m^-3")
        print(f"  Te_0 (med) = {te0_med:.1f} eV       |  Te_avg (med) = {te_avg_med:.1f} eV")
        print(f"  tau_e(med) = {tau_med_us:.1f} us")
        print(f"  La descarga empezó a los {t_ini:.3f} ms y terminó a los {t_fin:.3f} ms")
        for nombre, (t_inicio, t_fin) in fases.items():
            print(f"  {nombre} : [{t_inicio:.3f}, {t_fin:.3f}] ms")
        print(f"  Duración total: {duracion_ms:.3f} ms")
        print(f"  CeBr-a (ch{canal_cebr}): pulsos = {conteos_cebr['Total']} ({tasas_cebr['Total']:.1f}/ms)")
        print(f"    Start-Up: {conteos_cebr['Start-Up']} ({tasas_cebr['Start-Up']:.1f}/ms)")
        print(f"    Flat-Top: {conteos_cebr['Flat-Top']} ({tasas_cebr['Flat-Top']:.1f}/ms)")
        print(f"    Ramp-Down: {conteos_cebr['Ramp-Down']} ({tasas_cebr['Ramp-Down']:.1f}/ms)")
        print(f"  LYSO   (ch{canal_lyso}): pulsos = {conteos_lyso['Total']} ({tasas_lyso['Total']:.1f}/ms)")
        print(f"    Start-Up: {conteos_lyso['Start-Up']} ({tasas_lyso['Start-Up']:.1f}/ms)")
        print(f"    Flat-Top: {conteos_lyso['Flat-Top']} ({tasas_lyso['Flat-Top']:.1f}/ms)")
        print(f"    Ramp-Down: {conteos_lyso['Ramp-Down']} ({tasas_lyso['Ramp-Down']:.1f}/ms)\n")
    return {
        'Bt': bt_data,
        'Bt_max': bt_max,
        'Bt_mean': bt_mean,
        'Ip': ip_data,
        'Ip_max': ip_max,
        'Ip_mean': ip_mean,
        'U_loop': u_loop_data,
        'U_loop_max': ul_max,
        'U_loop_mean': ul_mean,
        'U_loop_med': ul_med,
        'ne': ne_data,
        'ne_max': ne_max,
        'ne_mean': ne_mean,
        'Te': te_data,
        'Te0_med': te0_med,
        'Te_avg_med': te_avg_med,
        'confinement_time': tau_data,
        'tau_med_us': tau_med_us,
        'fases': fases,
        'duraciones_fases': duraciones_fases,
        'CeBr': (t_cebr, v_cebr),
        'LYSO': (t_lyso, v_lyso),
        'conteos_hxr': conteos_cebr,
        'conteos_lyso': conteos_lyso,
        'tasas_hxr': tasas_cebr,
        'tasas_lyso': tasas_lyso}


def procesar_grupo_shots(lista_shots, imprimir=True):
    """Procesa en memoria una lista de disparos y devuelve {shot_number: shot_data}."""
    # Creamos diccionario vacío
    datos_grupo = {}
    for shot in lista_shots:
        if imprimir:
            print(f"Cargando shot {shot}...")
        datos_grupo[shot] = cargar_shot(shot, imprimir=imprimir)
    return datos_grupo