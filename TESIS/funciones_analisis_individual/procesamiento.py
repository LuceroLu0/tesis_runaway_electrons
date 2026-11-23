import requests
import time
import io
import re
import os
import numpy as np
import pandas as pd
from scipy import constants, signal, interpolate
from scipy.signal import find_peaks
from lmfit import Parameters, minimize

from funciones_analisis_individual import lectura_wfm as lect
GOLEM = "http://golem.fjfi.cvut.cz/shots"



# ----- IDENTIFICAR CANAL -----

def detectar_canales_scintillation(shot_no, timeout=10, imprimir=True):
    """Prueba cada canal posible y devuelve un dict con los canales que existen para ese shot.
    Busca primero .csv y, si no está disponible, busca .wfm"""
    base_url = f"{GOLEM}/{shot_no}/Devices/Oscilloscopes/TektrMSO58-a"
    canales_posibles=(2, 3, 4, 5, 6)
    canales_disponibles = {}
    for ch in canales_posibles:
        ext_encontrada = None
        url_final = None
        headers_res = None
        # Iteración de respaldo: intenta primero .csv y luego .wfm
        for ext in ['.csv', '.wfm']:
            url = f"{base_url}/ch{ch}{ext}"
            try:
                r = requests.head(url, timeout=timeout, allow_redirects=True)
                if r.status_code == 200:
                    ext_encontrada = ext
                    url_final = url
                    headers_res = r.headers
                    break  # Si encuentra el formato, detiene la búsqueda para este canal
            except requests.exceptions.RequestException:
                continue
        if ext_encontrada:
            canales_disponibles[ch] = {
                'url': url_final,
                'extension': ext_encontrada,
                'tamano': headers_res.get('Content-Length', 'desconocido')
            }
            if imprimir:
                print(f"  ✓ Canal ch{ch} disponible ({ext_encontrada}) en {shot_no}")
        else:
            if imprimir:
                print(f"  ✗ Canal ch{ch} no disponible ni en .csv ni en .wfm")
    return canales_disponibles

def inferir_detectores(shot_no, timeout=10, imprimir=True):
    """Infiere qué detector está en qué canal usando el archivo .sh del shot.
    Si no se puede leer el .sh, hace detección por prueba"""
    # Intento 1: leer el script de análisis del shot
    url_sh = f"{GOLEM}/{shot_no}/Diagnostics/ScintillationProbes/analysis.sh"
    try:
        r = requests.get(url_sh, timeout=timeout)
        r.raise_for_status()
        contenido = r.text
        # Buscar patrones como "CeBr-a,3" o "channel=3" o "CeBr:A=3"
        detectores = {}
        # Estrategia alternativa: buscar líneas tipo "CeBr-a" y "ch\d"
        for match in re.finditer(r'(CeBr-?[ab]?|YAP-?a?|NaITl-?a?|LYSO)[\s:=,]+(?:ch)?(\d+)', contenido, re.IGNORECASE):
            nombre = match.group(1).strip()
            canal = int(match.group(2))
            detectores[nombre] = canal
            if imprimir == True:
                print(f"  Detectado: {nombre} → ch{canal} (desde .sh)")
        if detectores:
            return detectores         
    except requests.exceptions.RequestException as e:
        if imprimir == True:
            print(f"  No se pudo leer {url_sh}: {e}")
    # Intento 2: detección por prueba
    if imprimir == True:
        print(f"  Infiriendo canales por disponibilidad...")
    canales = detectar_canales_scintillation(shot_no, timeout=timeout, imprimir=True)   # Cambiar a False para no imprimir tanto cuando ya todo vaya bien
    # Mapeo por convención (asumiendo la configuración típica de GOLEM)
    # ¡OJO! Esto es un fallback, no siempre es correcto
    mapeo_convencional = {
        2: 'YAP-a',
        3: 'CeBr-a',
        4: 'CeBr-b',
        5: 'NaITl-a',
        6: 'LYSO'}
    detectores = {mapeo_convencional[ch]: ch for ch in canales if ch in mapeo_convencional}
    return detectores



# ----- CARGA DE DATOS -----

def load_data_from_url(url, column_names, timeout=30, retries=3, **kwargs):
    """Descarga archivos pequeños desde una URL del servidor GOLEM, soportando reintentos ante desconexiones"""
    for intento in range(retries):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return pd.read_csv(io.StringIO(response.text), header=None, names=column_names, **kwargs)
        except requests.exceptions.RequestException as e:
            if intento < retries - 1:
                time.sleep(1)
            else:
                print(f"Advertencia: No se pudo cargar desde {url}. Error: {e}")
                return pd.DataFrame(columns=column_names)

def load_bt(shot_no):
    """Descarga el campo magnético toroidal (tiempo en MILISEGUNDOS)"""
    base_url = f"{GOLEM}/{shot_no}/Diagnostics"
    bt_data = load_data_from_url(f"{base_url}/BasicDiagnostics/Results/Bt.csv", ['time_ms', 'Bt'])
    return bt_data

def load_ip(shot_no):
    """Descarga la corriente de plasma (tiempo en MILISEGUNDOS)"""
    base_url = f"{GOLEM}/{shot_no}/Diagnostics"
    ip_data = load_data_from_url(f"{base_url}/BasicDiagnostics/Results/Ip.csv", ['time_ms', 'Ip'])
    return ip_data

def load_u_loop(shot_no):
    """Descarga el voltaje de loop (tiempo en MILISEGUNDOS)"""
    base_url = f"{GOLEM}/{shot_no}/Diagnostics"
    u_loop_data = load_data_from_url(f"{base_url}/BasicDiagnostics/Results/U_loop.csv", ['time_ms', 'U_loop'])
    return u_loop_data

def load_ne(shot_no):
    """Descarga la densidad electrónica (tiempo en MILISEGUNDOS)"""
    base_url = f"{GOLEM}/{shot_no}/Diagnostics"
    ne_data = load_data_from_url(f"{base_url}/Interferometry/ne_lav.csv", ['time_ms', 'ne'])
    return ne_data

def descargar_archivo_robusto(url, destino_path, retries=3, timeout=90, chunk_size=1024 * 1024):
    # La IA sugirió esta función para evitar errores por disponibilidad de recursos.
    """Descarga un archivo por partes (chunks) soportando reintentos en caso de caídas de red."""
    for intento in range(retries):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                if r.status_code == 200:
                    with open(destino_path, 'wb') as f:
                        for chunk in r.iter_content(chunk_size=chunk_size):
                            if chunk:
                                f.write(chunk)
                    return True
                elif r.status_code == 404:
                    return False
        except (requests.exceptions.RequestException, requests.exceptions.ChunkedEncodingError):
            if intento < retries - 1:
                time.sleep(2)  # Pausa de 2 segundos antes de reintentar
                continue
    return False

def load_channel(shot_no, channel, retries=3, timeout=120, forzar_descarga=False):
    """Descarga la señal del scintillator por canal (tiempo en SEGUNDOS) de forma robusta.
    1) Primero busca en local (dest_dir) si existe el archivo en .csv o .wfm para funcionar sin internet.
    2) Si no existe localmente, descarga .csv o .wfm y lo guarda en dest_dir."""
    # Primero hagamos una lectura rápida desde caché local
    dest_dir = "./data_shots"
    os.makedirs(dest_dir, exist_ok=True)
    csv_path = os.path.join(dest_dir, f"golem_{shot_no}_ch{channel}.csv")
    wfm_path = os.path.join(dest_dir, f"golem_{shot_no}_ch{channel}.wfm")
    if not forzar_descarga:
        if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
            try:
                df = pd.read_csv(csv_path, header=None, names=["time", "voltage"])
                return df["time"].values, df["voltage"].values
            except Exception as e:
                print(f"Advertencia: {csv_path} local corrupto ({e}), se reintentará descarga...")
        if os.path.exists(wfm_path) and os.path.getsize(wfm_path) > 0:
            try:
                return lect.readwfm(wfm_path)
            except MemoryError:
                print(f"  [RAM] Memoria insuficiente para abrir {wfm_path}. Libera RAM y reintenta.")
                return np.array([]), np.array([])
            except Exception as e:
                print(f"Advertencia: {wfm_path} local corrupto ({e}), se reintentará descarga...")
    # Ahora sí, descargamos desde GOLEM y guardamos
    base_url = f"{GOLEM}/{shot_no}/Devices/Oscilloscopes/TektrMSO58-a/ch{channel}"
    # Intento 1: Descargar, leer y guardar .csv
    url_csv = f"{base_url}.csv"
    try:
        if descargar_archivo_robusto(url_csv, csv_path, retries=retries, timeout=timeout):
            df = pd.read_csv(csv_path, header=None, names=["time", "voltage"])
            print(f"Guardado csv en: {csv_path}")
            return df["time"].values, df["voltage"].values
    except Exception:
        if os.path.exists(csv_path):
            os.remove(csv_path)
    # Intento 2: Descargar, leer y guardar .wfm binario
    url_wfm = f"{base_url}.wfm"
    try:
        if descargar_archivo_robusto(url_wfm, wfm_path, retries=retries, timeout=timeout):
            time_arr, volts_arr = lect.readwfm(wfm_path)
            print(f"Guardado wfm en: {wfm_path}")
            return time_arr, volts_arr
    except Exception as e:
        if os.path.exists(wfm_path):
            os.remove(wfm_path)
        print(f"Advertencia: no se pudo cargar ch{channel} ni en .csv ni en .wfm para el shot {shot_no}: {e}")
    return np.array([]), np.array([])

# Los siguientes diagnósticos se calculan, no se cargan directamente como los anteriores

## ~~~~~ EXTRAÍDO Y MODIFICADO DEL VISUALIZADOR BÁSICO DE GOLEM ~~~~~
def electron_temperature_Spitzer_eV(eta_measured, Z_eff=3, eps=0, coulomb_logarithm=14):
    """Calcula Te [eV] a partir de la resistividad de Spitzer"""
    if not isinstance(eta_measured, pd.Series) or eta_measured.empty:
        return pd.Series(dtype=float)
    eta_s = eta_measured / Z_eff * (1 - np.sqrt(eps))**2
    term = 1.96 * constants.epsilon_0**2 / (np.sqrt(constants.m_e) * constants.elementary_charge**2 * coulomb_logarithm)
    Te_eV = (term * eta_s)**(-2 / 3) / (constants.elementary_charge * 2 * np.pi)
    return Te_eV.replace([np.inf, -np.inf], np.nan)

def calculo_temperatura_electronica(ip_data, bt_data, u_loop_data):
    if not ip_data.empty and not u_loop_data.empty:
        combined_data = pd.merge(ip_data, u_loop_data, on='time_ms', how='outer')
        combined_data = pd.merge(combined_data, bt_data, on='time_ms', how='outer').interpolate().fillna(0)
        R0, a0, nu = 0.4, 0.085, 2
        combined_data['R'], combined_data['a'] = R0, a0
        combined_data['j_avg_a'] = combined_data['Ip'] * 1e3 / (np.pi * combined_data['a']**2)
        combined_data['j_0'] = combined_data['j_avg_a'] * (nu + 1)
        l_i = np.log(1.65 + 0.89 * nu)
        combined_data['L_p'] = constants.mu_0 * combined_data['R'] * (np.log(8 * combined_data['R'] / combined_data['a']) - 7/4 + l_i / 2)
        dt = np.diff(combined_data['time_ms'].values[:2]).item() if len(combined_data['time_ms'].values) > 1 else 1.0
        n_win = max(5, int(0.5 / dt) + (1 - int(0.5 / dt) % 2)) if dt > 0 else 5
        combined_data['dIp_dt'] = signal.savgol_filter(combined_data['Ip'] * 1e3, n_win, 3, 1, delta=dt * 1e-3)
        combined_data['E_phi'] = (combined_data['U_loop'] - combined_data['L_p'] * combined_data['dIp_dt']) / (2 * np.pi * combined_data['R'])
        combined_data['eta_0'] = combined_data['E_phi'] / combined_data['j_0'].replace(0, np.nan)
        combined_data['eta_avg_a'] = combined_data['E_phi'] / combined_data['j_avg_a'].replace(0, np.nan)
        combined_data['Te_0'] = electron_temperature_Spitzer_eV(combined_data['eta_0'], eps=combined_data['a']/combined_data['R'])
        combined_data['Te_avg_a'] = electron_temperature_Spitzer_eV(combined_data['eta_avg_a'], eps=combined_data['a']/combined_data['R'])
        te_data = combined_data[['time_ms', 'Te_0', 'Te_avg_a']]
    else:
        te_data = pd.DataFrame(columns=['time_ms', 'Te_0', 'Te_avg_a'])
    return te_data

def calculo_tiempo_confinamiento(ip_data, u_loop_data, ne_data):
    if not ne_data.empty and not ip_data.empty and not u_loop_data.empty:
        Ip_interp = interpolate.interp1d(ip_data['time_ms'], ip_data['Ip'], bounds_error=False, fill_value=np.nan)(ne_data['time_ms'])
        U_l_interp = interpolate.interp1d(u_loop_data['time_ms'], u_loop_data['U_loop'], bounds_error=False, fill_value=np.nan)(ne_data['time_ms'])
        valid_idx = (ne_data['ne'] > 0) & (Ip_interp > 0) & (U_l_interp > 0)
        tau = (1.0345 * ne_data['ne'][valid_idx]) / (16e19 * Ip_interp[valid_idx]**(1/3) * U_l_interp[valid_idx]**(5/3))
        confinement_time_data = pd.DataFrame({'time_ms': ne_data['time_ms'][valid_idx], 'tau': tau.values})
    else:
        confinement_time_data = pd.DataFrame(columns=['time_ms', 'tau'])
    return confinement_time_data

## ~~~~~ ~~~~~



# ----- SEPARACIÓN POR FASES -----

def corregir_offset_ip(ip_data, noise_time_ms=2.0):
    """Devuelve t_ms e Ip corregida (en kA) descontando el offset basal pre-plasma (t<2ms)."""
    t_ms = ip_data['time_ms'].to_numpy()
    I_raw = ip_data['Ip'].to_numpy()
    pre = t_ms < noise_time_ms
    offset = np.nanmean(I_raw[pre]) if np.any(pre) else 0.0
    return t_ms, (I_raw - offset)

def find_plasma_formation_time(ip_data, threshold=0.01):
    """Encuentra el tiempo [ms] donde Ip comienza a aumentar significativamente,
    i.e, cuando supera threshold * Ip_max"""
    # Función extraída y modificada desde el visualizador básico de GOLEM
    if ip_data.empty or 'Ip' not in ip_data.columns:
        return np.nan
    time, ip = corregir_offset_ip(ip_data)
    max_ip = np.nanmax(ip)
    if not np.isfinite(max_ip) or max_ip <= 0:
        return np.nan
    # Threshold : fracción de Ip,max que consideraremos como el comienzo de la formación del plasma
    above = np.where(ip > threshold * max_ip)[0]
    return float(time[above[0]]) if len(above) > 0 else np.nan

def fases_desde_ip(ip_data, frac_inicio=0.03, frac_umbral=0.05, frac_flat_inicio=0.80, frac_pendiente_codo=0.15,
                   frac_altura_pico=0.65, prominencia_rel=0.008, dist_picos_ms=0.15, margen_fin_ms=0.10):
    """Separa la descarga en Start-Up, Flat-Top y Ramp_Dowm (tiempo en MILISEGUNDOS)"""
    # La IA ayudó porque no lograba establecer bien el inicio del ramp-down.
    # En esta versión, el inicio del ramp-down se fija en el último peak detectado antes de la caída
    # brusca de Ip (si estamos en caso de dientes de sierra), o en el último codo
    if ip_data.empty or 'Ip' not in ip_data.columns:
        return None
    t, I = corregir_offset_ip(ip_data)
    # Identificamos la corriente máxima
    Imax = np.nanmax(I)
    if not np.isfinite(Imax) or Imax <= 0:
        return None
    # y la pendiente
    dt = float(np.nanmedian(np.diff(t))) if len(t) > 1 else 0.01
    dt = max(dt, 1e-5)
    # Ahora sí, primero filtramos según inicio de la descarga (t0)
    above_start = np.where(I > frac_inicio * Imax)[0]
    if len(above_start) == 0:
        return None
    idx_t0 = int(above_start[0])
    t0 = float(t[idx_t0])
    # Segundo, hacemos un suavizado Savitzky-Golay:
    # - I_smooth (~0.4 ms): tendencia general y derivadas sin ruido
    # - I_pk (~0.06 ms): preserva crestas rápidas de dientes de sierra
    max_len_impar = len(I) - (1 - len(I) % 2)
    win_smooth = min(max(5, int(round(0.40 / dt)) | 1), max_len_impar)
    I_smooth = signal.savgol_filter(I, win_smooth, polyorder=3) if win_smooth >= 5 else I.copy()
    if dt <= 0.015 and max_len_impar >= 5:
        win_pk = min(max(5, int(round(0.06 / dt)) | 1), max_len_impar)
        I_pk = signal.savgol_filter(I, win_pk, polyorder=2)
    else:
        I_pk = I.copy()
    idx_peak = int(np.nanargmax(I_smooth))
    tp = float(t[idx_peak])
    # Tercero, calculamos el fin del plasma (t1) posterior al máximo
    post_peak_mask = t >= tp
    below_end = np.where(post_peak_mask & (I_smooth <= frac_umbral * Imax))[0]
    if len(below_end) > 0:
        idx_fin = int(below_end[0])
        t1 = float(t[idx_fin]) + margen_fin_ms
    else:
        idx_post = np.where(post_peak_mask)[0]
        if len(idx_post) > 0:
            idx_fin = int(idx_post[int(np.nanargmin(I_smooth[idx_post]))])
            t1 = float(t[idx_fin]) + margen_fin_ms
        else:
            idx_fin = len(t) - 1
            t1 = float(t[-1])
    t1 = min(t1, float(t[-1]))
    # Luego ya podemos definir el inicio del Flat-Top (tf0):
    # Comparamos la pendiente local con la tasa característica de subida en Start-Up
    dI = np.gradient(I_smooth, t)
    if idx_peak > idx_t0:
        pendiente_subida = float(np.nanpercentile(dI[idx_t0 : idx_peak + 1], 85))
    else:
        pendiente_subida = Imax / max(tp - t0, 0.1)
    inicio_flat = np.where(
        (t >= t0) & (t <= tp) &
        (I_smooth >= frac_flat_inicio * Imax) &
        (dI <= 0.25 * pendiente_subida))[0]
    if len(inicio_flat) > 0 and idx_fin > idx_t0:
        idx_tf0 = int(inicio_flat[0])
        tf0 = float(t[idx_tf0])
        # Ahora sí ya podemos ver el fin del Flat-Top / inicio del Ramp-Down (tf1):
        # a) Ubicamos la caída final empinada (donde Ip cruza 0.65*Imax por última vez)
        bajada = -dI
        altos = np.where((np.arange(len(I)) >= idx_tf0) &
                         (np.arange(len(I)) <= idx_fin) &
                         (I_smooth >= frac_altura_pico * Imax))[0]
        idx_ultimo_alto = int(altos[-1]) if len(altos) > 0 else idx_peak
        tramo_caida = bajada[idx_ultimo_alto : idx_fin + 1]
        if len(tramo_caida) > 0 and np.nanmax(tramo_caida) > 0:
            idx_steep = idx_ultimo_alto + int(np.nanargmax(tramo_caida))
            max_bajada = float(bajada[idx_steep])
        else:
            idx_steep = idx_fin
            max_bajada = float(np.nanmax(bajada[idx_tf0 : idx_fin + 1]))
        # b) Retrocedemos desde la caída empinada hasta que la pendiente se aplane
        bajada_rev = bajada[idx_tf0 : idx_steep + 1][::-1]
        codo_rev = np.where(bajada_rev <= frac_pendiente_codo * max_bajada)[0]
        idx_codo = (idx_steep - int(codo_rev[0])) if len(codo_rev) > 0 else idx_ultimo_alto
        # c) Hacemos un refinamiento local: si hay un diente de sierra pegado al codo (como el shot 46470), lo toma;
        # si la curva es lisa (como el shot 50958), ubica la esquina exacta por curvatura.
        win_busqueda = max(3, int(round(0.70 / dt)))
        i_ini_pk = max(idx_tf0 - 2, idx_codo - win_busqueda)
        i_fin_pk = min(idx_fin, idx_steep)
        dist_samples = max(1, int(round(dist_picos_ms / dt)))
        peaks_codo, _ = find_peaks(
            I_pk[i_ini_pk : i_fin_pk + 1],
            height=frac_altura_pico * Imax,
            prominence=prominencia_rel * Imax,
            distance=dist_samples)
        if len(peaks_codo) > 0:
            # Último diente de sierra justo antes de la caída brusca
            idx_fin_flat = i_ini_pk + int(peaks_codo[-1])
        else:
            # Usamos método geométrico de la cuerda (Kneedle): máxima altura sobre la cuerda local
            rad = max(3, int(round(0.35 / dt)))
            i_a = max(idx_tf0, idx_codo - rad)
            i_b = min(idx_fin, idx_codo + rad)
            if i_b > i_a + 1:
                t_loc = t[i_a : i_b + 1]
                y_loc = I_pk[i_a : i_b + 1]
                cuerda = y_loc[0] + (y_loc[-1] - y_loc[0]) * (t_loc - t_loc[0]) / max(t_loc[-1] - t_loc[0], 1e-6)
                idx_fin_flat = i_a + int(np.nanargmax(y_loc - cuerda))
            else:
                idx_fin_flat = idx_codo
        idx_fin_flat = max(idx_tf0, idx_fin_flat)
        tf1 = float(t[idx_fin_flat])
        if (tf1 - tf0) < 0.20:
            tf0 = tf1 = tp
    else:
        tf0 = tf1 = tp
    # Por si no hay flat-top:
    if (tf1 - tf0) < 0.20:
        # Usa I_pk (suavizado fino) para clavar el vértice exacto del pico
        idx_apex = int(np.nanargmax(I_pk[idx_t0 : idx_fin + 1])) + idx_t0
        tf0 = tf1 = float(t[idx_apex])
            
    return {
        'Start-Up': (t0, tf0),
        'Flat-Top': (tf0, tf1),
        'Ramp-Down': (tf1, t1)}



# ----- CÁLCULOS HISTOGRAMA -----

def get_offset_and_noise(t, y_vals, noise_time=5e-3):
    """Estima el offset y el RMS del ruido en la fase pre-plasma (en V)"""
    # Seleccionamos la parte de la señal antes de noise_time (fase sin plasma)
    y_noise = y_vals[t < noise_time]
    # Limpiamos (reemplazamos nan, +inf y -inf por 0 para no arruinar los cálculos)
    y_noise = np.nan_to_num(y_noise, posinf=0, neginf=0)
    # Calculamos el promedio
    offset = np.mean(y_noise)
    signal_centered = y_noise - offset
    rms_noise = np.std(signal_centered)
    return offset, rms_noise

def find_pulse_peaks(invert, time, volts, offset, rms_noise, k=3.5, min_dist_sec=1e-6):
    """Encuentra los peaks en los pulsos de centelleo de forma adaptativa.
    Devuelve amplitudes (en mV) y tiempos (en s)"""
    # Orientamos y convertimos la señal a mV
    if invert==True:                # El detector entrega pulsos negativos (PMT) -> Caso CeB
        signal = -volts * 1e3
    else:                           # El detector entrega pulsos positivos (SiPM) -> Caso LYSO
        signal = volts * 1e3
    # Restamos offset estimado para evaluar altura sobre la línea base
    offset = (-offset if invert else offset) * 1e3
    signal_centered = signal - offset
    # Calculamos distancia en muestras según el dt real del shot
    dt = time[1] - time[0]
    distance_samples = max(1, int(min_dist_sec / dt))
    # Ahora sí, definimos umbrales de detección (k sigmas sobre la línea base real)
    threshold = k * rms_noise * 1e3
    # Detectamos peaks exigiendo prominencia y altura sobre el offset
    locs, _ = find_peaks(
        signal_centered, 
        prominence=threshold, 
        height=threshold, 
        distance=distance_samples)
    amplitudes = signal[locs]  # Amplitud cruda en mV (para mantener coherencia con el histograma)
    tiempos = time[locs]
    return amplitudes, tiempos

def choose_n_bins(n_pulsos):
    """A partir del número de pulsos escoge un número de bins adecuado"""
    factor = 7    # Parámetro que podemos adecuar
    num_bins = factor * np.sqrt(n_pulsos)
    # Por si acaso, queremos prevenir irnos a casos muy extremos, así que ponemos límites
    n_bins = np.clip(num_bins, 20, 150)
    return int(n_bins)

def find_edges_hist(pulse_amp, centellador, n_bins):
    """Recibe las amplitudes de los peaks en mV y calcula n y edges necesarios para graficar posteriormente el histograma"""
    if centellador == "cebr":               # CeBr detecta hasta ~100 mV
        rango_max = 250
    elif centellador == "lyso":             # LYSO detecta hasta ~1070 mV
        rango_max = 1200
    ampl = np.linspace(0, rango_max, n_bins)
    n, edges = np.histogram(pulse_amp, bins=ampl)
    centre = (edges[1:] + edges[:-1]) / 2
    return n, edges, centre



# ----- TRANSFORMACIÓN DE keV A eV PARA ESPECTRO DE ENERGÍA (CEBR) -----

def get_voltage_detector(shot_no, parametro="U_NIM_A2", timeout=20, forzar_descarga=False):
    """Lee el parámetro 'voltaje del PMT' del comando del disparo, desde caché local o desde GOLEM"""
    # Revisemos si ya lo tenemos descargado
    dest_dir = "./data_shots"
    os.makedirs(dest_dir, exist_ok=True)
    txt_path = os.path.join(dest_dir, f"golem_{shot_no}_FullCommandLine.txt")
    texto = None
    if not forzar_descarga and os.path.exists(txt_path) and os.path.getsize(txt_path) > 0:
        try:
            with open(txt_path, "r", encoding="utf-8") as f:
                texto = f.read()
        except Exception:
            texto = None
    # Descargamos y guardamos si no está
    if texto is None:
        url = f"{GOLEM}/{shot_no}/Production/Parameters/FullCommandLine"
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            texto = r.text
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(texto)
        except requests.exceptions.RequestException as e:
            print(f"[warn] shot {shot_no}: fallo al descargar FullCommandLine ({e})")
            return np.nan
    # Ahora sí, extraemos el voltaje del detector
    m = re.search(rf"{parametro}=(-?[\d.]+)", texto)
    if m is None:
        print(f"[warn] shot {shot_no}: {parametro} no encontrado")
        return np.nan
    return float(m.group(1))

def VoltokeV_CeBr(z, voldet_V):
    """Convierte el voltaje (o altura) de pulso z (mV) a energía (keV) para el CeBr"""
    a, b, c, d, f = 1593.78, -6.19274, -0.384572, 0.00572227, 0.00111747
    x = voldet_V
    return -(a + b*x + d*x**2 - z) / (c + f*x)

def filter_bins(energia_keV, n_bins, n_min=2):
    """Filtra bins estadísticamente confiables y a la izquierda del peak con más cuentas."""
    mask = n_bins > n_min
    energia_f, n_f = energia_keV[mask], n_bins[mask]
    if len(n_f) == 0:
        print("  [warn] El filtro no dejó ningún bin con cuentas suficientes.")
        return np.array([]), np.array([])
    peak = np.argmax(n_f)
    mask = energia_f >= energia_f[peak]
    return energia_f[mask], n_f[mask]

def fce(params, x, y):
    """Devuelve un array de residuos (de la forma modelo - datos) para que fit minimice los cuadrados de estos"""
    # Esta función viene de uno de los ipynb del equipo de GOLEM.
    A, B = params['A'], params['B']
    return A * np.exp(B * x) - y

def ajustar_espectro(energia_eV, n_f, threshold_value=2):
    """Ajuste para el espectro de energías. Retorna energía promedio y máxima en eV"""
    # Esta función viene de uno de los ipynb del equipo de GOLEM.
    params = Parameters()
    params.add('A', min=100, max=1e15)
    params.add('B', min=-0.05, max=0)
    fitted_params = minimize(fce, params, args=(energia_eV, n_f), method='least_squares')
    A, B = fitted_params.params['A'].value, fitted_params.params['B'].value
    max_energy = np.log(threshold_value / A) / B
    Er = -1 / B
    return A, B, Er, max_energy