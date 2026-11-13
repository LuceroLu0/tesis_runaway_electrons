import requests
import time
import io
import re
import os
import shutil
import tempfile
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from lmfit import Parameters, minimize
import pandas as pd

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
        6: 'LYSO',
    }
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

def load_channel(shot_no, channel, retries=3, timeout=120):
    """Descarga la señal del scintillator por canal (tiempo en SEGUNDOS) de forma robusta.
    Intenta cargar primero el archivo .csv con pandas; si no existe o falla, carga el .wfm"""
    base_url = f"{GOLEM}/{shot_no}/Devices/Oscilloscopes/TektrMSO58-a/ch{channel}"
    # Almacenamos temporalmente los archivos descargados
    temp_dir = tempfile.gettempdir()
    # Intento 1: Descargar y leer .csv
    url_csv = f"{base_url}.csv"
    csv_path = os.path.join(temp_dir, f"golem_{shot_no}_ch{channel}.csv")
    try:
        if descargar_archivo_robusto(url_csv, csv_path, retries=retries, timeout=timeout):
            df = pd.read_csv(csv_path, header=None, names=["time", "voltage"])
            if os.path.exists(csv_path):
                os.remove(csv_path)
            return df["time"].values, df["voltage"].values
    except Exception:
        if os.path.exists(csv_path):
            os.remove(csv_path)
    # Intento 2: Descargar y leer .wfm binario
    url_wfm = f"{base_url}.wfm"
    wfm_path = os.path.join(temp_dir, f"golem_{shot_no}_ch{channel}.wfm")
    try:
        if descargar_archivo_robusto(url_wfm, wfm_path, retries=retries, timeout=timeout):
            time_arr, volts_arr = lect.readwfm(wfm_path)
            if os.path.exists(wfm_path):
                dest_dir = "./data_shots"
                os.makedirs(dest_dir, exist_ok=True)
                dest_path = os.path.join(dest_dir, os.path.basename(wfm_path))
                shutil.move(wfm_path, dest_path)
                print(f"Guardao wfm en: {dest_path}")
            return time_arr, volts_arr
    except Exception as e:
        if os.path.exists(wfm_path):
            os.remove(wfm_path)
        print(f"Advertencia: no se pudo cargar ch{channel} ni en .csv ni en .wfm para el shot {shot_no}: {e}")
    return np.array([]), np.array([])



# ----- SEPARACIÓN POR FASES -----

def fases_desde_ip(ip_data, frac_umbral=0.1, frac_flat=0.8):
    t = ip_data['time_ms'].to_numpy() / 1e3   # s
    I = ip_data['Ip'].to_numpy()
    # Identifiquemos la corriente máxima
    Imax = np.nanmax(I)
    above = I > frac_umbral * Imax
    if not above.any():
        return None
    t0 = t[above][0]
    t1 = t[above][-1]
    # Usamos la derivada para detectar flattop
    dI = np.gradient(I, t)
    # flat = (condición para la corriente) & (condición para la pendiente)
    flat = (I > frac_flat * Imax) & (np.abs(dI) < 0.2 * Imax / (t1 - t0))
    if flat.any():
        tf0 = t[flat][0]
        tf1 = t[flat][-1]
    else:
        # Si no hay flattop claro, usa el instante del máximo
        tp = t[np.nanargmax(I)]
        tf0 = tf1 = tp
    return {
        'Start-Up': (t0, tf0),
        'Flat-Top': (tf0, tf1),
        'Ramp-Down':(tf1, t1),
    }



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
    if invert==True:
        # El detector entrega pulsos negativos (PMT) -> Caso CeB
        signal = -volts * 1e3
    else:
        # El detector entrega pulsos positivos (SiPM) -> Caso LYSO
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
        distance=distance_samples
    )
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
    if centellador == "cebr":
        # CeBr detecta hasta ~100 mV
        rango_max = 250
    elif centellador == "lyso":
        # LYSO detecta hasta ~1070 mV
        rango_max = 1200
    ampl = np.linspace(0, rango_max, n_bins)
    n, edges = np.histogram(pulse_amp, bins=ampl)
    centre = (edges[1:] + edges[:-1]) / 2
    return n, edges, centre



# ----- TRANSFORMACIÓN DE keV A eV PARA ESPECTRO DE ENERGÍA (CEBR) -----

def get_voltage_detector(shot_no, parametro="U_NIM_A2", timeout=20):
    """Lee el parámetro 'voltaje del PMT' del comando del disparo.
    Devuelve el valor como float, o np.nan si no se encuentra."""
    url = f"{GOLEM}/{shot_no}/Production/Parameters/FullCommandLine"
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"[warn] shot {shot_no}: fallo al descargar FullCommandLine ({e})")
        return np.nan
    m = re.search(rf"{parametro}=(-?[\d.]+)", r.text)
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
    A, B = params['A'], params['B']
    return A * np.exp(B * x) - y

def ajustar_espectro(energia_eV, n_f, threshold_value=2):
    """Ajuste para el espectro de energías. Retorna energía promedio y máxima en eV"""
    params = Parameters()
    params.add('A', min=100, max=1e15)
    params.add('B', min=-0.05, max=0)
    fitted_params = minimize(fce, params, args=(energia_eV, n_f), method='least_squares')
    A, B = fitted_params.params['A'].value, fitted_params.params['B'].value
    max_energy = np.log(threshold_value / A) / B
    Er = -1 / B
    return A, B, Er, max_energy

