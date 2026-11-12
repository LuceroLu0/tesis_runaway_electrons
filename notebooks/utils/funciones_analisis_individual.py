# !/usr/bin/env python
# coding: utf-8

import requests
import time
import io
import re
import os
import tempfile
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib.gridspec import GridSpec
import struct
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from lmfit import Parameters, minimize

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



## ~~~~~ Extraído de diagnostics_runaways_JV.ipynb para leer archivos .wfm ~~~~~

class WfmReadError(Exception):
    """Excepción para errores inesperados en el formato del archivo .wfm"""
    pass

def decode_header(header_bytes):
    """Decodifica la cabecera de 838 bytes de un archivo WFM v3 de Tektronix.
    Retorna un diccionario de metadatos .wfm"""
    wfm_info = {}
    if len(header_bytes) != 838:
        raise WfmReadError('wfm header bytes not 838')
    wfm_info['byte_order'] = struct.unpack_from('H', header_bytes, offset=0)[0]
    wfm_info['version'] = struct.unpack_from('8s', header_bytes, offset=2)[0]
    wfm_info['imp_dim_count'] = struct.unpack_from('I', header_bytes, offset=114)[0]
    wfm_info['exp_dim_count'] = struct.unpack_from('I', header_bytes, offset=118)[0]
    wfm_info['record_type'] = struct.unpack_from('I', header_bytes, offset=122)[0]
    wfm_info['exp_dim_1_type'] = struct.unpack_from('I', header_bytes, offset=244)[0]
    wfm_info['time_base_1'] = struct.unpack_from('I', header_bytes, offset=768)[0]
    wfm_info['fastframe'] = struct.unpack_from('I', header_bytes, offset=78)[0]
    wfm_info['Frames'] = struct.unpack_from('I', header_bytes, offset=72)[0] + 1
    wfm_info['summary_frame'] = struct.unpack_from('h', header_bytes, offset=154)[0]
    wfm_info['curve_offset'] = struct.unpack_from('i', header_bytes, offset=16)[0] # 838 + ((frames - 1) * 54)
    # scaling factors
    wfm_info['vscale'] = struct.unpack_from('d', header_bytes, offset=168)[0]
    wfm_info['voffset'] = struct.unpack_from('d', header_bytes, offset=176)[0]
    wfm_info['tstart'] = struct.unpack_from('d', header_bytes, offset=496)[0]
    wfm_info['tscale'] = struct.unpack_from('d', header_bytes, offset=488)[0]
    # trigger detail
    wfm_info['tfrac'] = struct.unpack_from('d', header_bytes, offset=788)[0] # frame index 0
    wfm_info['tdatefrac'] = struct.unpack_from('d', header_bytes, offset=796)[0] # frame index 0
    wfm_info['tdate'] = struct.unpack_from('I', header_bytes, offset=804)[0] # frame index 0
    # data offsets
    # frames are same size, only first frame offsets are used
    dpre = struct.unpack_from('I', header_bytes, offset=822)[0]
    wfm_info['dpre'] = dpre
    dpost = struct.unpack_from('I', header_bytes, offset=826)[0]
    wfm_info['dpost'] = dpost
    readbytes = dpost - dpre
    wfm_info['readbytes'] = readbytes
    allbytes = struct.unpack_from('I', header_bytes, offset=830)[0]
    wfm_info['allbytes'] = allbytes
    # sample data type detection
    code = struct.unpack_from('i', header_bytes, offset=240)[0]
    wfm_info['code'] = code
    bps = struct.unpack_from('b', header_bytes, offset=15)[0]  # bytes-per-sample
    wfm_info['bps'] = bps
    if code == 7 and bps == 1:
        dformat = 'int8'
        samples = readbytes
    elif code == 0 and bps == 2:
        dformat = 'int16'
        samples = readbytes // 2
    elif code == 4 and bps == 4:
        dformat = 'single'
        samples = readbytes // 4
    else:
        raise WfmReadError('data type code or bytes-per-sample not understood')
    wfm_info['dformat'] = dformat
    wfm_info['samples'] = samples
    wfm_info['avilable_values'] = allbytes // bps
    wfm_info['pre_values'] = dpre // bps
    wfm_info['post_values'] = (allbytes - dpost) // bps
    return wfm_info

def read_wfm(target):
    # Lo modificamos con ayuda de la IA para evitar usar tantos recursos del sist. operativo
    """Lee el archivo binario WFM y aplica las calibraciones de amplitud.
    Para leer se usa np.fromfile para evitar fugas de memoria en Windows
    Retorna datos de muestra del archivo .wfm de destino"""
    with open(target, 'rb') as f:
        hbytes = f.read(838)
        meta = decode_header(hbytes)
        if meta['byte_order'] != 0x0f0f:
            raise WfmReadError('big-endian not supported in this example')
        if meta['version'] != b':WFM#003':
            raise WfmReadError('only version 3 wfms supported in this example')
        if meta['imp_dim_count'] != 1 or meta['exp_dim_count'] != 1:
            raise WfmReadError('imp/exp dim count not 1')
        if meta['record_type'] != 2 or meta['exp_dim_1_type'] != 0 or meta['time_base_1'] != 0:
            raise WfmReadError('unsupported record or dimension type')
        tfrac_array = np.zeros(meta['Frames'], dtype=np.double)
        tdatefrac_array = np.zeros(meta['Frames'], dtype=np.double)
        tdate_array = np.zeros(meta['Frames'], dtype=np.int32)
        tfrac_array[0] = meta['tfrac']
        tdatefrac_array[0] = meta['tdatefrac']
        tdate_array[0] = meta['tdate']
        if meta['fastframe'] == 1:
            WUSp = np.fromfile(f, dtype='i4,f8,f8,i4', count=(meta['Frames'] - 1))
            tfrac_array[1:] = WUSp['f1']
            tdatefrac_array[1:] = WUSp['f2']
            tdate_array[1:] = WUSp['f3']
        # Posicionarse al inicio de la curva y leer datos directamente a RAM
        f.seek(meta['curve_offset'])
        num_values = meta['avilable_values'] * meta['Frames']
        bin_wave = np.fromfile(f, dtype=meta['dformat'], count=num_values)
        bin_wave = bin_wave.reshape((meta['avilable_values'], meta['Frames']), order='F')
    bin_wave = bin_wave[meta['pre_values']:meta['avilable_values'] - meta['post_values'], :]
    scaled_array = bin_wave * meta['vscale'] + meta['voffset']
    return scaled_array, meta['tstart'], meta['tscale'], tfrac_array, tdatefrac_array, tdate_array

def readwfm(path):
    """Construye los vectores unidimensionales de tiempo (s) y voltaje (V)"""
    volts, tstart, tscale, tfrac, tdatefrac, tdate = read_wfm(path)
    toff = tfrac * tscale
    samples, frames = volts.shape
    tstop = samples * tscale + tstart
    # Aseguremos formato 1D (N,)
    volts = volts.squeeze()
    time = np.linspace(tstart + toff, tstop + toff, num=samples, endpoint=False)
    return time.ravel(), volts.ravel()

### ~~~~~ ~~~~~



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

def descargar_archivo_robusto(url, destino_path, retries=3, timeout=60, chunk_size=1024 * 1024):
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
            time_arr, volts_arr = readwfm(wfm_path)
            if os.path.exists(wfm_path):
                os.remove(wfm_path)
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

# ----- TRANSFORMACIÓN DE keV A eV PARA ESPECTRO DE ENERGÍA -----



# ----- GRÁFICOS -----

def preparar_signal_grafico(time, volts, t_range_ms=(-1, 42), max_points=100_000, invert=False):
    """Recorta y submuestrea una señal temporal masiva solo para visualización liviana"""
    # Con esta función no afectamos los datos originales usados en los cálculos,
    # pero sí podremos graficar sin gastar mucha RAM :)
    t_min_s, t_max_s = t_range_ms[0] / 1e3, t_range_ms[1] / 1e3
    # Hacemos una máscara booleana para acotar el rango de visualización
    mask = (time >= t_min_s) & (time <= t_max_s)
    t_crop = time[mask]
    v_crop = volts[mask]
    # Submuestreo adaptativo si aún supera el límite razonable para pantalla
    stride = max(1, len(t_crop) // max_points)
    t_plot_ms = t_crop[::stride] * 1e3
    # Ajustamos al tiro aquí si se invierte o no la señal
    v_plot_mV = (-v_crop[::stride] if invert else v_crop[::stride]) * 1e3
    return t_plot_ms, v_plot_mV

def graficar_fases(ax, fases):
    """Agrega franjas de color para indicar las fases en un gráfico existente"""
    colores = {'Start-Up': 'green', 'Flat-Top': 'orange', 'Ramp-Down': 'red'}
    alphas = {'Start-Up': 0.2, 'Flat-Top': 0.2, 'Ramp-Down': 0.2}
    for nombre, (t_inicio, t_fin) in fases.items():
        if t_inicio is not None and t_fin is not None:
            ax.axvspan(t_inicio * 1e3, t_fin * 1e3, 
                       color=colores[nombre], alpha=alphas[nombre], 
                       label=f'Fase: {nombre}')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)

def graficar_con_ip(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ip_data):
    """Genera el gráfico con la señal de cada scintillator + corriente de plasma (twinx)"""
    ax_ip = ax.twinx()
    # Preparamos versión liviana solo para ax.plot
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, invert=False)
    # Ahora sí, graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color='tab:green', label='LYSO (mV)')
    ax.plot(t_cebr_plot, v_cebr_plot, color='tab:blue', label='CeBr-a (mV)')
    ax_ip.plot(ip_data['time_ms'], ip_data['Ip'], color='tab:red', label='Ip (kA)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_ip.set_ylabel('Ip (kA)', color='tab:red')
    ax.set_xlim(-1, 40)
    ax.set_title(f'Señal CeBr-a + LYSO + Ip  (shot {shot_no})')
    ax.legend(loc='upper left')
    ax_ip.legend(loc='upper right')
    return ax

def graficar_con_u_loop(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, u_loop_data):
    """Genera el gráfico con la señal de cada scintillator + voltaje de loop (twinx)"""
    ax_loop = ax.twinx()
    # Preparamos
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, invert=False)
    # Graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color='tab:green', label='LYSO (mV)')
    ax.plot(t_cebr_plot, v_cebr_plot, color='tab:blue', label='CeBr-a (mV)')
    ax_loop.plot(u_loop_data['time_ms'], u_loop_data['U_loop'], color='tab:pink', label='U_loop (V)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_loop.set_ylabel('U_loop (V)', color='tab:pink')
    ax.set_xlim(-1, 40)
    ax.set_title(f'Señal CeBr-a + LYSO + U_loop  (shot {shot_no})')
    ax.legend(loc='upper left')
    ax_loop.legend(loc='upper right')
    return ax

def graficar_con_ne(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ne_data):
    """Genera el gráfico con la señal de cada scintillator + densidad electrónica (twinx)"""
    ax_ne = ax.twinx()
    # Preparamos
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, invert=False)
    # Graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color='tab:green', label='LYSO (mV)')
    ax.plot(t_cebr_plot, v_cebr_plot, color='tab:blue', label='CeBr-a (mV)')
    ax_ne.plot(ne_data['time_ms'], ne_data['ne'], color='tab:cyan', label='ne (m^-3)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_ne.set_ylabel('ne (m^-3])', color='tab:cyan')
    ax.set_xlim(-1, 40)
    ax.set_title(f'Señal CeBr-a + LYSO + ne  (shot {shot_no})')
    ax.legend(loc='upper left')
    ax_ne.legend(loc='upper right')
    return ax

def graficar_cebr(axes, shot_no, t_cebr, v_cebr, ip_data, u_loop_data, ne_data):
    ax1, ax2, ax3 = axes[0], axes[1], axes[2]
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, invert=True)
    # Ip superpuesta
    ax1.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color='tab:blue')
    ax1b = ax1.twinx()
    ax1b.plot(ip_data['time_ms'], ip_data['Ip'], color='tab:red')
    ax1b.set_ylabel('Ip [kA]', color='tab:red')
    ax1.set_xlim(-1, 40)
    ax1.set_ylabel('CeBr [mV]')
    ax1.set_title(f'Señal CeBr-a + Ip (shot {shot_no})')
    # Uloop superpuesto
    ax2.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color='tab:blue')
    ax2b = ax2.twinx()
    ax2b.plot(u_loop_data['time_ms'], u_loop_data['U_loop'], color='tab:pink', label='U_loop (V)')
    ax2b.set_ylabel('U_loop (V)', color='tab:pink')
    ax2.set_xlim(-1, 40)
    ax2.set_ylabel('CeBr [mV]')
    ax2.set_title(f'Señal CeBr-a + U_loop (shot {shot_no})')
    # ne superpuesta
    ax3.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color='tab:blue')
    ax3b = ax3.twinx()
    ax3b.plot(ne_data['time_ms'], ne_data['ne'], color='tab:cyan', label='ne (m^-3)')
    ax3b.set_ylabel('ne (m^-3)', color='tab:cyan')
    ax3.set_xlim(-1, 40)
    ax3.set_ylabel('CeBr [mV]')
    ax3.set_title(f'Señal CeBr-a + ne (shot {shot_no})')    
    return axes

def graficar_lyso(axes, shot_no, t_lyso, v_lyso, ip_data, u_loop_data, ne_data):
    ax1, ax2, ax3 = axes[0], axes[1], axes[2]
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, invert=False)
    # Ip superpuesta
    ax1.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color='tab:green')
    ax1b = ax1.twinx()
    ax1b.plot(ip_data['time_ms'], ip_data['Ip'], color='tab:red')
    ax1b.set_ylabel('Ip [kA]', color='tab:red')
    ax1.set_xlim(-1, 40)
    ax1.set_ylabel('LYSO [mV]')
    ax1.set_title(f'Señal LYSO + Ip (shot {shot_no})')
    # Uloop superpuesto
    ax2.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color='tab:green')
    ax2b = ax2.twinx()
    ax2b.plot(u_loop_data['time_ms'], u_loop_data['U_loop'], color='tab:pink', label='U_loop (V)')
    ax2b.set_ylabel('U_loop (V)', color='tab:pink')
    ax2.set_xlim(-1, 40)
    ax2.set_ylabel('LYSO [mV]')
    ax2.set_title(f'Señal LYSO + U_loop (shot {shot_no})')
    # ne superpuesta
    ax3.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color='tab:green')
    ax3b = ax3.twinx()
    ax3b.plot(ne_data['time_ms'], ne_data['ne'], color='tab:cyan', label='ne (m^-3)')
    ax3b.set_ylabel('ne (m^-3)', color='tab:cyan')
    ax3.set_xlim(-1, 40)
    ax3.set_ylabel('LYSO [mV]')
    ax3.set_title(f'Señal LYSO + ne (shot {shot_no})')    
    return axes

def graficar_hist_cebr(ax, shot_no, n_cebr, edges, centre):
    """Genera histograma para CeBr"""
    ancho = np.diff(edges)
    ax.bar(centre, n_cebr, width=ancho, align='center',
           color='tab:blue', alpha=0.7, linewidth=0.4)
    ax.set_xlabel('Amplitud de pulso U [mV]')
    ax.set_ylabel('Cuentas N [-]')
    ax.set_title(f'Histograma CeBr-a (shot {shot_no})')
    # Escala logarítmica recomendada para ver colas de alta energía
    ax.set_yscale('log')
    return ax

def graficar_hist_lyso(ax, shot_no, n_lyso, edges, centre):
    """Genera histograma para CeBr"""
    ancho = np.diff(edges)
    ax.bar(centre, n_lyso, width=ancho, align='center',
           color='tab:green', alpha=0.7, linewidth=0.4)
    ax.set_xlabel('Amplitud de pulso U [mV]')
    ax.set_ylabel('Cuentas N [-]')
    ax.set_title(f'Histograma LYSO (shot {shot_no})')
    # Escala logarítmica recomendada para ver colas de alta energía
    ax.set_yscale('log')
    return ax