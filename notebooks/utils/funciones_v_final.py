# !/usr/bin/env python
# coding: utf-8

import requests
import io
import re
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib.gridspec import GridSpec
import struct
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from lmfit import Parameters, minimize
import pandas as pd

GOLEM = "http://golem.fjfi.cvut.cz/shots"



# --- IDENTIFICAR CANAL ---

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
    """Lee el archivo binario WFM y aplica las calibraciones de amplitud.
       Retorna datos de muestra del archivo .wfm de destino"""
    with open(target, 'rb') as f:
        hbytes = f.read(838)
        meta = decode_header(hbytes)
        # file signature checks
        if meta['byte_order'] != 0x0f0f:
            raise WfmReadError('big-endian not supported in this example')
        if meta['version'] != b':WFM#003':
            raise WfmReadError('only version 3 wfms supported in this example')
        if meta['imp_dim_count'] != 1:
            raise WfmReadError('imp dim count not 1')
        if meta['exp_dim_count'] != 1:
            raise WfmReadError('exp dim count not 1')
        if meta['record_type'] != 2:
            raise WfmReadError('not WFMDATA_VECTOR')
        if meta['exp_dim_1_type'] != 0:
            raise WfmReadError('not EXPLICIT_SAMPLE')
        if meta['time_base_1'] != 0:
            raise WfmReadError('not BASE_TIME')
        tfrac_array = np.zeros(meta['Frames'], dtype=np.double)
        tdatefrac_array = np.zeros(meta['Frames'], dtype=np.double)
        tdate_array = np.zeros(meta['Frames'], dtype=np.int32)
        tfrac_array[0] = meta['tfrac']
        tdatefrac_array[0] = meta['tdatefrac']
        tdate_array[0] = meta['tdate']
        # if fastframe, read fastframe table
        if meta['fastframe'] == 1:
            WUSp = np.fromfile(f, dtype='i4,f8,f8,i4', count=(meta['Frames'] - 1))
            # merge first frame trigger infos with frames > 1
            tfrac_array[1:] = WUSp['f1']
            tdatefrac_array[1:] = WUSp['f2']
            tdate_array[1:] = WUSp['f3']
        # read curve block
        bin_wave = np.memmap(filename = f,
                             dtype = meta['dformat'],
                             mode = 'r',
                             offset = meta['curve_offset'],
                             shape = (meta['avilable_values'], meta['Frames']),
                             order = 'F')
        # close file
    # slice out buffer values
    bin_wave = bin_wave[meta['pre_values']:meta['avilable_values'] - meta['post_values'],:]
    scaled_array = bin_wave * meta['vscale'] + meta['voffset']
    return scaled_array, meta['tstart'], meta['tscale'], tfrac_array, tdatefrac_array, tdate_array

def readwfm(path):
    """Construye los vectores unidimensionales de tiempo (s) y voltaje (V)"""
    volts, tstart, tscale, tfrac, tdatefrac, tdate = read_wfm(path)
    toff = tfrac * tscale
    samples, frames = volts.shape
    tstop = samples * tscale + tstart
    volts = volts.reshape(len(volts))
    time = np.linspace(tstart+toff, tstop+toff, num=samples, endpoint=False)
    return time,volts

### ~~~~~ ~~~~~



# ----- CARGA DE DATOS -----

def load_data_from_url(url, column_names, **kwargs):
    """Carga datos desde una URL del servidor GOLEM"""
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return pd.read_csv(io.StringIO(response.text), header=None, names=column_names, **kwargs)
    except requests.exceptions.RequestException as e:
        print(f"Advertencia: No se pudo cargar desde {url}. Error: {e}")
        return pd.DataFrame(columns=column_names)

def load_ip(shot_no):
    """Descarga la corriente de plasma (tiempo en MILISEGUNDOS)"""
    base_url = f"{GOLEM}/{shot_no}/Diagnostics"
    ip_data = load_data_from_url(f"{base_url}/BasicDiagnostics/Results/Ip.csv", ['time_ms', 'Ip'])
    return ip_data

def load_channel(shot_no, channel):
    """Descarga la señal del scintillator por canal (tiempo en SEGUNDOS).
       Intenta cargar primero el archivo .csv con pandas; si no existe o falla, carga el .wfm binario"""
    ds = np.lib.npyio.DataSource('/tmp')
    base_url = f"{GOLEM}/{shot_no}/Devices/Oscilloscopes/TektrMSO58-a/ch{channel}"
    # Intento 1: .csv con pandas
    try:
        url_csv = f"{base_url}.csv"
        fname = ds.open(url_csv).name
        df = pd.read_csv(fname, header=None, names=["time", "voltage"])
        return df["time"].values, df["voltage"].values
    except Exception:
        pass
    # Intento 2: .wfm binario con el parser readwfm
    try:
        url_wfm = f"{base_url}.wfm"
        fname = ds.open(url_wfm).name
        return readwfm(fname)
    except Exception as e:
        print(f"Advertencia: no se pudo cargar ch{channel} ni en .csv ni en .wfm para el shot {shot_no}: {e}")
        return np.array([]), np.array([])


