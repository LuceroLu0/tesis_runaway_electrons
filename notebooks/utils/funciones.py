import requests
import io
import re
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from lmfit import Parameters, minimize
import pandas as pd

GOLEM = "http://golem.fjfi.cvut.cz/shots"



# --- IDENTIFICAR CANAL ---

def detectar_canales_scintillation(shot_no, canales_posibles=(2, 3, 4, 5, 6), timeout=10, imprimir=True):
    """Prueba cada canal posible y devuelve un dict con los canales que existen para ese shot"""
    base_url = f"http://golem.fjfi.cvut.cz/shots/{shot_no}/Devices/Oscilloscopes/TektrMSO58-a"
    canales_disponibles = {}
    for ch in canales_posibles:
        url = f"{base_url}/ch{ch}.csv"
        try:
            r = requests.head(url, timeout=timeout, allow_redirects=True)
            if r.status_code == 200:
                canales_disponibles[ch] = {
                    'url': url,
                    'tamano': r.headers.get('Content-Length', 'desconocido'),
                }
                if imprimir == True:
                    print(f"  ✓ Canal ch{ch} disponible en {shot_no}")
            else:
                if imprimir == True:
                    print(f"  ✗ Canal ch{ch} no disponible (status {r.status_code})")
        except requests.exceptions.RequestException as e:
            if imprimir==True:
                print(f"  ✗ Canal ch{ch}: error ({e})")
    return canales_disponibles

def inferir_detectores(shot_no, timeout=10, imprimir=True):
    """Infiere qué detector está en qué canal usando el archivo .sh del shot.
    Si no se puede leer el .sh, hace detección por prueba"""
    # Intento 1: leer el script de análisis del shot
    url_sh = f"http://golem.fjfi.cvut.cz/shots/{shot_no}/Diagnostics/ScintillationProbes/analysis.sh"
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
    canales = detectar_canales_scintillation(shot_no, timeout=timeout, imprimir=False)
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



# --- GARGA DE DATOS ---

def load_data_from_url(url, column_names, **kwargs):
    """Carga datos desde una URL del servidor GOLEM."""
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        return pd.read_csv(io.StringIO(response.text), header=None, names=column_names, **kwargs)
    except requests.exceptions.RequestException as e:
        print(f"Advertencia: No se pudo cargar desde {url}. Error: {e}")
        return pd.DataFrame(columns=column_names)

def load_channel(shot_no, channel):
    """Descarga la señal del scintillator por canal (tiempo en SEGUNDOS)"""
    ds = np.lib.npyio.DataSource('/tmp')
    data_URL = f"{GOLEM}/{shot_no}/Devices/Oscilloscopes/TektrMSO58-a/ch{channel}.csv"
    try:
        fname = ds.open(data_URL).name
        df = pd.read_csv(fname, header=None, names=["time", "voltage"])
        time = df["time"].values
        volts = df["voltage"].values
    except (OSError, requests.exceptions.RequestException, ValueError) as e:
        print(f"Advertencia: no se pudo cargar {data_URL}: {e}")
        return np.array([]), np.array([])
    return time, volts

def load_ip(shot_no):
    """Descarga la corriente de plasma (tiempo en MILISEGUNDOS)"""
    base_url = f"{GOLEM}/{shot_no}/Diagnostics"
    ip_data = load_data_from_url(f"{base_url}/BasicDiagnostics/Results/Ip.csv", ['time_ms', 'Ip'])
    return ip_data



# --- CÁLCULOS ---

def get_offset_and_noise(t, y_vals, noise_time=5e-3):
    """Estima el offset y el RMS del ruido en la fase pre-plasma (en V)"""
    y_noise = y_vals[t < noise_time]
    y_noise = np.nan_to_num(y_noise, posinf=0, neginf=0)
    offset = np.mean(y_noise)
    signal_centered = y_noise - offset
    rms_noise = np.std(signal_centered)
    return offset, rms_noise

def find_pulse_peaks(invert, time, volts, rms_noise, k=3.5, distance=50):
    """Encuentra los peaks en los pulsos de centelleo en la señal. Devuelve amplitudes (en mV) y tiempos (en s)"""
    if invert==True:
        signal = -volts * 1e3
    else:
        signal = volts * 1e3
    threshold = k * rms_noise * 1e3
    locs, peaks = find_peaks(signal, prominence=threshold, distance=distance)
    amplitudes = signal[locs]
    tiempos = time[locs]
    return amplitudes, tiempos

def choose_n_bins(n_pulsos):
    """A partir del número de pulsos escoge un número de bins adecuado"""
    factor = 7
    num_bins = factor * np.sqrt(n_pulsos)
    n_bins = np.clip(num_bins, 20, 150)
    return int(n_bins)

def find_edges_hist(pulse_amp, channel, n_bins):
    """Recibe las amplitudes de los peaks en mV y calcula n y edges necesarios para graficar posteriormente el histograma"""
    # ARREGLAR
    if channel == 3:
        rango_max = 250
    elif channel == 6:
        rango_max = 1100
    ampl = np.linspace(0, rango_max, n_bins)
    n, edges = np.histogram(pulse_amp, bins=ampl)
    centre = (edges[1:] + edges[:-1]) / 2
    return n, edges, centre

def tiene_scintillation(shot_no, timeout=10):
    """Indica si existe o no la carperta asociada a los datos del centellador"""
    url = f"{GOLEM}/{shot_no}/Diagnostics/ScintillationProbes/CeBr-a.csv"
    try:
        r = requests.get(url, timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False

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



# --- AJUSTE ---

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



# --- GRÁFICOS ---

def graficar_senal(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ip_data):
    """Genera el gráfico con la señal de cada scintillator + corriente de plasma (twinx)"""
    ax_ip = ax.twinx()
    
    ax.plot(t_lyso * 1e3, v_lyso * 1e3, color='tab:green', label='LYSO (mV)')
    ax.plot(t_cebr * 1e3, -v_cebr * 1e3, color='tab:blue', label='CeBr-a (mV)')
    ax_ip.plot(ip_data['time_ms'], ip_data['Ip'], color='tab:red', label='Ip (kA)')
    
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_ip.set_ylabel('Ip (kA)', color='tab:red')
    ax.set_xlim(-1, 40)
    ax.set_title(f'Señal CeBr-a + LYSO + Ip  (shot {shot_no})')

    ax.legend(loc='upper left')
    ax_ip.legend(loc='upper right')
    return ax

def graficar_cebr(axes, shot_no, t_cebr, v_cebr, ip_data, t_pk_cebr, amp_cebr):
    ax1, ax2 = axes[0], axes[1]

    ax1.plot(t_cebr*1e3, -v_cebr*1e3, lw=0.5, color='C0')
    ax1b = ax1.twinx()
    ax1b.plot(ip_data['time_ms'], ip_data['Ip'], color='C3')
    ax1b.set_ylabel('Ip [kA]', color='C3')
    ax1.set_xlim(-1, 40)
    ax1.set_ylabel('CeBr [mV]')
    ax1.set_title(f'Señal CeBr-a + Ip (shot {shot_no})')

    ax2.plot(t_cebr*1e3, -v_cebr*1e3, lw=0.5, color='gray')
    ax2.scatter(t_pk_cebr*1e3, amp_cebr, color='red', s=20, zorder=5)
    ax2.set_xlim(-1, 40)
    ax2.set_ylabel('CeBr [mV]')
    ax2.set_xlabel('t [ms]')
    ax2.set_title(f'Peaks detectados por CeBr-a (shot {shot_no})')
    return axes

def graficar_lyso(axes, shot_no, t_lyso, v_lyso, ip_data, t_pk_lyso, amp_lyso):
    ax1, ax2 = axes[0], axes[1]

    ax1.plot(t_lyso*1e3, v_lyso*1e3, lw=0.5, color='tab:green')
    ax1b = ax1.twinx()
    ax1b.plot(ip_data['time_ms'], ip_data['Ip'], color='C3')
    ax1b.set_ylabel('Ip [kA]', color='C3')
    ax1.set_xlim(-1, 40)
    ax1.set_ylabel('LYSO [mV]')
    ax1.set_title(f'Señal LYSO + Ip (shot {shot_no})')

    ax2.plot(t_lyso*1e3, v_lyso*1e3, lw=0.5, color='gray')
    ax2.scatter(t_pk_lyso*1e3, amp_lyso, color='red', s=20, zorder=5)
    ax2.set_xlim(-1, 40)
    ax2.set_ylabel('LYSO [mV]')
    ax2.set_xlabel('t [ms]')
    ax2.set_title(f'Peaks detectados por LYSO (shot {shot_no})')
    return axes

def graficar_hist_cebr(ax, shot_no, n, edges, centre, log=True):
    """Genera histograma para CeBr"""
    ancho = np.diff(edges)
    ax.bar(centre, n, width=ancho, align='center',
           color='tab:blue', alpha=0.7,
           edgecolor='black', linewidth=0.4)
    ax.set_xlabel('U [mV]')
    ax.set_ylabel('N [-]')
    ax.set_title(f'Histograma de amplitudes CeBr (shot {shot_no})')
    if log==True:
        ax.set_yscale('log')
    return ax

def graficar_hist_lyso(ax, shot_no, n, edges, centre, log=True):
    """Genera histograma para LYSO"""
    ancho = np.diff(edges)
    ax.bar(centre, n, width=ancho, align='center',
           color='tab:green', alpha=0.7,
           edgecolor='black', linewidth=0.4)
    ax.set_xlabel('U [mV]')
    ax.set_ylabel('N [-]')
    if log==True:
        ax.set_yscale('log')
    ax.set_title(f'Histograma de amplitudes LYSO (shot {shot_no})')
    return ax

def graficar_espectro(ax, energia_f, n_f, A, B, Er,  max_energy, log=True, ylim_bottom=1):
    """Grafica el espectro en keV"""
    E_fit = np.linspace(energia_f[0], energia_f[-1], 1000)

    ax.errorbar(energia_f, n_f, yerr=np.sqrt(n_f), fmt='.',
            color='purple', markersize=4, label=f'Datos filtrados CeBr')
    label_fit = f'fit (E_max ≈ {max_energy:.1f} keV)'
    ax.plot(E_fit, A * np.exp(B * E_fit), 'b-', lw=1.5, label=label_fit)

    ax.set_xlabel('E [keV]')
    ax.set_ylabel('N [-]')
    ax.set_title(f'Espectro (Er ≈ {Er:.1f} keV)')

    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(which='major', c='gray', linewidth=0.5, linestyle='solid') 
    ax.grid(which='minor', c='gray', linewidth=0.3, linestyle='dashed')             
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if log:
        ax.set_yscale('log')
        ax.set_ylim(bottom=ylim_bottom)
    ax.legend(loc='best')
    return ax