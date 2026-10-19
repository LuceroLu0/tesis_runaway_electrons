import requests
import io
import re
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
from lmfit import Parameters, minimize
import pandas as pd

GOLEM = "http://golem.fjfi.cvut.cz/shots"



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



# --- CÁLCULOS Y ANÁLISIS ---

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
    if channel == 3:
        rango_max = 250
    else:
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

def VoltoeV_CeBr(z, voldet_V):
    """Convierte el voltaje (o altura) de pulso z (mV) a energía (keV) para el CeBr"""
    a, b, c, d, f = 1593.78, -6.19274, -0.384572, 0.00572227, 0.00111747
    x = voldet_V
    return -(a + b*x + d*x**2 - z) / (c + f*x)

def filter_bins(energia_keV, n_bins, n_min=2):
    """Filtra bins estadísticamente confiables y a la izquierda del peak con más cuentas."""
    mask = n_bins > n_min
    energia_f, n_f = energia_keV[mask], n_bins[mask]
    peak = np.argmax(n_f)
    mask = energia_f > energia_f[peak]
    energia_f, n_f = energia_f[mask], n_f[mask]
    return energia_f, n_f

def fce(params, x, y):
    """Devuelve un array de residuos (de la forma modelo - datos) para que fit minimice los cuadrados de estos"""
    A, B = params['A'], params['B']
    return A * np.exp(B * x) - y

def exp_fit(x, A, B, x0):
    """Entrega valores para A, B y x0 que permiten calcular Er con offset"""
    return A * np.exp(-B * (x - x0))

def fit(x, y):
    """Entrega valores óptimos para A y B que permiten calcular la cota inferior de max_energy"""
    params = Parameters()
    params.add('A', min=100, max=1e15)
    params.add('B', min=-0.05, max=0)
    fp = minimize(fce, params, args=(x, y), method='least_squares')
    return fp.params['A'].value, fp.params['B'].value

def ajustar_version_py_original(energia_f, n_f):
    A, B = fit(energia_f, n_f)
    threshold_value = 2
    max_energy = np.log(threshold_value / A) / B
    print(f"La función desciende por debajo de {threshold_value} en eV = {max_energy}")
    print(f"Parámetros A:{A}, B:{B}")
    p0 = [np.max(n_f), 1, np.min(energia_f)]
    popt, pcov = curve_fit(exp_fit, energia_f, n_f, p0=p0)
    A_fit, B_fit, x0_fit = popt
    Er = -1 / B + x0_fit
    print(f"La energía promedio de RE es: {Er}")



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