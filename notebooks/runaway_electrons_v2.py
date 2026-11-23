# !/usr/bin/env python
# coding: utf-8

# Para traer datos desde el servidor de GOLEM
import requests
import io
import re
# Para graficar:
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths
from scipy.optimize import minimize_scalar, curve_fit
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import AutoMinorLocator
from lmfit import Parameters,minimize, fit_report


# Colocamos el número de la descarga a analizar:
shot_no = 50958


# Almacenamos temporalmente los archivos descargados
ds = np.lib.npyio.DataSource('/tmp')
data_URL = f'http://golem.fjfi.cvut.cz/shots/{shot_no}/Devices/Oscilloscopes/TektrMSO58-a/ch3.csv'
fname = ds.open(data_URL).name
df = pd.read_csv(fname, header=None, names=["time", "voltage"])
volts = df["voltage"]
time = df["time"]

def load_data_from_url(url, column_names, **kwargs):
    """Carga datos desde una URL del servidor GOLEM."""
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        return pd.read_csv(io.StringIO(response.text), header=None, names=column_names, **kwargs)
    except requests.exceptions.RequestException as e:
        print(f"Advertencia: No se pudo cargar desde {url}. Error: {e}")
        return pd.DataFrame(columns=column_names)
    
base_url = f"http://golem.fjfi.cvut.cz/shots/{shot_no}/Diagnostics"
# Aquí obtenemos la señal del scintillator junto a la corriente de plasma
ip_data = load_data_from_url(f"{base_url}/BasicDiagnostics/Results/Ip.csv", ['time_ms', 'Ip'])


# CALCULOS

# --- PEAKS DEL VOLTAJE ---

res = []
max_value = np.max(-volts * 1e3)
threshold = 0.1 * max_value
locs, peaks = find_peaks(-volts * 1e3, prominence=threshold, distance=50)
res.append(-volts[locs] * 1e3)
result = np.concatenate(res, axis=0)


# --- HISTOGRAMA ---

amp_bins = np.linspace(0, 250, 70)   # 69 bins
# Ojo: si algún peak supera los 250 mV, hay que ampliar el rango
n, edges = np.histogram(result, bins=amp_bins)
centre = (edges[1:] + edges[:-1]) / 2


# --- CALIBRACIÓN U -> eV ---

url = f"http://golem.fjfi.cvut.cz/shots/{shot_no}/Production/Parameters/FullCommandLine"
# La página de GOLEM a veces se cae. Conviene dejar el siguiente bloque
html_content = ""
try:
    response = requests.get(url, timeout=90)
    if response.status_code == 200:
        html_content = response.text
        #print(html_content)   # descomentar si se quiere inspeccionar
    else:
        print(f"Error: Unable to fetch the HTML content. Status code: {response.status_code}")
except requests.exceptions.RequestException as e:
    print(f"Error to download FullCommandLine: {e}")

# Usamos re.search para encontrar el match
match = re.search(r"U_NIM_A2=(\d+)", html_content)
if match:
    u_nim_a2_value = match.group(1)
    voldet = float(u_nim_a2_value)
    print(f"The value of U_NIM_A2 is: {u_nim_a2_value}")
else:
    raise ValueError("U_NIM_A2 not found in the command line.")

# Normalizamos con las constantes de calibración
a, b, c, d, f = 1593.78, -6.19274, -0.384572, 0.00572227, 0.00111747
x = voldet

def VoltoeV(z):
    """Entrega la energía (eV) a partir de el voltaje de pulso z (mV)"""
    return -(a + b*x + d*x**2 - z) / (c + f*x)

eV = VoltoeV(centre)
# Filtramos:
mask = n > 2
eV, n = eV[mask], n[mask]
mask = eV > eV[np.argmax(n)]
n, eV = n[mask], eV[mask]


# --- AJUSTE EXPONENCIAL ---

# Primer ajuste: con lmfit (para max_energy)
def fce(params, x, y):
    A, B = params['A'], params['B']
    return A * np.exp(B * x) - y
# fce devuelve un array de residuos (de la forma modelo - datos) para que fit minimice los cuadrados de estos

def fit(x, y):
    """Entrega valores óptimos para A y B que permiten calcular la cota inferior de max_energy"""
    params = Parameters()
    params.add('A', min=100, max=1e15)
    params.add('B', min=-0.05, max=0)
    fp = minimize(fce, params, args=(x, y), method='least_squares')
    return fp.params['A'].value, fp.params['B'].value

A, B = fit(eV, n)
threshold_value = 2
# Obtenemos el límite inferior de la energía máxima de los RE
max_energy = np.log(threshold_value / A) / B
print(f"The function descends below {threshold_value} at eV = {max_energy}")
print(f"Params A:{A}, B:{B}")

# Segundo ajuste: con curve_fit (para x0)
def exp_fit(x, A, B, x0):
    """Entrega valores para A, B y x0 que permiten calcular Er con offset"""
    return A * np.exp(-B * (x - x0))
    # Notar que esta vez tenemos B será positivo

p0 = [np.max(n), 1, np.min(eV)]   # [A, B, x0]
popt, pcov = curve_fit(exp_fit, eV, n, p0=p0)
A_fit, B_fit, x0_fit = popt


# ---ENERGÍA PROMEDIO ---

Er = -1 / B + x0_fit
print(Er)
print(f"The average energy of RE is: {Er}")


# GRAFICOS

fig = plt.figure(figsize=(12, 12))
gs = GridSpec(3, 1, figure=fig, hspace=0.45)

# --- Subplot 1: señal + Ip (twinx) ---
ax1 = fig.add_subplot(gs[0])
ax1b = ax1.twinx()
ax1.plot(time * 1000, -volts * 1000, color='tab:blue')
ax1b.plot(ip_data['time_ms'], ip_data['Ip'], color='tab:red')
ax1.set_xlabel('Time (ms)')
ax1.set_ylabel('V (mV)', color='tab:blue')
ax1b.set_ylabel('Ip (kA)', color='tab:red')
ax1.set_xlim(-1, 40)
ax1.set_title('Señal del scintillator CeBr(A) e Ip')

# --- Subplot 2: histograma ---
ax2 = fig.add_subplot(gs[1])
ax2.hist(result, bins=amp_bins, color='tab:green')
ax2.set_xlabel('U [mV]')
ax2.set_ylabel('N [-]')
ax2.set_yscale('log')
ax2.set_title('Pulse Height Distribution')

# --- Subplot 3: espectro de energía + fit ---
ax3 = fig.add_subplot(gs[2])
# Para evitar warnings innecesarios, ponemos al fuente por defecto de Linux/Colab:
FONT = 'DejaVu Sans'
ax3.errorbar(eV, n, yerr=np.sqrt(n), fmt='.', color='purple',
             label=fr'CeBr(A), $U_d={voldet:.0f}$')
eV_new = np.linspace(eV[0], eV[-1], 1000)
ax3.plot(eV_new, A * np.exp(B * eV_new), color='blue',
         label=fr"Lower bound of the maximum $E_{{RE}}$: {max_energy:.1f} keV")
ax3.set_xlabel('E [keV]')
ax3.set_ylabel('N [-]')
ax3.set_yscale('log')
ax3.set_ylim(bottom=0.9)
ax3.set_title(f'Espectro de energía  (Er ≈ {Er:.1f} keV)')
ax3.legend(loc='best', shadow=True, fancybox=False)

plt.show()