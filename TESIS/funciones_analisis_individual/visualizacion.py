import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np

from funciones_analisis_individual import procesamiento as proce


# Por implementar: cambiar todo a esta paleta de colores, amigable por si se confunden colores
PALETA_OKABE_ITO = {
    "naranja": "#E69F00",
    "azul_cielo": "#56B4E9",
    "verde_azulado": "#009E73",
    "amarillo": "#F0E442",
    "azul_oscuro": "#0072B2",
    "bermellon": "#D55E00",
    "purpura": "#CC79A7",
    "negro": "#000000"}



# ----- GRÁFICOS -----

def preparar_signal_grafico(time, volts, t_range_ms=None, fases=None, margen_fin_ms=3.5,
        paso_redondeo_ms=5.0, max_points=100_000, invert=False):
    """Recorta y submuestrea una señal temporal masiva solo para visualización liviana"""
    # Con esta función no afectamos los datos originales usados en los cálculos,
    # pero sí podremos graficar sin gastar mucha RAM :)
    if t_range_ms is None:
        if fases is not None and 'Ramp-Down' in fases:
            t_fin = fases['Ramp-Down'][1]
            t_max = np.ceil((t_fin + margen_fin_ms) / paso_redondeo_ms) * paso_redondeo_ms
            t_range_ms = (-1, float(t_max))
        else:
            t_range_ms = (-1, 42)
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
            ax.axvspan(t_inicio, t_fin, 
                       color=colores[nombre], alpha=alphas[nombre], 
                       label=f'Fase: {nombre}')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)

def graficar_con_ip(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ip_data, fases=None):
    """Genera el gráfico con la señal de los scintillator + corriente de plasma (twinx)"""
    ax_ip = ax.twinx()
    # Preparamos versión liviana solo para ax.plot
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    # Ahora sí, graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color='tab:green', label='LYSO (mV)')
    ax.plot(t_cebr_plot, v_cebr_plot, color='tab:blue', label='CeBr-a (mV)')
    ax_ip.plot(ip_data['time_ms'], ip_data['Ip'], color='tab:red', label='Ip (kA)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_ip.set_ylabel('Ip (kA)', color='tab:red')
    # Ajustamos el eje X al límite recortado de la señal (o (-1, 40) si el canal vino vacío)
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + Ip  (shot {shot_no})')
    ax.legend(loc='upper left')
    ax_ip.legend(loc='upper right')
    return ax

def graficar_con_bt(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, bt_data, fases=None):
    """Genera el gráfico con la señal de los scintillator + campo magnético toroidal (twinx)"""
    ax_bt = ax.twinx()
    # Preparamos
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    # Graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color='tab:green', label='LYSO (mV)')
    ax.plot(t_cebr_plot, v_cebr_plot, color='tab:blue', label='CeBr-a (mV)')
    ax_bt.plot(bt_data['time_ms'], bt_data['Bt'], color='tab:olive', label='Bt (T)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_bt.set_ylabel('Bt (T)', color='tab:olive')
    # Ajustamos
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + Bt  (shot {shot_no})')
    ax.legend(loc='upper left')
    ax_bt.legend(loc='upper right')
    return ax


def graficar_con_u_loop(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, u_loop_data, fases=None):
    """Genera el gráfico con la señal de los scintillator + voltaje de loop (twinx)"""
    ax_loop = ax.twinx()
    # Preparamos
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    # Graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color='tab:green', label='LYSO (mV)')
    ax.plot(t_cebr_plot, v_cebr_plot, color='tab:blue', label='CeBr-a (mV)')
    ax_loop.plot(u_loop_data['time_ms'], u_loop_data['U_loop'], color='tab:pink', label='U_loop (V)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_loop.set_ylabel('U_loop (V)', color='tab:pink')
    # Ajustamos
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + U_loop  (shot {shot_no})')
    ax.legend(loc='upper left')
    ax_loop.legend(loc='upper right')
    return ax

def graficar_con_ne(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ne_data, fases=None):
    """Genera el gráfico con la señal de los scintillator + densidad electrónica (twinx)"""
    ax_ne = ax.twinx()
    # Preparamos
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    # Graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color='tab:green', label='LYSO (mV)')
    ax.plot(t_cebr_plot, v_cebr_plot, color='tab:blue', label='CeBr-a (mV)')
    ax_ne.plot(ne_data['time_ms'], ne_data['ne'], color='tab:cyan', label='ne (m^-3)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_ne.set_ylabel('ne (m^-3)', color='tab:cyan')
    # Ajustamos
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + ne  (shot {shot_no})')
    ax.legend(loc='upper left')
    ax_ne.legend(loc='upper right')
    return ax

def graficar_con_te(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, te_data, fases=None):
    """Genera el gráfico con la señal de los scintillaror + temperatura electrónica de Spitzer (twinx)"""
    ax_te = ax.twinx()
    # Preparamos
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    # Para graficar Te, hay que acotar la ventana activa del plasma para evitar divergencias
    te_plot = te_data.copy()
    if fases is not None and not te_plot.empty:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        te_plot = te_plot[(te_plot['time_ms'] >= t_ini) & (te_plot['time_ms'] <= t_fin)]
    # Ahora sí, graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color='tab:green', label='LYSO (mV)')
    ax.plot(t_cebr_plot, v_cebr_plot, color='tab:blue', label='CeBr-a (mV)')
    ax_te.plot(te_plot['time_ms'], te_plot['Te_0'], color='tab:purple', label='Te_0 (eV)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_te.set_ylabel('Te (eV)', color='tab:purple')
    # Ajustamos
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + Te_0  (shot {shot_no})')
    ax.legend(loc='upper left')
    ax_te.legend(loc='upper right')
    return ax

def graficar_con_tau(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, tau_data, fases=None):
    """Genera el gráfico con la señal de los scintillaror + tiempo de confinamiento (twinx)"""
    ax_tau = ax.twinx()
    # Preparamos
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    # Para graficar tau, hay que acotar la ventana activa del plasma como en la función anterior
    tau_plot = tau_data.copy()
    if fases is not None and not tau_plot.empty:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        tau_plot = tau_plot[(tau_plot['time_ms'] >= t_ini) & (tau_plot['time_ms'] <= t_fin)]
    # Graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color='tab:green', label='LYSO (mV)')
    ax.plot(t_cebr_plot, v_cebr_plot, color='tab:blue', label='CeBr-a (mV)')
    ax_tau.plot(tau_plot['time_ms'], tau_plot['tau'] * 1e6, color='tab:brown', label='tau_e (us)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_tau.set_ylabel('tau_e (us)', color='tab:brown')
    # Evitemos que los peaks numéricos de dientes de cierra aplasten la curva
    ax_tau.set_ylim(0, 3000)
    # Ajustamos
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + tau_e  (shot {shot_no})')
    ax.legend(loc='upper left')
    ax_tau.legend(loc='upper right')
    return ax

def graficar_cebr(shot_no, t_cebr, v_cebr, ip_data, bt_data, u_loop_data, ne_data, te_data, tau_data, fases):
    """Genera el set de gráficos de la señal del CeBr-a con el resto de diagnósticos"""
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), sharex=True)
    ax_ip, ax_bt = axes[0, 0], axes[0, 1]
    ax_ul, ax_ne = axes[1, 0], axes[1, 1]
    ax_te, ax_tau = axes[2, 0], axes[2, 1]
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_ref = t_cebr_plot    # Para ajustar el eje x
    # Ip superpuesta
    ax_ip.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color='tab:blue')
    ax_ip_2 = ax_ip.twinx()
    ax_ip_2.plot(ip_data['time_ms'], ip_data['Ip'], color='tab:red', label='Ip (kA)')
    ax_ip_2.set_ylabel('Ip [kA]', color='tab:red')
    ax_ip.set_ylabel('CeBr [mV]')
    ax_ip.set_title(f'Ip (shot {shot_no})')
    ax_ip.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Bt superpuesto
    ax_bt.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color='tab:blue')
    ax_bt_2 = ax_bt.twinx()
    ax_bt_2.plot(bt_data['time_ms'], bt_data['Bt'], color='tab:olive', label='Bt (T)')
    ax_bt_2.set_ylabel('Bt [T]', color='tab:olive')
    ax_bt.set_ylabel('CeBr [mV]')
    ax_bt.set_title(f'Bt (shot {shot_no})')
    ax_bt.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Uloop superpuesto
    ax_ul.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color='tab:blue')
    ax_ul_2 = ax_ul.twinx()
    ax_ul_2.plot(u_loop_data['time_ms'], u_loop_data['U_loop'], color='tab:pink', label='U_loop (V)')
    ax_ul_2.set_ylabel('Uloop [V]', color='tab:pink')
    ax_ul.set_ylabel('CeBr [mV]')
    ax_ul.set_title(f'U_loop (shot {shot_no})')
    ax_ul.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # ne superpuesta
    ax_ne.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color='tab:blue')
    ax_ne_2 = ax_ne.twinx()
    ax_ne_2.plot(ne_data['time_ms'], ne_data['ne'], color='tab:cyan', label='ne (m^-3)')
    ax_ne_2.set_ylabel('ne (m^-3)', color='tab:cyan')
    ax_ne.set_ylabel('CeBr [mV]')
    ax_ne.set_title(f'ne (shot {shot_no})')    
    ax_ne.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Te_0 superpuesta
    ax_te.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color='tab:blue')
    ax_te_2 = ax_te.twinx()
    te_plot = te_data.copy()
    if fases is not None and not te_plot.empty:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        te_plot = te_plot[(te_plot['time_ms'] >= t_ini) & (te_plot['time_ms'] <= t_fin)]
    ax_te_2.plot(te_plot['time_ms'], te_plot['Te_0'], color='tab:purple', label='Te_0 (eV)')
    ax_te_2.set_ylabel('Te (eV)', color='tab:purple')
    ax_te.set_xlabel('Time (ms)')
    ax_te.set_ylabel('CeBr [mV]')
    ax_te.set_title(f'Te_0 (shot {shot_no})')    
    ax_te.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # tau superpuesto
    ax_tau.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color='tab:blue')
    ax_tau_2 = ax_tau.twinx()
    tau_plot = tau_data.copy()
    if fases is not None and not tau_plot.empty:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        tau_plot = tau_plot[(tau_plot['time_ms'] >= t_ini) & (tau_plot['time_ms'] <= t_fin)]
    ax_tau_2.plot(tau_plot['time_ms'], tau_plot['tau'] * 1e6, color='tab:brown', label='tau_e (us)')
    ax_tau_2.set_ylabel('tau_e (us)', color='tab:brown')
    ax_tau_2.set_ylim(0, 3000)
    ax_tau.set_xlabel('Time (ms)')
    ax_tau.set_ylabel('CeBr [mV]')
    ax_tau.set_title(f'tau_e (shot {shot_no})')    
    ax_tau.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    fig.suptitle(f'Comparativa CeBr-a con diagnósticos básicos — shot {shot_no}', fontsize=14, y=0.96)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig, axes

def graficar_lyso(shot_no, t_lyso, v_lyso, ip_data, bt_data, u_loop_data, ne_data, te_data, tau_data, fases):
    """Genera el set de gráficos de la señal del LYSO con el resto de diagnósticos"""
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), sharex=True)
    ax_ip, ax_bt = axes[0, 0], axes[0, 1]
    ax_ul, ax_ne = axes[1, 0], axes[1, 1]
    ax_te, ax_tau = axes[2, 0], axes[2, 1]
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    t_ref = t_lyso_plot    # Para ajustar el eje x
    # Ip superpuesta
    ax_ip.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color='tab:green')
    ax_ip_2 = ax_ip.twinx()
    ax_ip_2.plot(ip_data['time_ms'], ip_data['Ip'], color='tab:red', label='Ip (kA)')
    ax_ip_2.set_ylabel('Ip [kA]', color='tab:red')
    ax_ip.set_ylabel('LYSO [mV]')
    ax_ip.set_title(f'Ip (shot {shot_no})')
    ax_ip.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Bt superpuesto
    ax_bt.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color='tab:green')
    ax_bt_2 = ax_bt.twinx()
    ax_bt_2.plot(bt_data['time_ms'], bt_data['Bt'], color='tab:olive', label='Bt (T)')
    ax_bt_2.set_ylabel('Bt [T]', color='tab:olive')
    ax_bt.set_ylabel('LYSO [mV]')
    ax_bt.set_title(f'Bt (shot {shot_no})')
    ax_bt.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Uloop superpuesto
    ax_ul.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color='tab:green')
    ax_ul_2 = ax_ul.twinx()
    ax_ul_2.plot(u_loop_data['time_ms'], u_loop_data['U_loop'], color='tab:pink', label='U_loop (V)')
    ax_ul_2.set_ylabel('Uloop [V]', color='tab:pink')
    ax_ul.set_ylabel('LYSO [mV]')
    ax_ul.set_title(f'U_loop (shot {shot_no})')
    ax_ul.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # ne superpuesta
    ax_ne.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color='tab:green')
    ax_ne_2 = ax_ne.twinx()
    ax_ne_2.plot(ne_data['time_ms'], ne_data['ne'], color='tab:cyan', label='ne (m^-3)')
    ax_ne_2.set_ylabel('ne (m^-3)', color='tab:cyan')
    ax_ne.set_ylabel('LYSO [mV]')
    ax_ne.set_title(f'ne (shot {shot_no})')    
    ax_ne.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Te_0 superpuesta
    ax_te.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color='tab:green')
    ax_te_2 = ax_te.twinx()
    te_plot = te_data.copy()
    if fases is not None and not te_plot.empty:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        te_plot = te_plot[(te_plot['time_ms'] >= t_ini) & (te_plot['time_ms'] <= t_fin)]
    ax_te_2.plot(te_plot['time_ms'], te_plot['Te_0'], color='tab:purple', label='Te_0 (eV)')
    ax_te_2.set_ylabel('Te (eV)', color='tab:purple')
    ax_te.set_xlabel('Time (ms)')
    ax_te.set_ylabel('LYSO [mV]')
    ax_te.set_title(f'Te_0 (shot {shot_no})')    
    ax_te.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # tau superpuesto
    ax_tau.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color='tab:green')
    ax_tau_2 = ax_tau.twinx()
    tau_plot = tau_data.copy()
    if fases is not None and not tau_plot.empty:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        tau_plot = tau_plot[(tau_plot['time_ms'] >= t_ini) & (tau_plot['time_ms'] <= t_fin)]
    ax_tau_2.plot(tau_plot['time_ms'], tau_plot['tau'] * 1e6, color='tab:brown', label='tau_e (us)')
    ax_tau_2.set_ylabel('tau_e (us)', color='tab:brown')
    ax_tau_2.set_ylim(0, 3000)
    ax_tau.set_xlabel('Time (ms)')
    ax_tau.set_ylabel('LYSO [mV]')
    ax_tau.set_title(f'tau_e (shot {shot_no})')    
    ax_tau.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    fig.suptitle(f'Comparativa LYSO con diagnósticos básicos — shot {shot_no}', fontsize=14, y=0.96)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig, axes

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

def hist_cebr_por_fases(shot_no, amp_cebr, bins_cebr, t_pk_cebr, fases):
    """Genera un histograma por fase para CeBr"""
    # Queremos que los 3 histogramas usen los mismos bins que el original (total)
    bins_globales = np.linspace(0, 250, bins_cebr)
    # Creamos la figura con 3 subplots (uno al lado del otro)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    nombres_fases = ['Start-Up', 'Flat-Top', 'Ramp-Down']
    colores = ['tab:green', 'tab:orange', 'tab:red']
    for ax, nombre, color in zip(axes, nombres_fases, colores):
        # Extraemos el inicio y fin de la fase
        t_ini, t_fin = fases[nombre]
        # Filtramos los picos que caen en esta fase
        mask = ((t_pk_cebr*1e3) >= t_ini) & ((t_pk_cebr*1e3) < t_fin)
        amp_fase = amp_cebr[mask]
        # Calculamos el histograma usando los bordes globales
        n, edges = np.histogram(amp_fase, bins=bins_globales)
        centers = (edges[1:] + edges[:-1]) / 2
        ancho = np.diff(edges)
        # Graficamos
        ax.bar(centers, n, width=ancho, align='center', 
                   color=color, alpha=0.7, edgecolor='black', linewidth=0.4)
        # Formato
        ax.set_yscale('log')
        ax.set_ylim(bottom=0.5) # Evita el error de log(0)
        ax.set_title(f'{nombre}\n(N = {len(amp_fase)} pulsos)')
        ax.set_xlabel('Amplitud [mV]')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Conteos')
    fig.suptitle(f'Histograma CeBr por fases (Shot {shot_no})', fontsize=14)
    plt.tight_layout()
    plt.show()

def hist_lyso_por_fases(shot_no, amp_lyso, bins_lyso, t_pk_lyso, fases):
    """Genera un histograma por fase para LYSO"""
    # Queremos que los 3 histogramas usen los mismos bins que el original (total)
    bins_globales = np.linspace(0, 1200, bins_lyso)
    # Creamos la figura con 3 subplots (uno al lado del otro)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    nombres_fases = ['Start-Up', 'Flat-Top', 'Ramp-Down']
    colores = ['tab:green', 'tab:orange', 'tab:red']
    for ax, nombre, color in zip(axes, nombres_fases, colores):
        # Extraemos el inicio y fin de la fase
        t_ini, t_fin = fases[nombre]
        # Filtramos los picos que caen en esta fase
        mask = ((t_pk_lyso*1e3) >= t_ini) & ((t_pk_lyso*1e3) < t_fin)
        amp_fase = amp_lyso[mask]
        # Calculamos el histograma usando los bordes globales
        n, edges = np.histogram(amp_fase, bins=bins_globales)
        centers = (edges[1:] + edges[:-1]) / 2
        ancho = np.diff(edges)
        # Graficamos
        ax.bar(centers, n, width=ancho, align='center', 
                   color=color, alpha=0.7, edgecolor='black', linewidth=0.4)
        # Formato
        ax.set_yscale('log')
        ax.set_ylim(bottom=0.5) # Evita el error de log(0)
        ax.set_title(f'{nombre}\n(N = {len(amp_fase)} pulsos)')
        ax.set_xlabel('Amplitud [mV]')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Conteos')
    fig.suptitle(f'Histograma LYSO por fases (Shot {shot_no})', fontsize=14)
    plt.tight_layout()
    plt.show()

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



# ----- FICHAS ----