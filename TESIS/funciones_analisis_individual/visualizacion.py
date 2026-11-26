import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np

from funciones_analisis_individual import procesamiento as proce


# https://www.tableau.com/blog/colors-upgrade-tableau-10-56782
# Modificada
# TABLEAU = {
#     "azul": "#4e79a7",
#     "naranjo": "#f28e2b",
#     "rojo": "#e15759",
#     "celeste": "#76b7b2",
#     "verde": "#59a14f",
#     "amarillo": "#edc948",
#     "morado": "#b07aa1",
#     "rosado": "#ff9da7",
#     "cafe": "#9c755f",
#     "gris": "#bab0ac"}

# Original
TABLEAU = {
    "azul": "#1F77B4",
    "naranjo": "#FF7F0E",
    "rojo": "#D62728",
    "celeste": "#17BECF",
    "verde": "#2CA02C",
    "amarillo": "#BCBD22",
    "morado": "#9467BD",
    "rosado": "#E377C2",
    "cafe": "#8C564B",
    "gris": "#7F7F7F"}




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

def graficar_fases(ax, fases, mostrar_leyenda=True):
    """Agrega franjas de color para indicar las fases en un gráfico existente"""
    colores = {'Start-Up': TABLEAU["verde"], 'Flat-Top': TABLEAU['naranjo'], 'Ramp-Down': TABLEAU["rojo"]}
    alphas = {'Start-Up': 0.2, 'Flat-Top': 0.2, 'Ramp-Down': 0.2}
    for nombre, (t_inicio, t_fin) in fases.items():
        if t_inicio is not None and t_fin is not None:
            ax.axvspan(t_inicio, t_fin, 
                       color=colores[nombre], alpha=alphas[nombre], 
                       label=f'Fase: {nombre}')
    if mostrar_leyenda:
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)

def graficar_con_ip(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ip_data, fases=None, mostrar_leyenda=True):
    """Genera el gráfico con la señal de los scintillator + corriente de plasma (twinx)"""
    ax_ip = ax.twinx()
    # Preparamos versión liviana solo para ax.plot
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    # Ahora sí, graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color=TABLEAU["verde"], label='LYSO (mV)', lw=0.4)
    ax.plot(t_cebr_plot, v_cebr_plot, color=TABLEAU["azul"], label='CeBr-a (mV)', lw=0.4)
    ax_ip.plot(ip_data['time_ms'], ip_data['Ip'], color=TABLEAU["rojo"], label='Ip (kA)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_ip.set_ylabel('Ip (kA)', color=TABLEAU["rojo"])
    # Ajustamos el eje X al límite recortado de la señal (o (-1, 40) si el canal vino vacío)
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + Ip  (shot {shot_no})')
    if mostrar_leyenda:
        ax.legend(loc='upper left')
    ax_ip.legend(loc='upper right')
    return ax

def graficar_con_bt(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, bt_data, fases=None, mostrar_leyenda=True):
    """Genera el gráfico con la señal de los scintillator + campo magnético toroidal (twinx)"""
    ax_bt = ax.twinx()
    # Preparamos
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    # Graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color=TABLEAU["verde"], label='LYSO (mV)', lw=0.4)
    ax.plot(t_cebr_plot, v_cebr_plot, color=TABLEAU["azul"], label='CeBr-a (mV)', lw=0.4)
    ax_bt.plot(bt_data['time_ms'], bt_data['Bt'], color=TABLEAU["amarillo"], label='Bt (T)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_bt.set_ylabel('Bt (T)', color=TABLEAU["amarillo"])
    # Ajustamos
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + Bt  (shot {shot_no})')
    if mostrar_leyenda:
        ax.legend(loc='upper left')
    ax_bt.legend(loc='upper right')
    return ax

def graficar_con_u_loop(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, u_loop_data, fases=None, mostrar_leyenda=True):
    """Genera el gráfico con la señal de los scintillator + voltaje de loop (twinx)"""
    ax_loop = ax.twinx()
    # Preparamos
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    # Graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color=TABLEAU["verde"], label='LYSO (mV)', lw=0.4)
    ax.plot(t_cebr_plot, v_cebr_plot, color=TABLEAU["azul"], label='CeBr-a (mV)', lw=0.4)
    ax_loop.plot(u_loop_data['time_ms'], u_loop_data['U_loop'], color=TABLEAU["rosado"], label='U_loop (V)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_loop.set_ylabel('U_loop (V)', color=TABLEAU["rosado"])
    # Ajustamos
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + U_loop  (shot {shot_no})')
    if mostrar_leyenda:
        ax.legend(loc='upper left')
    ax_loop.legend(loc='upper right')
    return ax

def graficar_con_ne(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ne_data, fases=None, mostrar_leyenda=True):
    """Genera el gráfico con la señal de los scintillator + densidad electrónica (twinx)"""
    ax_ne = ax.twinx()
    # Preparamos
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    # Graficamos
    ax.plot(t_lyso_plot, v_lyso_plot, color=TABLEAU["verde"], label='LYSO (mV)', lw=0.4)
    ax.plot(t_cebr_plot, v_cebr_plot, color=TABLEAU["azul"], label='CeBr-a (mV)', lw=0.4)
    ax_ne.plot(ne_data['time_ms'], ne_data['ne'], color=TABLEAU["celeste"], label='ne (m^-3)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_ne.set_ylabel('ne (m^-3)', color=TABLEAU["celeste"])
    # Ajustamos
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + ne  (shot {shot_no})')
    if mostrar_leyenda:
        ax.legend(loc='upper left')
    ax_ne.legend(loc='upper right')
    return ax

def graficar_con_te(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, te_data, fases=None, mostrar_leyenda=True):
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
    ax.plot(t_lyso_plot, v_lyso_plot, color=TABLEAU["verde"], label='LYSO (mV)', lw=0.4)
    ax.plot(t_cebr_plot, v_cebr_plot, color=TABLEAU["azul"], label='CeBr-a (mV)', lw=0.4)
    ax_te.plot(te_plot['time_ms'], te_plot['Te_0'], color=TABLEAU["morado"], label='Te_0 (eV)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_te.set_ylabel('Te (eV)', color=TABLEAU["morado"])
    # Ajustamos
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + Te_0  (shot {shot_no})')
    if mostrar_leyenda:
        ax.legend(loc='upper left')
    ax_te.legend(loc='upper right')
    return ax

def graficar_con_tau(ax, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, tau_data, fases=None, mostrar_leyenda=True):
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
    ax.plot(t_lyso_plot, v_lyso_plot, color=TABLEAU["verde"], label='LYSO (mV)', lw=0.4)
    ax.plot(t_cebr_plot, v_cebr_plot, color=TABLEAU["azul"], label='CeBr-a (mV)', lw=0.4)
    ax_tau.plot(tau_plot['time_ms'], tau_plot['tau'] * 1e6, color=TABLEAU["cafe"], label='tau_e (us)')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('V (mV)')
    ax_tau.set_ylabel('tau_e (us)', color=TABLEAU["cafe"])
    # Evitemos que los peaks numéricos de dientes de cierra aplasten la curva
    ax_tau.set_ylim(0, 3000)
    # Ajustamos
    t_ref = t_cebr_plot if len(t_cebr_plot) > 0 else t_lyso_plot
    ax.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    ax.set_title(f'Señal CeBr-a + LYSO + tau_e  (shot {shot_no})')
    if mostrar_leyenda:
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
    ax_ip.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color=TABLEAU["azul"])
    ax_ip_2 = ax_ip.twinx()
    ax_ip_2.plot(ip_data['time_ms'], ip_data['Ip'], color=TABLEAU["rojo"], label='Ip (kA)')
    ax_ip_2.set_ylabel('Ip [kA]', color=TABLEAU["rojo"])
    ax_ip.set_ylabel('CeBr [mV]')
    ax_ip.set_title(f'Ip (shot {shot_no})')
    ax_ip.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Bt superpuesto
    ax_bt.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color=TABLEAU["azul"])
    ax_bt_2 = ax_bt.twinx()
    ax_bt_2.plot(bt_data['time_ms'], bt_data['Bt'], color=TABLEAU["amarillo"], label='Bt (T)')
    ax_bt_2.set_ylabel('Bt [T]', color=TABLEAU["amarillo"])
    ax_bt.set_ylabel('CeBr [mV]')
    ax_bt.set_title(f'Bt (shot {shot_no})')
    ax_bt.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Uloop superpuesto
    ax_ul.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color=TABLEAU["azul"])
    ax_ul_2 = ax_ul.twinx()
    ax_ul_2.plot(u_loop_data['time_ms'], u_loop_data['U_loop'], color=TABLEAU["rosado"], label='U_loop (V)')
    ax_ul_2.set_ylabel('Uloop [V]', color=TABLEAU["rosado"])
    ax_ul.set_ylabel('CeBr [mV]')
    ax_ul.set_title(f'U_loop (shot {shot_no})')
    ax_ul.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # ne superpuesta
    ax_ne.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color=TABLEAU["azul"])
    ax_ne_2 = ax_ne.twinx()
    ax_ne_2.plot(ne_data['time_ms'], ne_data['ne'], color=TABLEAU["celeste"], label='ne (m^-3)')
    ax_ne_2.set_ylabel('ne (m^-3)', color=TABLEAU["celeste"])
    ax_ne.set_ylabel('CeBr [mV]')
    ax_ne.set_title(f'ne (shot {shot_no})')    
    ax_ne.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Te_0 superpuesta
    ax_te.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color=TABLEAU["azul"])
    ax_te_2 = ax_te.twinx()
    te_plot = te_data.copy()
    if fases is not None and not te_plot.empty:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        te_plot = te_plot[(te_plot['time_ms'] >= t_ini) & (te_plot['time_ms'] <= t_fin)]
    ax_te_2.plot(te_plot['time_ms'], te_plot['Te_0'], color=TABLEAU["morado"], label='Te_0 (eV)')
    ax_te_2.set_ylabel('Te (eV)', color=TABLEAU["morado"])
    ax_te.set_xlabel('Time (ms)')
    ax_te.set_ylabel('CeBr [mV]')
    ax_te.set_title(f'Te_0 (shot {shot_no})')    
    ax_te.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # tau superpuesto
    ax_tau.plot(t_cebr_plot, v_cebr_plot, lw=0.5, color=TABLEAU["azul"])
    ax_tau_2 = ax_tau.twinx()
    tau_plot = tau_data.copy()
    if fases is not None and not tau_plot.empty:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        tau_plot = tau_plot[(tau_plot['time_ms'] >= t_ini) & (tau_plot['time_ms'] <= t_fin)]
    ax_tau_2.plot(tau_plot['time_ms'], tau_plot['tau'] * 1e6, color=TABLEAU["cafe"], label='tau_e (us)')
    ax_tau_2.set_ylabel('tau_e (us)', color=TABLEAU["cafe"])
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
    ax_ip.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color=TABLEAU["verde"])
    ax_ip_2 = ax_ip.twinx()
    ax_ip_2.plot(ip_data['time_ms'], ip_data['Ip'], color=TABLEAU["rojo"], label='Ip (kA)')
    ax_ip_2.set_ylabel('Ip [kA]', color=TABLEAU["rojo"])
    ax_ip.set_ylabel('LYSO [mV]')
    ax_ip.set_title(f'Ip (shot {shot_no})')
    ax_ip.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Bt superpuesto
    ax_bt.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color=TABLEAU["verde"])
    ax_bt_2 = ax_bt.twinx()
    ax_bt_2.plot(bt_data['time_ms'], bt_data['Bt'], color=TABLEAU["amarillo"], label='Bt (T)')
    ax_bt_2.set_ylabel('Bt [T]', color=TABLEAU["amarillo"])
    ax_bt.set_ylabel('LYSO [mV]')
    ax_bt.set_title(f'Bt (shot {shot_no})')
    ax_bt.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Uloop superpuesto
    ax_ul.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color=TABLEAU["verde"])
    ax_ul_2 = ax_ul.twinx()
    ax_ul_2.plot(u_loop_data['time_ms'], u_loop_data['U_loop'], color=TABLEAU["rosado"], label='U_loop (V)')
    ax_ul_2.set_ylabel('Uloop [V]', color=TABLEAU["rosado"])
    ax_ul.set_ylabel('LYSO [mV]')
    ax_ul.set_title(f'U_loop (shot {shot_no})')
    ax_ul.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # ne superpuesta
    ax_ne.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color=TABLEAU["verde"])
    ax_ne_2 = ax_ne.twinx()
    ax_ne_2.plot(ne_data['time_ms'], ne_data['ne'], color=TABLEAU["celeste"], label='ne (m^-3)')
    ax_ne_2.set_ylabel('ne (m^-3)', color=TABLEAU["celeste"])
    ax_ne.set_ylabel('LYSO [mV]')
    ax_ne.set_title(f'ne (shot {shot_no})')    
    ax_ne.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # Te_0 superpuesta
    ax_te.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color=TABLEAU["verde"])
    ax_te_2 = ax_te.twinx()
    te_plot = te_data.copy()
    if fases is not None and not te_plot.empty:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        te_plot = te_plot[(te_plot['time_ms'] >= t_ini) & (te_plot['time_ms'] <= t_fin)]
    ax_te_2.plot(te_plot['time_ms'], te_plot['Te_0'], color=TABLEAU["morado"], label='Te_0 (eV)')
    ax_te_2.set_ylabel('Te (eV)', color=TABLEAU["morado"])
    ax_te.set_xlabel('Time (ms)')
    ax_te.set_ylabel('LYSO [mV]')
    ax_te.set_title(f'Te_0 (shot {shot_no})')    
    ax_te.set_xlim((-1, np.ceil(t_ref[-1])) if len(t_ref) > 0 else (-1, 40))
    # tau superpuesto
    ax_tau.plot(t_lyso_plot, v_lyso_plot, lw=0.5, color=TABLEAU["verde"])
    ax_tau_2 = ax_tau.twinx()
    tau_plot = tau_data.copy()
    if fases is not None and not tau_plot.empty:
        t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
        tau_plot = tau_plot[(tau_plot['time_ms'] >= t_ini) & (tau_plot['time_ms'] <= t_fin)]
    ax_tau_2.plot(tau_plot['time_ms'], tau_plot['tau'] * 1e6, color=TABLEAU["cafe"], label='tau_e (us)')
    ax_tau_2.set_ylabel('tau_e (us)', color=TABLEAU["cafe"])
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
           color=TABLEAU["azul"], alpha=0.7, linewidth=0.4)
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
           color=TABLEAU["azul"], alpha=0.7, linewidth=0.4)
    ax.set_xlabel('Amplitud de pulso U [mV]')
    ax.set_ylabel('Cuentas N [-]')
    ax.set_title(f'Histograma LYSO (shot {shot_no})')
    # Escala logarítmica recomendada para ver colas de alta energía
    ax.set_yscale('log')
    return ax

def hist_cebr_por_fases(shot_no, amp_cebr, bins_cebr, t_pk_cebr, fases, axes=None):
    """Genera un histograma por fase para CeBr"""
    # Queremos que los 3 histogramas usen los mismos bins que el original (total)
    bins_globales = np.linspace(0, 250, bins_cebr)
    solito = axes is None
    if solito:
        # Creamos la figura con 3 subplots (uno al lado del otro)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    nombres_fases = ['Start-Up', 'Flat-Top', 'Ramp-Down']
    colores = [TABLEAU["verde"], TABLEAU['naranjo'], TABLEAU["rojo"]]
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
                   color=color, alpha=0.7, linewidth=0.4)
        # Formato
        ax.set_yscale('log')
        ax.set_ylim(bottom=0.5) # Evita el error de log(0)
        ax.set_title(f'{nombre}\n(N = {len(amp_fase)} pulsos)')
        ax.set_xlabel('Amplitud [mV]')
        ax.grid(alpha=0.3)
    if solito: 
        axes[0].set_ylabel('Conteos')
        fig.suptitle(f'Histograma CeBr por fases (Shot {shot_no})', fontsize=14)
        plt.tight_layout()
        plt.show()

def hist_lyso_por_fases(shot_no, amp_lyso, bins_lyso, t_pk_lyso, fases, axes=None):
    """Genera un histograma por fase para LYSO"""
    # Queremos que los 3 histogramas usen los mismos bins que el original (total)
    bins_globales = np.linspace(0, 1200, bins_lyso)
    solito = axes is None
    if solito:
        # Creamos la figura con 3 subplots (uno al lado del otro)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    nombres_fases = ['Start-Up', 'Flat-Top', 'Ramp-Down']
    colores = [TABLEAU["verde"], TABLEAU['naranjo'], TABLEAU["rojo"]]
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
                   color=color, alpha=0.7, linewidth=0.4)
        # Formato
        ax.set_yscale('log')
        ax.set_ylim(bottom=0.5) # Evita el error de log(0)
        ax.set_title(f'{nombre}\n(N = {len(amp_fase)} pulsos)')
        ax.set_xlabel('Amplitud [mV]')
        ax.grid(alpha=0.3)
    if solito:
        axes[0].set_ylabel('Conteos')
        fig.suptitle(f'Histograma LYSO por fases (Shot {shot_no})', fontsize=14)
        plt.tight_layout()
        plt.show()

def graficar_espectro(ax, shot_no, energia_f, n_f, A, B, Er,  max_energy, log=True, ylim_bottom=1):
    """Grafica el espectro en keV"""
    E_fit = np.linspace(energia_f[0], energia_f[-1], 1000)
    ax.errorbar(energia_f, n_f, yerr=np.sqrt(n_f), fmt='.',
            color=TABLEAU["amarillo"], markersize=4, label=f'Datos filtrados CeBr')
    label_fit = f'fit (E_max ≈ {max_energy:.1f} keV)'
    ax.plot(E_fit, A * np.exp(B * E_fit), 'b-', lw=1.5, color=TABLEAU["morado"], label=label_fit)
    ax.set_xlabel('E [keV]')
    ax.set_ylabel('N [-]')
    ax.set_title(f'Espectro de energía (Er ≈ {Er:.1f} keV) - shot {shot_no}')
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



# ----- FICHAS PARA INFORME ----

def ficha_diagnosticos(shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ip_data, bt_data, u_loop_data, ne_data, te_data, tau_data, fases):
    fig = plt.figure(figsize=(18, 14))
    # Hacemos grilla de 2x2:
    gs = GridSpec(3, 2, figure=fig)
    ax_ip = fig.add_subplot(gs[0, 0])
    graficar_con_ip(ax_ip, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ip_data, fases, mostrar_leyenda=False)
    graficar_fases(ax_ip, fases, mostrar_leyenda=False)
    ax_bt = fig.add_subplot(gs[0, 1])
    graficar_con_bt(ax_bt, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, bt_data, fases, mostrar_leyenda=False)
    graficar_fases(ax_bt, fases, mostrar_leyenda=False)
    ax_u_loop = fig.add_subplot(gs[1, 0])
    graficar_con_u_loop(ax_u_loop, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, u_loop_data, fases, mostrar_leyenda=False)
    graficar_fases(ax_u_loop, fases, mostrar_leyenda=False)
    ax_ne = fig.add_subplot(gs[1, 1])
    graficar_con_ne(ax_ne, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ne_data, fases, mostrar_leyenda=False)
    graficar_fases(ax_ne, fases, mostrar_leyenda=False)
    ax_te = fig.add_subplot(gs[2, 0])
    graficar_con_te(ax_te, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, te_data, fases, mostrar_leyenda=False)
    graficar_fases(ax_te, fases, mostrar_leyenda=False)
    ax_tau = fig.add_subplot(gs[2, 1])
    graficar_con_tau(ax_tau, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, tau_data, fases, mostrar_leyenda=False)
    graficar_fases(ax_tau, fases, mostrar_leyenda=False)
    # Leyenda única extraída del primer eje (contiene LYSO, CeBr-a y las 3 fases)
    handles, labels = ax_ip.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.955), ncol=5, frameon=True)
    fig.suptitle(f'Comparativa con diagnósticos básicos — shot {shot_no}', fontsize=14, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()

def ficha_histogramas(shot_no, n_cebr, e_cebr, c_cebr, amp_cebr, bins_cebr, t_pk_cebr,
    n_lyso, e_lyso, c_lyso, amp_lyso, bins_lyso, t_pk_lyso,fases):
    fig = plt.figure(figsize=(18, 8))
    # --- Grilla principal: 2 filas (CeBr, LYSO) x 4 columnas (Total, Start-Up, Flat-Top, Ramp-Down) ---
    gs = GridSpec(
        2, 4, figure=fig,
        height_ratios=[1, 1],
        hspace=0.42,
        wspace=0.22)
    fig.subplots_adjust(
        top=0.88,
        bottom=0.08,
        left=0.06,
        right=0.97)
    # ---- Fila 0: CeBr-a ----
    ax_cebr_tot = fig.add_subplot(gs[0, 0])
    graficar_hist_cebr(ax_cebr_tot, shot_no, n_cebr, e_cebr, c_cebr)
    ax_cebr_tot.set_title(f'Total\n(N = {int(np.sum(n_cebr))} pulsos)')
    ax_cebr_tot.set_ylabel('CeBr-a\nCuentas N [-]')
    ax_cebr_tot.set_ylim(bottom=0.5)
    ax_cebr_tot.grid(alpha=0.3)
    axes_cebr_fases = [fig.add_subplot(gs[0, j], sharey=ax_cebr_tot) for j in range(1, 4)]
    hist_cebr_por_fases(shot_no, amp_cebr, bins_cebr, t_pk_cebr, fases, axes=axes_cebr_fases)
    for ax in axes_cebr_fases:
        ax.tick_params(labelleft=False)  # evita repetir números en el eje Y de las columnas 2, 3 y 4
    # ---- Fila 1: LYSO ----
    ax_lyso_tot = fig.add_subplot(gs[1, 0])
    graficar_hist_lyso(ax_lyso_tot, shot_no, n_lyso, e_lyso, c_lyso)
    ax_lyso_tot.set_title(f'Total\n(N = {int(np.sum(n_lyso))} pulsos)')
    ax_lyso_tot.set_ylabel('LYSO\nCuentas N [-]')
    ax_lyso_tot.set_ylim(bottom=0.5)
    ax_lyso_tot.grid(alpha=0.3)
    axes_lyso_fases = [fig.add_subplot(gs[1, j], sharey=ax_lyso_tot) for j in range(1, 4)]
    hist_lyso_por_fases(shot_no, amp_lyso, bins_lyso, t_pk_lyso, fases, axes=axes_lyso_fases)
    for ax in axes_lyso_fases:
        ax.tick_params(labelleft=False)
    # ---- Ajuste final y mostrar ----
    fig.suptitle(f'Distribución de amplitudes total y por fases — shot {shot_no}', fontsize=14)
    plt.show()



# ----- EXTRAS -----
def graficar_con_ip_zoom(axes, shot_no, t_cebr, v_cebr, t_lyso, v_lyso, ip_data, fases, t_zoom=(7.8, 8.6)):
    """Genera el gráfico con la señal de los scintillator + corriente de plasma (twinx)"""
    ax_cebr, ax_lyso = axes[0], axes[1]
    t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, fases=fases, invert=True)
    t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, fases=fases, invert=False)
    
    ax_cebr_ip = ax_cebr.twinx()
    ax_cebr.plot(t_cebr_plot, v_cebr_plot, color=TABLEAU["azul"], label='CeBr-a (mV)', lw=0.4)
    ax_cebr_ip.plot(ip_data['time_ms'], ip_data['Ip'], color=TABLEAU["rojo"], label='Ip (kA)')
    ax_cebr.set_xlabel('Time (ms)')
    ax_cebr.set_ylabel('V (mV)')
    ax_cebr_ip.set_ylabel('Ip (kA)', color=TABLEAU["rojo"])
    # Ajustamos para el zoom
    ax_cebr.set_xlim(t_zoom)
    ax_cebr.set_title(f'Señal CeBr-a + Ip')
    ax_cebr_ip.legend(loc='upper right')
    ax_lyso_ip = ax_lyso.twinx()
    ax_lyso.plot(t_lyso_plot, v_lyso_plot, color=TABLEAU["verde"], label='CeBr-a (mV)', lw=0.4)
    ax_lyso_ip.plot(ip_data['time_ms'], ip_data['Ip'], color=TABLEAU["rojo"], label='Ip (kA)')
    ax_lyso.set_xlabel('Time (ms)')
    ax_lyso.set_ylabel('V (mV)')
    ax_lyso_ip.set_ylabel('Ip (kA)', color=TABLEAU["rojo"])
    # Ajustamos para el zoom
    ax_lyso.set_xlim(t_zoom)
    ax_lyso.set_title(f'Señal LYSO + Ip')
    ax_lyso_ip.legend(loc='upper right')
    # Fases:
    graficar_fases(ax_cebr, fases, mostrar_leyenda=False)
    graficar_fases(ax_lyso, fases, mostrar_leyenda=False)
    fig = ax_cebr.figure
    h_cebr, l_cebr = ax_cebr.get_legend_handles_labels()
    h_lyso, l_lyso = ax_lyso.get_legend_handles_labels()
    # Combinamos LYSO + CeBr-a + las 3 fases
    handles = [h_lyso[0]] + h_cebr
    labels = [l_lyso[0]] + l_cebr
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.94),
                ncol=len(labels), frameon=True)
    return axes