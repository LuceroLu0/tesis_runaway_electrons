import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib.gridspec import GridSpec
import numpy as np

from funciones_analisis_individual import procesamiento as proce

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
        mask = (t_pk_cebr >= t_ini) & (t_pk_cebr < t_fin)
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
    bins_globales = np.linspace(0, 250, bins_lyso)
    # Creamos la figura con 3 subplots (uno al lado del otro)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    nombres_fases = ['Start-Up', 'Flat-Top', 'Ramp-Down']
    colores = ['tab:green', 'tab:orange', 'tab:red']
    for ax, nombre, color in zip(axes, nombres_fases, colores):
        # Extraemos el inicio y fin de la fase
        t_ini, t_fin = fases[nombre]
        # Filtramos los picos que caen en esta fase
        mask = (t_pk_lyso >= t_ini) & (t_pk_lyso < t_fin)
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