import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from funciones_analisis_individual.visualizacion import preparar_signal_grafico


def _calcular_xlim_grupo(datos_grupo, margen_fin_ms=3.5, paso_redondeo_ms=5.0):
    """Calcula el límite superior común en ms a partir de la descarga más larga del grupo."""
    t_fines = []
    for shot_data in datos_grupo.values():
        fases = shot_data.get('fases')
        if fases is not None and 'Ramp-Down' in fases:
            t_fines.append(fases['Ramp-Down'][1])
    if not t_fines:
        return (-1, 40)
    t_max = np.ceil((max(t_fines) + margen_fin_ms) / paso_redondeo_ms) * paso_redondeo_ms
    return (-1, float(t_max))


def graficar_centelladores_grupo(datos_grupo, titulo="Señales HXR por disparo (CeBr-a y LYSO)", etiquetas=None, xlim=None):
    """Figura 1: Grilla Nx2 (1 fila por disparo; columna izquierda CeBr-a, columna derecha LYSO)."""
    if xlim is None:
        xlim = _calcular_xlim_grupo(datos_grupo)
    n_shots = len(datos_grupo)
    fig, axes = plt.subplots(n_shots, 2, figsize=(15, 2.7 * n_shots), sharex=True, squeeze=False)
    colores = plt.cm.tab10.colors

    for idx, (shot_no, data) in enumerate(datos_grupo.items()):
        color = colores[idx % len(colores)]
        label = etiquetas[shot_no] if (etiquetas and shot_no in etiquetas) else f"Shot {shot_no}"
        ax_cebr, ax_lyso = axes[idx, 0], axes[idx, 1]

        t_cebr, v_cebr = data.get('CeBr', (np.array([]), np.array([])))
        t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, invert=True)
        if len(t_cebr_plot) > 0:
            ax_cebr.plot(t_cebr_plot, v_cebr_plot, color=color, lw=0.6, label=label)
        ax_cebr.set_ylabel('CeBr-a [mV]')
        ax_cebr.legend(loc='upper right', frameon=True)
        ax_cebr.grid(True, linestyle='--', alpha=0.4)
        ax_cebr.set_xlim(xlim)

        t_lyso, v_lyso = data.get('LYSO', (np.array([]), np.array([])))
        t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, invert=False)
        if len(t_lyso_plot) > 0:
            ax_lyso.plot(t_lyso_plot, v_lyso_plot, color=color, lw=0.6, label=label)
        ax_lyso.set_ylabel('LYSO [mV]')
        ax_lyso.legend(loc='upper right', frameon=True)
        ax_lyso.grid(True, linestyle='--', alpha=0.4)
        ax_lyso.set_xlim(xlim)

    axes[0, 0].set_title('Centellador CeBr-a', fontsize=12)
    axes[0, 1].set_title('Centellador LYSO', fontsize=12)
    axes[-1, 0].set_xlabel('Tiempo [ms]')
    axes[-1, 1].set_xlabel('Tiempo [ms]')

    fig.suptitle(titulo, fontsize=14, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    return fig, axes


def graficar_comparativa_grupo(datos_grupo, titulo="Comparativa de descargas", etiquetas=None, xlim=None):
    """Grafica HXR, Ip, Bt, U_loop, ne, Te_0, tau_e de todos los disparos de `datos_grupo`"""
    if not datos_grupo:
        print("Advertencia: datos_grupo está vacío.")
        return None, None
    if xlim is None:
        xlim = _calcular_xlim_grupo(datos_grupo)

    fig, axes = plt.subplots(3, 2, figsize=(15, 11), sharex=True)
    ax_ip, ax_bt = axes[0, 0], axes[0, 1]
    ax_ul, ax_ne = axes[1, 0], axes[1, 1]
    ax_te, ax_tau = axes[2, 0], axes[2, 1]
    colores = plt.cm.tab10.colors

    for idx, (shot_no, data) in enumerate(datos_grupo.items()):
        color = colores[idx % len(colores)]
        label = etiquetas[shot_no] if (etiquetas and shot_no in etiquetas) else f"Shot {shot_no}"
        fases = data.get('fases')

        # 1. Corriente de plasma Ip
        if not data['Ip'].empty:
            ax_ip.plot(data['Ip']['time_ms'], data['Ip']['Ip'], color=color, lw=1.5, label=label)
        # 2. Campo magnético toroidal Bt
        if not data['Bt'].empty:
            ax_bt.plot(data['Bt']['time_ms'], data['Bt']['Bt'], color=color, lw=1.5, label=label)
        # 3. Voltaje de loop U_loop
        if not data['U_loop'].empty:
            ax_ul.plot(data['U_loop']['time_ms'], data['U_loop']['U_loop'], color=color, lw=1.5, label=label)
        # 4. Densidad electrónica ne
        if not data['ne'].empty:
            ax_ne.plot(data['ne']['time_ms'], data['ne']['ne'], color=color, lw=1.5, label=label)
        # 5. Temperatura electrónica central Te_0 (acotada a fase con plasma)
        te_df = data['Te']
        if not te_df.empty:
            if fases is not None:
                t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
                te_df = te_df[(te_df['time_ms'] >= t_ini) & (te_df['time_ms'] <= t_fin)]
            ax_te.plot(te_df['time_ms'], te_df['Te_0'], color=color, lw=1.5, label=label)
        # 6. Tiempo de confinamiento tau_e en us (acotado a fase con plasma)
        tau_df = data['confinement_time']
        if not tau_df.empty:
            if fases is not None:
                t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
                tau_df = tau_df[(tau_df['time_ms'] >= t_ini) & (tau_df['time_ms'] <= t_fin)]
            ax_tau.plot(tau_df['time_ms'], tau_df['tau'] * 1e6, color=color, lw=1.5, label=label)

    # Configuración de ejes y títulos
    config_paneles = [
        (ax_ip, 'Corriente de plasma $I_p$', '$I_p$ [kA]'),
        (ax_bt, 'Campo magnético toroidal $B_t$', '$B_t$ [T]'),
        (ax_ul, 'Voltaje de loop $U_{\\mathrm{loop}}$', '$U_{\\mathrm{loop}}$ [V]'),
        (ax_ne, 'Densidad electrónica promedio $n_e$', '$n_e$ [$\\mathrm{m}^{-3}$]'),
        (ax_te, 'Temperatura electrónica central $T_{e,0}$ (Spitzer)', '$T_{e,0}$ [eV]'),
        (ax_tau, 'Tiempo de confinamiento de energía $\\tau_E$', '$\\tau_E$ [$\\mu$s]'),
    ]

    for ax, subtitulo, ylabel in config_paneles:
        ax.set_title(subtitulo)
        ax.set_ylabel(ylabel)
        ax.set_xlim(xlim)
        ax.grid(True, linestyle='--', alpha=0.4)

    ax_tau.set_ylim(0, 3500)
    ax_te.set_xlabel('Tiempo [ms]')
    ax_tau.set_xlabel('Tiempo [ms]')
    # Una sola leyenda compartida arriba para no tapar curvas
    handles, labels = ax_ip.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.96), ncol=min(len(datos_grupo), 4), frameon=True)
    fig.suptitle(titulo, fontsize=14, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    
    return fig, axes


# GRÁFICO TENDENCIA VS. PARÁMETRO DE CONTROL

def graficar_tendencia_grupo(datos_grupo, valores_x, nombre_param_x="$B_{t,\\max}$ [T]", titulo="Tendencia HXR vs. parámetro de control"):
    """Grafica conteos HXR por fase y parámetros del plasma vs. el parámetro variado entre disparos.
    - valores_x: dict {shot_no: valor_numerico} (ej. {46490: 0.25, 46492: 0.36, ...})
    """
    shots_ord = sorted(valores_x.keys(), key=lambda s: valores_x[s])
    x = [valores_x[s] for s in shots_ord]

    su = [datos_grupo[s]['conteos_hxr']['Start-Up'] for s in shots_ord]
    ft = [datos_grupo[s]['conteos_hxr']['Flat-Top'] for s in shots_ord]
    rd = [datos_grupo[s]['conteos_hxr']['Ramp-Down'] for s in shots_ord]
    tot = [datos_grupo[s]['conteos_hxr']['Total'] for s in shots_ord]

    ne_max = [datos_grupo[s]['ne']['ne'].max() * 1e-18 if not datos_grupo[s]['ne'].empty else np.nan for s in shots_ord]
    duracion = [
        (datos_grupo[s]['fases']['Ramp-Down'][1] - datos_grupo[s]['fases']['Start-Up'][0])
        if datos_grupo[s]['fases'] is not None else np.nan
        for s in shots_ord
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel 1: Conteos HXR por fase
    ax1.plot(x, tot, 'o-', color='black', lw=1.8, label='Total')
    ax1.plot(x, su, 's--', color='tab:green', label='Start-Up')
    ax1.plot(x, ft, '^--', color='tab:orange', label='Flat-Top')
    ax1.plot(x, rd, 'd--', color='tab:red', label='Ramp-Down')
    ax1.set_xlabel(nombre_param_x)
    ax1.set_ylabel('Pulsos HXR detectados (CeBr-a)')
    ax1.set_title('Actividad RE por fase de la descarga')
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.legend()

    # Panel 2: Densidad máxima y duración del plasma
    ax2_dur = ax2.twinx()
    l1 = ax2.plot(x, ne_max, 'o-', color='tab:cyan', lw=1.8, label='$n_{e,\\max}$ [$10^{18}\\,\\mathrm{m}^{-3}$]')
    l2 = ax2_dur.plot(x, duracion, 's--', color='tab:blue', lw=1.5, label='Duración plasma [ms]')
    ax2.set_xlabel(nombre_param_x)
    ax2.set_ylabel('$n_{e,\\max}$ [$10^{18}\\,\\mathrm{m}^{-3}$]', color='tab:cyan')
    ax2_dur.set_ylabel('Duración [ms]', color='tab:blue')
    ax2.set_title('Densidad y duración de la descarga')
    ax2.grid(True, linestyle='--', alpha=0.4)

    lineas = l1 + l2
    ax2.legend(lineas, [l.get_label() for l in lineas], loc='best')

    fig.suptitle(titulo, fontsize=13)
    fig.tight_layout()
    return fig, (ax1, ax2)