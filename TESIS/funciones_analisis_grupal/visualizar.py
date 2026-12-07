import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from funciones_analisis_individual.visualizacion import preparar_signal_grafico, graficar_fases

TABLEAU = {
    "azul": "#1F77B4",
    "naranjo": "#FF7F0E",
    "verde": "#2CA02C",
    "rojo": "#D62728",
    "celeste": "#17BECF",
    "amarillo": "#BCBD22",
    "morado": "#9467BD",
    "rosado": "#E377C2",
    "cafe": "#8C564B",
    "gris": "#7F7F7F"}


def calcular_xlim_grupo(datos_grupo, margen_fin_ms=3.5, paso_redondeo_ms=5.0):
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


def obtener_t0(shot_data):
    """Devuelve el tiempo de inicio de Ip (Start-Up[0]) en ms para alinear descargas."""
    fases = shot_data.get('fases')
    if fases is not None and 'Start-Up' in fases and fases['Start-Up'] is not None:
        t0 = fases['Start-Up'][0]
        if t0 is not None and np.isfinite(t0):
            return float(t0)
    return 0.0


def graficar_centelladores_grupo(datos_grupo, titulo="Señales HXR por disparo (CeBr-a y LYSO)", etiquetas=None, xlim=None, alinear_t_inicio=True, mismo_eje_y=True):
    """Figura 1: Grilla Nx2 (1 fila por disparo; columna izquierda CeBr-a, columna derecha LYSO)."""
    
    if xlim is None:
        xlim = calcular_xlim_grupo(datos_grupo)
    n_shots = len(datos_grupo)
    alto_fig = max(5.5, 2.7 * n_shots)
    fig, axes = plt.subplots(n_shots, 2, figsize=(13, alto_fig), sharex=True,
                             sharey='col' if mismo_eje_y else False,squeeze=False)
    colores = list(TABLEAU.values())

    # Implementemos que se vean las fases en estos gráficos
    handles_fases, labels_fases = [], []

    for idx, (shot_no, data) in enumerate(datos_grupo.items()):
        color = colores[idx % len(colores)]
        label = etiquetas[shot_no] if (etiquetas and shot_no in etiquetas) else f"Shot {shot_no}"
        t0 = obtener_t0(data) if alinear_t_inicio else 0.0
        ax_cebr, ax_lyso = axes[idx, 0], axes[idx, 1]

        # Preparamos fases desplazadas por si t0 != 0
        fases = data.get('fases')
        fases_plot = {nombre: (ti - t0 if ti is not None else None, tf - t0 if tf is not None else None)
                    for nombre, (ti, tf) in fases.items()}

        t_cebr, v_cebr = data.get('CeBr', (np.array([]), np.array([])))
        t_cebr_plot, v_cebr_plot = preparar_signal_grafico(t_cebr, v_cebr, invert=True)
        if len(t_cebr_plot) > 0:
            ax_cebr.plot(t_cebr_plot - t0, v_cebr_plot, color=color, lw=0.6, label=label)
        ax_cebr.set_ylabel('CeBr-a [mV]')
        ax_cebr.legend(loc='upper right', frameon=True)
        graficar_fases(ax_cebr, fases_plot, mostrar_leyenda=False)
        ax_cebr.grid(True, linestyle='--', alpha=0.4)
        ax_cebr.set_xlim(xlim)

        t_lyso, v_lyso = data.get('LYSO', (np.array([]), np.array([])))
        t_lyso_plot, v_lyso_plot = preparar_signal_grafico(t_lyso, v_lyso, invert=False)
        if len(t_lyso_plot) > 0:
            ax_lyso.plot(t_lyso_plot - t0, v_lyso_plot, color=color, lw=0.6, label=label)
        ax_lyso.set_ylabel('LYSO [mV]')
        ax_lyso.legend(loc='upper right', frameon=True)
        graficar_fases(ax_lyso, fases_plot, mostrar_leyenda=False)
        ax_lyso.grid(True, linestyle='--', alpha=0.4)
        ax_lyso.set_xlim(xlim)

        # Guardamos los handles de las fases una sola vez (de la primera descarga que las tenga)
        if not handles_fases:
            h, l = ax_cebr.get_legend_handles_labels()
            for hi, li in zip(h, l):
                if li.startswith('Fase:'):
                    handles_fases.append(hi)
                    labels_fases.append(li)

    xlabel = 'Tiempo desde inicio de $I_p$, $t - t_0$ [ms]' if alinear_t_inicio else 'Tiempo [ms]'
    axes[0, 0].set_title('Centellador CeBr-a', fontsize=12)
    axes[0, 1].set_title('Centellador LYSO', fontsize=12)
    axes[-1, 0].set_xlabel(xlabel)
    axes[-1, 1].set_xlabel(xlabel)

    # Leyenda compartida arriba al centro para las fases
    if handles_fases:
        fig.legend(handles_fases, labels_fases, loc='upper center',
                   bbox_to_anchor=(0.5, 1.0 - (0.38 / alto_fig)), ncol=3, frameon=True)
        fig.subplots_adjust(top=1.0 - (1.05 / alto_fig))
    else:
        fig.subplots_adjust(top=1.0 - (0.75 / alto_fig))

    fig.suptitle(titulo, fontsize=14, y=0.98)
    return fig, axes


def graficar_comparativa_grupo(datos_grupo, titulo="Comparativa de descargas", etiquetas=None, xlim=None, alinear_t_inicio=True):
    """Grafica HXR, Ip, Bt, U_loop, ne, Te_0, tau_e de todos los disparos de `datos_grupo`, alineados en el inidio de Ip"""
    if not datos_grupo:
        print("Advertencia: datos_grupo está vacío.")
        return None, None
    if xlim is None:
        xlim = calcular_xlim_grupo(datos_grupo)

    fig, axes = plt.subplots(3, 2, figsize=(15, 11), sharex=True)
    ax_ip, ax_bt = axes[0, 0], axes[0, 1]
    ax_ul, ax_ne = axes[1, 0], axes[1, 1]
    ax_te, ax_tau = axes[2, 0], axes[2, 1]
    colores = list(TABLEAU.values())

    for idx, (shot_no, data) in enumerate(datos_grupo.items()):
        color = colores[idx % len(colores)]
        label = etiquetas[shot_no] if (etiquetas and shot_no in etiquetas) else f"Shot {shot_no}"
        fases = data.get('fases')
        t0 = obtener_t0(data) if alinear_t_inicio else 0.0

        # 1. Corriente de plasma Ip
        if not data['Ip'].empty:
            ax_ip.plot(data['Ip']['time_ms'] - t0, data['Ip']['Ip'], color=color, lw=1.5, label=label)
        # 2. Campo magnético toroidal Bt
        if not data['Bt'].empty:
            ax_bt.plot(data['Bt']['time_ms'] - t0, data['Bt']['Bt'], color=color, lw=1.5, label=label)
        # 3. Voltaje de loop U_loop
        if not data['U_loop'].empty:
            ax_ul.plot(data['U_loop']['time_ms'] - t0, data['U_loop']['U_loop'], color=color, lw=1.5, label=label)
        # 4. Densidad electrónica ne
        if not data['ne'].empty:
            ax_ne.plot(data['ne']['time_ms'] - t0, data['ne']['ne'], color=color, lw=1.5, label=label)
        # 5. Temperatura electrónica central Te_0 (acotada a fase con plasma)
        te_df = data['Te']
        if not te_df.empty:
            if fases is not None:
                t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
                te_df = te_df[(te_df['time_ms'] >= t_ini) & (te_df['time_ms'] <= t_fin)]
            ax_te.plot(te_df['time_ms'] - t0, te_df['Te_0'], color=color, lw=1.5, label=label)
        # 6. Tiempo de confinamiento tau_e en us (acotado a fase con plasma)
        tau_df = data['confinement_time']
        if not tau_df.empty:
            if fases is not None:
                t_ini, t_fin = fases['Start-Up'][0], fases['Ramp-Down'][1]
                tau_df = tau_df[(tau_df['time_ms'] >= t_ini) & (tau_df['time_ms'] <= t_fin)]
            ax_tau.plot(tau_df['time_ms'] - t0, tau_df['tau'] * 1e6, color=color, lw=1.5, label=label)

    # Configuración de ejes y títulos
    config_paneles = [
        (ax_ip, 'Corriente de plasma $I_p$', '$I_p$ [kA]'),
        (ax_bt, 'Campo magnético toroidal $B_t$', '$B_t$ [T]'),
        (ax_ul, 'Voltaje de loop $U_{\\mathrm{loop}}$', '$U_{\\mathrm{loop}}$ [V]'),
        (ax_ne, 'Densidad electrónica promedio $n_e$', '$n_e$ [$\\mathrm{m}^{-3}$]'),
        (ax_te, 'Temperatura electrónica central $T_{e,0}$ (Spitzer)', '$T_{e,0}$ [eV]'),
        (ax_tau, 'Tiempo de confinamiento de energía $\\tau_E$', '$\\tau_E$ [$\\mu$s]')]

    for ax, subtitulo, ylabel in config_paneles:
        ax.set_title(subtitulo)
        ax.set_ylabel(ylabel)
        ax.set_xlim(xlim)
        ax.grid(True, linestyle='--', alpha=0.4)

    xlabel = 'Tiempo desde inicio de $I_p$, $t - t_0$ [ms]' if alinear_t_inicio else 'Tiempo [ms]'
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

def graficar_tendencia_grupo(datos_grupo, valores_x, nombre_param_x="$B_{t,\\max}$ [T]", titulo="Tendencia HXR vs. parámetro de control", normalizar_tiempo=True):
    """Grafica tasa (pulsos/ms) o conteos HXR por fase y parámetros del plasma vs. parámetro variado.
    `valores_x` puede ser un dict {shot: valor} o el nombre de una clave en datos_grupo (ej. 'Bt_max', 'Bt_mean')."""
    # Para cada shot tenemos la separación por fases y la detección de HXR.
    # Podemos contar pulsos y clasificarlos según cuándo ocurririeron dentro de cada fase.
    if isinstance(valores_x, str):
        valores_x = {s: datos_grupo[s][valores_x] for s in datos_grupo}
    # Ordenamos de menor a mayor según el parámetro que estamos variando
    shots_ord = sorted(valores_x.keys(), key=lambda s: valores_x[s])
    x = [valores_x[s] for s in shots_ord]
    # Recordar que en procesar.py guardamos en diccionarios los datos de cada shot.
    # Extramos los de CeBr y los de LYSO dependiendo de si queremos graficar tasa o conteos
    clave_cebr = 'tasas_hxr' if normalizar_tiempo else 'conteos_hxr'
    clave_lyso = 'tasas_lyso' if normalizar_tiempo else 'conteos_lyso'
    unidad_y = 'Tasa HXR [pulsos/ms]' if normalizar_tiempo else 'Pulsos HXR detectados'

    su_cebr = [datos_grupo[s][clave_cebr]['Start-Up'] for s in shots_ord]
    ft_cebr = [datos_grupo[s][clave_cebr]['Flat-Top'] for s in shots_ord]
    rd_cebr = [datos_grupo[s][clave_cebr]['Ramp-Down'] for s in shots_ord]
    tot_cebr = [datos_grupo[s][clave_cebr]['Total'] for s in shots_ord]

    su_lyso = [datos_grupo[s][clave_lyso]['Start-Up'] for s in shots_ord]
    ft_lyso = [datos_grupo[s][clave_lyso]['Flat-Top'] for s in shots_ord]
    rd_lyso = [datos_grupo[s][clave_lyso]['Ramp-Down'] for s in shots_ord]
    tot_lyso = [datos_grupo[s][clave_lyso]['Total'] for s in shots_ord]
    
    ne_max = [datos_grupo[s]['ne']['ne'].max() * 1e-18 if not datos_grupo[s]['ne'].empty else np.nan for s in shots_ord]
    duracion = [
        (datos_grupo[s]['fases']['Ramp-Down'][1] - datos_grupo[s]['fases']['Start-Up'][0])
        if datos_grupo[s]['fases'] is not None else np.nan
        for s in shots_ord]
    
    # Tendremos entonces 3 paneles
    fig, (ax_cebr, ax_lyso, ax_pulsos) = plt.subplots(1, 3, figsize=(17, 4.8))

    # Panel 1: Conteos HXR por fase CeBr
    ax_cebr.plot(x, tot_cebr, 'o-', color=TABLEAU["gris"], lw=1.8, label='Total')
    ax_cebr.plot(x, su_cebr, 's--', color=TABLEAU["verde"], label='Start-Up')
    ax_cebr.plot(x, ft_cebr, '^--', color=TABLEAU["naranjo"], label='Flat-Top')
    ax_cebr.plot(x, rd_cebr, 'd--', color=TABLEAU["rojo"], label='Ramp-Down')
    # En el eje x tendremos el parámetro que estamos variando en el grupo
    ax_cebr.set_xlabel(nombre_param_x)
    ax_cebr.set_ylabel(f'{unidad_y} (CeBr-a)')
    ax_cebr.set_title('Actividad RE por fase — CeBr-a')
    ax_cebr.grid(True, linestyle='--', alpha=0.4)
    ax_cebr.legend()
    
    # Panel 2: Conteos HXR por fase LYSO
    ax_lyso.plot(x, tot_lyso, 'o-', color=TABLEAU["gris"], lw=1.8, label='Total')
    ax_lyso.plot(x, su_lyso, 's--', color=TABLEAU["verde"], label='Start-Up')
    ax_lyso.plot(x, ft_lyso, '^--', color=TABLEAU["naranjo"], label='Flat-Top')
    ax_lyso.plot(x, rd_lyso, 'd--', color=TABLEAU["rojo"], label='Ramp-Down')
    ax_lyso.set_xlabel(nombre_param_x)
    ax_lyso.set_ylabel(f'{unidad_y} (LYSO)')
    ax_lyso.set_title('Actividad RE por fase — LYSO')
    ax_lyso.grid(True, linestyle='--', alpha=0.4)
    ax_lyso.legend()

    # Panel 3: Densidad máxima y duración del plasma
    ax_pulsos_dur = ax_pulsos.twinx()
    l1 = ax_pulsos.plot(x, ne_max, 'o-', color=TABLEAU["celeste"], lw=1.8, label='$n_{e,\\max}$ [$10^{18}\\,\\mathrm{m}^{-3}$]')
    l2 = ax_pulsos_dur.plot(x, duracion, 's--', color=TABLEAU["morado"], lw=1.5, label='Duración plasma [ms]')
    ax_pulsos.set_xlabel(nombre_param_x)
    ax_pulsos.set_ylabel('$n_{e,\\max}$ [$10^{18}\\,\\mathrm{m}^{-3}$]', color='tab:cyan')
    ax_pulsos_dur.set_ylabel('Duración [ms]', color=TABLEAU["morado"])
    ax_pulsos.set_title('Densidad y duración de la descarga')
    ax_pulsos.grid(True, linestyle='--', alpha=0.4)
    lineas = l1 + l2
    ax_pulsos.legend(lineas, [l.get_label() for l in lineas], loc='best')

    fig.suptitle(titulo, fontsize=13, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig, (ax_cebr, ax_lyso, ax_pulsos)