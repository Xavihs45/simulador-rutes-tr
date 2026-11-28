import csv
from datetime import datetime
import heapq
import inspect
import io
import math
import os
import time
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import osmnx as ox
import streamlit as st

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    TE_CLIC_INTERACTIU = True
except ImportError:
    TE_CLIC_INTERACTIU = False

st.set_page_config(
    page_title="Simulador Rutes",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==============================================================================
# 1. CONSTANTES Y MOTOR MATEMÁTICO (IDÉNTICOS AL PROGRAMA ORIGINAL)
# ==============================================================================

POBLACIONS = ["Viladecans, Barcelona, Spain", "Gavà, Barcelona, Spain"]
FITXER_GRAF = "mapa_viladecans_gava_estudi.graphml"

W_ASTAR = 2.0
PAS_NORMAL = 15
PAS_RAPID = 40
LLINDAR_RAPID = 800

RUTES = [
    ("Ruta Urbana (Miramar -> Renfe)", (41.3175, 2.0057), (41.3112, 2.0298)),
    ("Ruta Urbana Mitjana (Torre-roja -> Vilamarina)", (41.3250, 2.0110), (41.3090, 2.0310)),
    ("Ruta Interurbana (Gavà -> Viladecans)", (41.3070, 2.0020), (41.3155, 2.0180)),
    ("Ruta Llarga (Centre Gavà -> Centre Viladecans)", (41.3050, 1.9950), (41.3180, 2.0250)),
]

# Tamaño exacto en píxeles (1:1) que cabe sin reescalado en portátil y tablet
MAPA_AMPLE_PX = 600
MAPA_ALT_PX = 480


def distancia_haversine(G, n1, n2):
    # Fórmula de Haversine
    x1, y1 = G.nodes[n1]["x"], G.nodes[n1]["y"]
    x2, y2 = G.nodes[n2]["x"], G.nodes[n2]["y"]

    R = 6371000.0
    lat1, lat2 = math.radians(y1), math.radians(y2)
    dlat = math.radians(y2 - y1)
    dlon = math.radians(x2 - x1)

    a = math.sin(dlat / 2.0)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0)**2
    if a > 1.0:
        a = 1.0
    if a < 0.0:
        a = 0.0
    return 2.0 * R * math.asin(math.sqrt(a))


def pilla_veins(G, node):
    veins = []
    for vei, dades_aresta in G.adj[node].items():
        if G.is_multigraph():
            # A vegades hi ha varis carrers paral·lels, ens quedem el més curt
            pes = min(float(d.get("length", d.get("weight", 1.0))) for d in dades_aresta.values())
        else:
            pes = float(dades_aresta.get("length", dades_aresta.get("weight", 1.0)))
        veins.append((vei, pes))
    return veins


def reconstruir_ruta(predecessors, origen, desti):
    if desti not in predecessors and origen != desti:
        return None

    ruta = []
    actual = desti
    while actual in predecessors:
        ruta.append(actual)
        actual = predecessors[actual]

    ruta.append(origen)
    ruta.reverse()
    return ruta


def executar_dijkstra(G, origen, desti):
    # Fem el recorregut amb Dijkstra clàssic
    t0 = time.perf_counter()
    cua = [(0.0, origen)]
    distancies = {origen: 0.0}
    predecessors = {}
    visitats = set()
    explorats_ordre = []

    while cua:
        cost_actual, actual = heapq.heappop(cua)

        # Evitem processar el node més d'una vegada
        if actual in visitats:
            continue

        visitats.add(actual)
        explorats_ordre.append(actual)

        # Si arribem al node final, ja podem parar
        if actual == desti:
            break

        for vei, pes in pilla_veins(G, actual):
            nou_cost = cost_actual + pes
            if vei not in distancies or nou_cost < distancies[vei]:
                distancies[vei] = nou_cost
                predecessors[vei] = actual
                heapq.heappush(cua, (nou_cost, vei))

    tf = time.perf_counter()
    temps_total = tf - t0
    cami = reconstruir_ruta(predecessors, origen, desti)
    return cami, distancies.get(desti, float('inf')), explorats_ordre, temps_total


def executar_astar(G, origen, desti, pes_h=1.0):
    t0 = time.perf_counter()
    cua = [(0.0, 0.0, origen)]
    costos_g = {origen: 0.0}
    predecessors = {}
    visitats = set()
    explorats_ordre = []

    while cua:
        cost_f, cost_g_actual, actual = heapq.heappop(cua)

        if actual in visitats:
            continue

        visitats.add(actual)
        explorats_ordre.append(actual)

        if actual == desti:
            break

        for vei, pes in pilla_veins(G, actual):
            nou_g = cost_g_actual + pes
            if vei not in costos_g or nou_g < costos_g[vei]:
                costos_g[vei] = nou_g
                predecessors[vei] = actual

                h = distancia_haversine(G, vei, desti)
                nou_f = nou_g + (pes_h * h)
                heapq.heappush(cua, (nou_f, nou_g, vei))

    tf = time.perf_counter()
    temps_total = tf - t0
    cami = reconstruir_ruta(predecessors, origen, desti)
    return cami, costos_g.get(desti, float('inf')), explorats_ordre, temps_total


# ==============================================================================
# 2. CARGA DEL GRAFO Y GEOMETRÍA EN CACHÉ
# ==============================================================================

@st.cache_resource
def carregar_mapa():
    if os.path.exists(FITXER_GRAF):
        return ox.load_graphml(FITXER_GRAF)

    G = ox.graph_from_place(POBLACIONS, network_type="drive", simplify=True)
    ox.save_graphml(G, FITXER_GRAF)
    return G


@st.cache_data
def extreure_geometria(_G):
    geom = []
    for u, v, k, d in _G.edges(keys=True, data=True):
        if "geometry" in d:
            xs, ys = d["geometry"].xy
            geom.append(list(zip(xs, ys)))
        else:
            if 'x' in _G.nodes[u] and 'x' in _G.nodes[v]:
                p1 = (_G.nodes[u]['x'], _G.nodes[u]['y'])
                p2 = (_G.nodes[v]['x'], _G.nodes[v]['y'])
                geom.append([p1, p2])

    nodes_id = list(_G.nodes())
    xs = np.array([_G.nodes[n]['x'] for n in nodes_id])
    ys = np.array([_G.nodes[n]['y'] for n in nodes_id])
    limits = (float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())) if len(xs) else (0.0, 1.0, 0.0, 1.0)
    return geom, limits, nodes_id, xs, ys


def buscar_node_proper(nodes_id, xs, ys, x, y):
    dists = np.hypot(xs - x, ys - y)
    idx = int(np.argmin(dists))
    return nodes_id[idx]


# ==============================================================================
# 3. FUNCIONES GRÁFICAS (MAPA 1:1 Y ESTADÍSTICAS)
# ==============================================================================

def crear_figura_mapa(G, geometria_carrers, limits, node_origen, node_desti,
                      pts_d=None, pts_a=None, pts_wa=None, cami_final=None):
    fig, ax = plt.subplots(figsize=(MAPA_AMPLE_PX / 100.0, MAPA_ALT_PX / 100.0), dpi=100, facecolor="#111111")
    ax.set_facecolor("#111111")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    lc = LineCollection(geometria_carrers, colors="#636e72", linewidths=1.0, alpha=0.7, zorder=1)
    ax.add_collection(lc)

    sc_d = ax.scatter([], [], s=14, color="#1e88e5", alpha=0.9, zorder=2, label="Dijkstra")
    sc_a = ax.scatter([], [], s=14, color="#fbc02d", alpha=0.9, zorder=3, label="A* Normal")
    sc_wa = ax.scatter([], [], s=14, color="#e91e63", alpha=1.0, zorder=4, label="A* Ponderat")
    linia_cami, = ax.plot([], [], c="#ffffff", lw=2.8, zorder=5, label="Cami")

    if pts_d is not None and len(pts_d) > 0:
        sc_d.set_offsets(pts_d)
    if pts_a is not None and len(pts_a) > 0:
        sc_a.set_offsets(pts_a)
    if pts_wa is not None and len(pts_wa) > 0:
        sc_wa.set_offsets(pts_wa)

    if cami_final:
        xs_c = [G.nodes[n]['x'] for n in cami_final]
        ys_c = [G.nodes[n]['y'] for n in cami_final]
        linia_cami.set_data(xs_c, ys_c)

    x_pts, y_pts, colors = [], [], []
    if node_origen is not None:
        x_pts.append(G.nodes[node_origen]['x'])
        y_pts.append(G.nodes[node_origen]['y'])
        colors.append("#4caf50")
    if node_desti is not None:
        x_pts.append(G.nodes[node_desti]['x'])
        y_pts.append(G.nodes[node_desti]['y'])
        colors.append("#f44336")

    if x_pts:
        ax.scatter(x_pts, y_pts, s=90, c=colors, marker="o", edgecolors="white", linewidths=1.5, zorder=6)

    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.axis("off")
    ax.legend(loc="upper left", facecolor="#1a1a1c", edgecolor="#444444", labelcolor="white", fontsize=8)
    return fig, sc_d, sc_a, sc_wa, linia_cami


def fig_a_bytes(fig, dpi=100):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#111111")
    buf.seek(0)
    return buf


def fig_a_pil(fig, dpi=100):
    buf = fig_a_bytes(fig, dpi=dpi)
    img = Image.open(buf).convert("RGB")
    img.load()
    return img


def dibuixar_barres_estadistiques(num_dijkstra, num_astar, num_wastar):
    fig, ax = plt.subplots(figsize=(6.8, 4.8), facecolor="#111111")
    ax.set_facecolor("#111111")

    categories = ['Dijkstra', 'A*', 'A* Ponderat']
    valors = [num_dijkstra, num_astar, num_wastar]
    colors = ['#1e88e5', '#fbc02d', '#e91e63']

    bars = ax.bar(categories, valors, color=colors, width=0.45)

    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    max_val = max(valors) if max(valors) > 0 else 1
    ax.set_ylim(0, max_val * 1.12)

    for b in bars:
        altura = b.get_height()
        if altura > 0:
            ax.text(
                b.get_x() + b.get_width() / 2,
                altura + (max_val * 0.02),
                f"{int(altura)}",
                ha='center',
                va='bottom',
                color='white',
                fontsize=9,
            )

    fig.tight_layout()
    return fig


def generar_csv_bytes(dades_historial):
    output = io.StringIO()
    writer = csv.writer(output, delimiter=';')
    writer.writerow(["Ruta", "Algo", "Dist", "Nodes", "Temps"])
    for fila in dades_historial:
        writer.writerow(fila)
    return output.getvalue().encode("utf-8")


def generar_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight', dpi=300, facecolor='#111111')
    buf.seek(0)
    return buf.getvalue()


# ==============================================================================
# 4. ESTILOS CSS PARA REPLICAR LA INTERFAZ EXACTA DE TKINTER
# ==============================================================================

st.markdown(
    """
    <style>
    header[data-testid="stHeader"] {
        background-color: #111111;
        height: 2.0rem;
    }
    .block-container {
        padding-top: 2.1rem;
        padding-bottom: 0.6rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
        max-width: 100%;
    }
    .stApp {
        background-color: #111111;
        color: #ffffff;
    }

    div[data-testid="stHorizontalBlock"] > div:first-child > div {
        background-color: #1a1a1c;
        padding: 16px 14px;
        border-radius: 4px;
    }

    .controls-title {
        text-align: center;
        font-family: 'Segoe UI', sans-serif;
        font-size: 16px;
        font-weight: bold;
        color: #ffffff;
        margin-bottom: 10px;
        letter-spacing: 0.5px;
    }

    div[class*="st-key-btn_"] button,
    div[class*="st-key-btn_"] [data-testid="stDownloadButton"] button {
        width: 100%;
        border: none !important;
        border-radius: 2px !important;
        padding: 0.40rem 0.75rem !important;
        font-family: 'Segoe UI', sans-serif !important;
        font-size: 13px !important;
        margin-bottom: -8px !important;
    }

    div.st-key-btn_dijkstra button {
        background-color: #1e88e5 !important;
        color: #ffffff !important;
        font-weight: bold !important;
    }
    div.st-key-btn_dijkstra button:hover { background-color: #1976d2 !important; }

    div.st-key-btn_astar button {
        background-color: #fbc02d !important;
        color: #000000 !important;
        font-weight: bold !important;
    }
    div.st-key-btn_astar button:hover { background-color: #f9a825 !important; }

    div.st-key-btn_wastar button {
        background-color: #e91e63 !important;
        color: #ffffff !important;
        font-weight: bold !important;
    }
    div.st-key-btn_wastar button:hover { background-color: #d81b60 !important; }

    div.st-key-btn_tots button {
        background-color: #8e24aa !important;
        color: #ffffff !important;
        font-weight: bold !important;
        margin-top: 6px !important;
        margin-bottom: 4px !important;
    }
    div.st-key-btn_tots button:hover { background-color: #7b1fa2 !important; }

    div.st-key-btn_netejar button {
        background-color: #444444 !important;
        color: #ffffff !important;
        margin-bottom: 4px !important;
    }
    div.st-key-btn_netejar button:hover { background-color: #555555 !important; }

    div.st-key-btn_csv button {
        background-color: #2e7d32 !important;
        color: #ffffff !important;
    }
    div.st-key-btn_csv button:hover { background-color: #256428 !important; }

    div.st-key-btn_png button {
        background-color: #00838f !important;
        color: #ffffff !important;
    }
    div.st-key-btn_png button:hover { background-color: #006972 !important; }

    .consola-box {
        background-color: #111811;
        color: #a5d6a7;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 12px;
        line-height: 1.4;
        padding: 10px 12px;
        height: 205px;
        overflow-y: auto;
        white-space: pre-wrap;
        border-radius: 2px;
        margin-top: 12px;
    }

    button[data-baseweb="tab"] {
        background-color: #1a1a1c !important;
        color: #ffffff !important;
        font-family: 'Segoe UI', sans-serif !important;
        font-size: 13px !important;
        padding: 6px 16px !important;
        border-radius: 2px 2px 0 0 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #1e88e5 !important;
        color: #ffffff !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: transparent !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 5. INICIALIZACIÓN DE ESTADO Y EJECUCIÓN PRINCIPAL
# ==============================================================================

G = carregar_mapa()
geometria_carrers, limits_mapa, nodes_id, nodes_xs, nodes_ys = extreure_geometria(G)

if "inicialitzat" not in st.session_state:
    st.session_state.inicialitzat = True
    st.session_state.ruta_actual = RUTES[0][0]
    st.session_state.selector_ruta = RUTES[0][0]
    st.session_state.reset_selector = False
    st.session_state.node_origen = buscar_node_proper(nodes_id, nodes_xs, nodes_ys, RUTES[0][1][1], RUTES[0][1][0])
    st.session_state.node_desti = buscar_node_proper(nodes_id, nodes_xs, nodes_ys, RUTES[0][2][1], RUTES[0][2][0])
    st.session_state.dades_historial = []
    st.session_state.res_d = None
    st.session_state.res_a = None
    st.session_state.res_wa = None
    st.session_state.mode_actiu = None
    st.session_state.animacio_pendent = False
    st.session_state.map_version = 0
    st.session_state.last_click_id = None
    nom_inicial = RUTES[0][0].split("(")[0].strip()
    st.session_state.logs = [
        "Iniciat correctament.",
        f"Carregat: {nom_inicial}",
    ]


def afegir_log(missatge):
    st.session_state.logs.append(missatge)


def netejar_resultats_simulacio():
    st.session_state.res_d = None
    st.session_state.res_a = None
    st.session_state.res_wa = None
    st.session_state.mode_actiu = None
    st.session_state.animacio_pendent = False


def canvi_de_ruta():
    nom = st.session_state.selector_ruta
    if nom is None:
        return
    st.session_state.ruta_actual = nom
    netejar_resultats_simulacio()
    st.session_state.map_version += 1
    for r in RUTES:
        if r[0] == nom:
            st.session_state.node_origen = buscar_node_proper(nodes_id, nodes_xs, nodes_ys, r[1][1], r[1][0])
            st.session_state.node_desti = buscar_node_proper(nodes_id, nodes_xs, nodes_ys, r[2][1], r[2][0])
            afegir_log(f"Carregat: {nom.split('(')[0].strip()}")
            break


def netejar_tot_callback():
    st.session_state.node_origen = None
    st.session_state.node_desti = None
    st.session_state.selector_ruta = None
    st.session_state.ruta_actual = "Ruta Personalitzada"
    netejar_resultats_simulacio()
    st.session_state.map_version += 1
    afegir_log("Netejat.")


def gestiona_clic_mapa(xdata, ydata):
    clic_n = buscar_node_proper(nodes_id, nodes_xs, nodes_ys, xdata, ydata)
    netejar_resultats_simulacio()

    if st.session_state.node_origen is None:
        st.session_state.node_origen = clic_n
    elif st.session_state.node_desti is None:
        st.session_state.node_desti = clic_n
    else:
        # Si ja estan establerts, canviem el que quedi més a prop d'on hem fet el clic
        xo = G.nodes[st.session_state.node_origen]['x']
        yo = G.nodes[st.session_state.node_origen]['y']
        xd = G.nodes[st.session_state.node_desti]['x']
        yd = G.nodes[st.session_state.node_desti]['y']

        dist_orig = math.hypot(xo - xdata, yo - ydata)
        dist_dest = math.hypot(xd - xdata, yd - ydata)

        if dist_orig < dist_dest:
            st.session_state.node_origen = clic_n
        else:
            st.session_state.node_desti = clic_n

    st.session_state.ruta_actual = "Ruta Personalitzada"
    st.session_state.reset_selector = True


def al_tocar_mapa_callback():
    key_actual = f"mapa_clic_{st.session_state.map_version}"
    clic_val = st.session_state.get(key_actual)
    if not clic_val:
        return
    xdata = limits_mapa[0] + (clic_val["x"] / MAPA_AMPLE_PX) * (limits_mapa[1] - limits_mapa[0])
    ydata = limits_mapa[3] - (clic_val["y"] / MAPA_ALT_PX) * (limits_mapa[3] - limits_mapa[2])
    gestiona_clic_mapa(xdata, ydata)


def preparar_simulacio(mode):
    if st.session_state.node_origen is None or st.session_state.node_desti is None:
        afegir_log("Toca el mapa per marcar origen (verd) i destí (vermell).")
        return

    netejar_resultats_simulacio()
    st.session_state.mode_actiu = mode
    afegir_log(f"Calculant {mode}...")

    nom_ruta_actual = st.session_state.ruta_actual.split("(")[0].strip()
    orig = st.session_state.node_origen
    dest = st.session_state.node_desti

    if mode in ["dijkstra", "tots"]:
        cami, dist, nodes, temps = executar_dijkstra(G, orig, dest)
        if cami:
            pts = np.array([[G.nodes[n]['x'], G.nodes[n]['y']] for n in nodes])
            st.session_state.res_d = {"cami": cami, "dist": dist, "nodes": nodes, "pts": pts, "temps": temps}
            st.session_state.dades_historial.append(
                [nom_ruta_actual, "Dijkstra", round(dist, 1), len(nodes), round(temps, 4)]
            )

    if mode in ["astar", "tots"]:
        cami, dist, nodes, temps = executar_astar(G, orig, dest, pes_h=1.0)
        if cami:
            pts = np.array([[G.nodes[n]['x'], G.nodes[n]['y']] for n in nodes])
            st.session_state.res_a = {"cami": cami, "dist": dist, "nodes": nodes, "pts": pts, "temps": temps}
            st.session_state.dades_historial.append(
                [nom_ruta_actual, "A_Star", round(dist, 1), len(nodes), round(temps, 4)]
            )

    if mode in ["wastar", "tots"]:
        cami, dist, nodes, temps = executar_astar(G, orig, dest, pes_h=W_ASTAR)
        if cami:
            pts = np.array([[G.nodes[n]['x'], G.nodes[n]['y']] for n in nodes])
            st.session_state.res_wa = {"cami": cami, "dist": dist, "nodes": nodes, "pts": pts, "temps": temps}
            st.session_state.dades_historial.append(
                [nom_ruta_actual, "A_Star_Ponderat", round(dist, 1), len(nodes), round(temps, 4)]
            )

    if not any([st.session_state.res_d, st.session_state.res_a, st.session_state.res_wa]):
        afegir_log("Error, camí no trobat.")
    else:
        st.session_state.animacio_pendent = True


# Se actualiza el selector antes de instanciar el widget st.selectbox
if st.session_state.reset_selector:
    st.session_state.selector_ruta = None
    st.session_state.reset_selector = False

col_controls, col_visual = st.columns([1.05, 2.75], gap="medium")

with col_controls:
    st.markdown('<div class="controls-title">CONTROLS</div>', unsafe_allow_html=True)

    st.selectbox(
        "Ruta",
        [r[0] for r in RUTES],
        placeholder="Ruta Personalitzada",
        label_visibility="collapsed",
        key="selector_ruta",
        on_change=canvi_de_ruta,
    )

    if st.button("Dijkstra", key="btn_dijkstra", use_container_width=True):
        preparar_simulacio("dijkstra")

    if st.button("A* Normal", key="btn_astar", use_container_width=True):
        preparar_simulacio("astar")

    if st.button(f"A* Ponderat (W={W_ASTAR})", key="btn_wastar", use_container_width=True):
        preparar_simulacio("wastar")

    if st.button("Tots", key="btn_tots", use_container_width=True):
        preparar_simulacio("tots")

    st.button(
        "Netejar mapa",
        key="btn_netejar",
        use_container_width=True,
        on_click=netejar_tot_callback,
    )

    csv_bytes = generar_csv_bytes(st.session_state.dades_historial)
    st.download_button(
        label="Exportar CSV",
        data=csv_bytes,
        file_name=f"Dades_{datetime.now().strftime('%H%M%S')}.csv",
        mime="text/csv",
        key="btn_csv",
        use_container_width=True,
    )

    def obtenir_cami_actiu():
        m = st.session_state.mode_actiu
        if m == "wastar" and st.session_state.res_wa:
            return st.session_state.res_wa["cami"]
        if m == "astar" and st.session_state.res_a:
            return st.session_state.res_a["cami"]
        if st.session_state.res_d:
            return st.session_state.res_d["cami"]
        if st.session_state.res_a:
            return st.session_state.res_a["cami"]
        if st.session_state.res_wa:
            return st.session_state.res_wa["cami"]
        return None

    pts_d_actual = st.session_state.res_d["pts"] if st.session_state.res_d else None
    pts_a_actual = st.session_state.res_a["pts"] if st.session_state.res_a else None
    pts_wa_actual = st.session_state.res_wa["pts"] if st.session_state.res_wa else None
    cami_actual = obtenir_cami_actiu()

    fig_export, _, _, _, _ = crear_figura_mapa(
        G, geometria_carrers, limits_mapa,
        st.session_state.node_origen, st.session_state.node_desti,
        pts_d_actual, pts_a_actual, pts_wa_actual, cami_actual
    )
    png_bytes = generar_png_bytes(fig_export)
    plt.close(fig_export)

    st.download_button(
        label="Guardar PNG",
        data=png_bytes,
        file_name=f"Mapa_{datetime.now().strftime('%H%M%S')}.png",
        mime="image/png",
        key="btn_png",
        use_container_width=True,
    )

    text_consola = "\n".join(st.session_state.logs[-25:])
    st.markdown(f'<div class="consola-box">{text_consola}</div>', unsafe_allow_html=True)


with col_visual:
    tab_mapa, tab_stats = st.tabs(["Mapa", "Estadístiques"])

    with tab_mapa:
        if st.session_state.animacio_pendent:
            espai_anim = st.empty()
            pts_d = st.session_state.res_d["pts"] if st.session_state.res_d else np.empty((0, 2))
            pts_a = st.session_state.res_a["pts"] if st.session_state.res_a else np.empty((0, 2))
            pts_wa = st.session_state.res_wa["pts"] if st.session_state.res_wa else np.empty((0, 2))

            max_n = max(len(pts_d), len(pts_a), len(pts_wa))
            pas_base = PAS_RAPID if max_n > LLINDAR_RAPID else PAS_NORMAL
            pas = max(pas_base, math.ceil(max_n / 24))

            fig_anim, sc_d, sc_a, sc_wa, _ = crear_figura_mapa(
                G, geometria_carrers, limits_mapa,
                st.session_state.node_origen, st.session_state.node_desti
            )

            idx_d, idx_a, idx_wa = 0, 0, 0
            while idx_d < len(pts_d) or idx_a < len(pts_a) or idx_wa < len(pts_wa):
                if idx_d < len(pts_d):
                    idx_d = min(idx_d + pas, len(pts_d))
                    sc_d.set_offsets(pts_d[:idx_d])
                if idx_a < len(pts_a):
                    idx_a = min(idx_a + pas, len(pts_a))
                    sc_a.set_offsets(pts_a[:idx_a])
                if idx_wa < len(pts_wa):
                    idx_wa = min(idx_wa + pas, len(pts_wa))
                    sc_wa.set_offsets(pts_wa[:idx_wa])

                espai_anim.image(fig_a_bytes(fig_anim, dpi=100), width=MAPA_AMPLE_PX)
                time.sleep(0.015)

            plt.close(fig_anim)

            st.session_state.animacio_pendent = False
            st.session_state.map_version += 1
            afegir_log("--- FI ---")
            if st.session_state.res_d:
                afegir_log(f"Dijkstra: {st.session_state.res_d['temps']:.4f}s | {len(st.session_state.res_d['nodes'])} nodes")
            if st.session_state.res_a:
                afegir_log(f"A*: {st.session_state.res_a['temps']:.4f}s | {len(st.session_state.res_a['nodes'])} nodes")
            if st.session_state.res_wa:
                afegir_log(f"A* Pond: {st.session_state.res_wa['temps']:.4f}s | {len(st.session_state.res_wa['nodes'])} nodes")
            afegir_log("")
            st.rerun()
        else:
            fig_mapa, _, _, _, _ = crear_figura_mapa(
                G, geometria_carrers, limits_mapa,
                st.session_state.node_origen, st.session_state.node_desti,
                pts_d_actual, pts_a_actual, pts_wa_actual, cami_actual
            )
            pil_mapa = fig_a_pil(fig_mapa, dpi=100)
            plt.close(fig_mapa)

            if TE_CLIC_INTERACTIU:
                key_actual = f"mapa_clic_{st.session_state.map_version}"
                sig_params = inspect.signature(streamlit_image_coordinates).parameters
                usa_callback = "on_click" in sig_params

                kwargs_clic = {
                    "width": MAPA_AMPLE_PX,
                    "key": key_actual,
                }
                if usa_callback:
                    kwargs_clic["on_click"] = al_tocar_mapa_callback

                clic_val = streamlit_image_coordinates(pil_mapa, **kwargs_clic)

                if not usa_callback and clic_val is not None:
                    click_id = (st.session_state.map_version, clic_val.get("x"), clic_val.get("y"))
                    if click_id != st.session_state.last_click_id:
                        st.session_state.last_click_id = click_id
                        xdata = limits_mapa[0] + (clic_val["x"] / MAPA_AMPLE_PX) * (limits_mapa[1] - limits_mapa[0])
                        ydata = limits_mapa[3] - (clic_val["y"] / MAPA_ALT_PX) * (limits_mapa[3] - limits_mapa[2])
                        gestiona_clic_mapa(xdata, ydata)
                        st.rerun()
            else:
                st.warning("Falta instal·lar `streamlit-image-coordinates` per al clic interactiu al mapa.")
                st.image(pil_mapa, width=MAPA_AMPLE_PX)

    with tab_stats:
        vd = len(st.session_state.res_d["nodes"]) if st.session_state.res_d else 0
        va = len(st.session_state.res_a["nodes"]) if st.session_state.res_a else 0
        vwa = len(st.session_state.res_wa["nodes"]) if st.session_state.res_wa else 0

        fig_stats = dibuixar_barres_estadistiques(vd, va, vwa)
        st.pyplot(fig_stats, use_container_width=True)
        plt.close(fig_stats)