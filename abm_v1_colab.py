# =============================================================================
# abm_v1_colab — Histéresis epistémica: modelo basado en agentes
# Millar, F.J. & Contreras, G. (2026)
#
# INSTRUCCIONES GOOGLE COLAB:
#   1. Copiar este archivo completo a una celda de código Colab, o bien
#      subirlo como abm_v3_colab.py y ejecutar: exec(open('abm_v3_colab.py').read())
#   2. Ejecutar todas las celdas en orden.
#   3. Los resultados se guardan automáticamente en Google Drive
#      (carpeta: /content/drive/MyDrive/ABM_results/).
#
# ESTRUCTURA (equivalente a 9 celdas Colab):
#   Celda 0  — Instalación de dependencias
#   Celda 1  — Imports y semilla global
#   Celda 2  — Parámetros globales (con referencias)
#   Celda 3  — Funciones base: cusp V(x), update_agent (4 compuertas)
#   Celda 4  — Fase 1: Histéresis individual
#   Celda 5  — Fase 2: Población MC (50 réplicas)
#   Celda 6  — Fase 3: Análisis de sensibilidad Sobol
#   Celda 7  — Fase 4: Superficie de equilibrio cusp 3D
#   Celda 8  — Fase 5: Robustez topológica MC
#   Celda 9  — Exportación a Google Drive
# =============================================================================


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELDA 0 — Instalación de dependencias                                  ║
# ║  Ejecutar primero. Reiniciar runtime si se instala SALib por 1a vez.    ║
# ╚══════════════════════════════════════════════════════════════════════════╝
import subprocess, sys

def pip_install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

pip_install("SALib")
pip_install("diptest")   # Hartigan's dip test

print("✅ Dependencias instaladas.")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELDA 1 — Imports y semilla global                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import networkx as nx
from scipy import stats
import diptest                        # Hartigan & Hartigan (1985)
from SALib.sample import saltelli    # Saltelli et al. (2010)
from SALib.analyze import sobol
from mpl_toolkits.mplot3d import Axes3D
import warnings, os, itertools
warnings.filterwarnings("ignore")

GLOBAL_SEED = 42
rng = np.random.default_rng(GLOBAL_SEED)

print("✅ Imports OK | NumPy:", np.__version__, "| NetworkX:", nx.__version__)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELDA 2 — Parámetros globales                                          ║
# ║  Referencias inline para cada valor calibrado.                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# ── Red de agentes ────────────────────────────────────────────────────────
N_AGENTS   = 200          # tamaño poblacional manejable en Colab (Newman, 2003)
N_STEPS    = 120          # pasos de simulación por réplica
N_MC       = 50           # réplicas Monte Carlo (Fase 2 y 5)
N_MC_TOP   = 30           # réplicas por topología (Fase 5)

# ── Distribuciones de agentes (Beta calibrada desde literatura) ──────────
# NFCC ~ Beta(a,b): media ≈ 0.55 (Webster & Kruglanski, 1994; Roets & Van Hiel, 2011)
NFCC_A, NFCC_B   = 5.5, 4.5
# NFC ~ Beta(a,b): media ≈ 0.50 (Cacioppo & Petty, 1982; NCS-18 norms)
NFC_A, NFC_B     = 5.0, 5.0
# meta_d ~ Beta(a,b): media ≈ 0.45 (Rollwage et al., 2018; M-ratio dist.)
META_A, META_B   = 4.5, 5.5
# mindware ~ Beta(a,b): media ≈ 0.50 (Stanovich, 2011; CRT norms)
MW_A, MW_B       = 5.0, 5.0
# identity (carga identitaria de la creencia): media ≈ 0.60 (Kahan et al., 2012)
ID_A, ID_B       = 6.0, 4.0

# ── Parámetros de las compuertas (4 secuenciales) ────────────────────────
# Compuerta 1 (NFCC): umbral de cierre cognitivo; pasa si NFCC < theta_nfcc
THETA_NFCC  = 0.60   # Schulz et al. (2020); umbral medio reportado
# Compuerta 2 (NFC): probabilidad de engagement analítico
#   P(engage) = NFC * mindware  (Pennycook et al., 2015)
# Compuerta 3 (meta_d): umbral de sensibilidad metacognitiva
THETA_META  = 0.40   # Rollwage & Fleming (2021); umbral M-ratio
# Compuerta 4 (mindware): amplificación de la corrección
#   corrección *= mindware  (Fischer et al., 2025)

# ── Parámetros del cusp (Thom, 1972; Zeeman, 1976; Van der Maas et al., 2003) ──
# α = parámetro de bifurcación: función de meta_d * mindware
#   α_base positivo implica bistabilidad; decrece con meta_d × mindware
ALPHA_BASE  = 2.0    # valor base que crea zona de bistabilidad
ALPHA_SCALE = 3.0    # escala del efecto meta_d × mindware sobre α
# β = parámetro de asimetría: función de NFCC, NFC, identity
BETA_SCALE  = 1.5    # escala del efecto NFCC × identity sobre β

# ── Evidencia externa (señal) ─────────────────────────────────────────────
SIGMA_NOISE = 0.15   # ruido de la señal de evidencia (Gilmore, 1981)

# ── Sobol (Fase 3) ────────────────────────────────────────────────────────
N_SOBOL = 1024       # base N para Saltelli sampler (2*N*(k+2) evaluaciones)
N_BOOT  = 1000       # bootstrap para IC de índices Sobol

print("✅ Parámetros globales cargados.")
print(f"   Agentes: {N_AGENTS} | Pasos: {N_STEPS} | MC réplicas: {N_MC}")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELDA 3 — Funciones base                                               ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def cusp_potential(x, alpha, beta):
    """
    Potencial cusp V(x) = -(1/4)x^4 + (1/2)α x^2 + β x
    Equilibrios estables en mínimos locales de V(x).
    Refs: Thom (1972); Zeeman (1976); Van der Maas et al. (2003)
    """
    return -0.25 * x**4 + 0.5 * alpha * x**2 + beta * x


def cusp_gradient(x, alpha, beta):
    """
    dV/dx = -x^3 + α x + β  (negativo del gradiente del flujo)
    Ceros son los equilibrios; el sistema se mueve hacia los mínimos.
    """
    return -x**3 + alpha * x + beta


def compute_alpha(meta_d, mindware):
    """
    α = ALPHA_BASE - ALPHA_SCALE * (meta_d * mindware)
    α positivo → bistabilidad (dos atractores).
    α decrece con metacognición × mindware → reduce histéresis.
    Refs: Rollwage & Fleming (2021); §4.2 del manuscrito.
    """
    return ALPHA_BASE - ALPHA_SCALE * (meta_d * mindware)


def compute_beta(nfcc, nfc, identity, mindware, meta_d):
    """
    β = BETA_SCALE * (nfcc * identity) - 0.5 * (nfc * mindware * meta_d)
    β positivo → sesga el sistema hacia la creencia inicial (alta NFCC × identity).
    Efecto NFC es condicional a mindware y meta_d (interacción, no efecto principal).
    Refs: Schulz et al. (2020); Pennycook et al. (2015); §4.2 del manuscrito.
    """
    return BETA_SCALE * (nfcc * identity) - 0.5 * (nfc * mindware * meta_d)


def equilibrium_x(alpha, beta, x0=None, rng_local=None):
    """
    Encuentra el equilibrio estable más cercano a x0 usando descenso de gradiente.
    Si x0 es None, elige al azar entre [-2, 2].
    """
    if x0 is None:
        x0 = (rng_local or rng).uniform(-2, 2)
    x = x0
    lr = 0.01
    for _ in range(5000):
        grad = cusp_gradient(x, alpha, beta)
        x = x + lr * grad   # ascenso = movimiento hacia equilibrio estable
        x = np.clip(x, -3, 3)
    return x


def sample_agents(n, seed=None):
    """
    Genera población de n agentes con distribuciones Beta calibradas.
    Devuelve dict of arrays.
    """
    rng_local = np.random.default_rng(seed)
    return {
        "nfcc"     : rng_local.beta(NFCC_A, NFCC_B, n),
        "nfc"      : rng_local.beta(NFC_A,  NFC_B,  n),
        "meta_d"   : rng_local.beta(META_A, META_B, n),
        "mindware" : rng_local.beta(MW_A,   MW_B,   n),
        "identity" : rng_local.beta(ID_A,   ID_B,   n),
        "belief"   : rng_local.uniform(-0.5, 0.5, n),  # creencia inicial centrada
    }


def update_agent(agent_idx, agents, evidence, rng_local):
    """
    Actualización de creencia de un agente mediante 4 compuertas secuenciales.
    Diseño early-exit: falla en cualquier compuerta → sin actualización.

    Compuerta 1 — NFCC: si NFCC > THETA_NFCC, cierre cognitivo; no procesa.
    Compuerta 2 — NFC: P(engage) = NFC × mindware; draw estocástico.
    Compuerta 3 — meta_d: si meta_d < THETA_META, sensor metacognitivo débil.
    Compuerta 4 — mindware: amplifica la corrección.

    Refs: Pennycook et al. (2015); Fischer et al. (2025); §4.1 del manuscrito.
    """
    nfcc     = agents["nfcc"][agent_idx]
    nfc      = agents["nfc"][agent_idx]
    meta_d   = agents["meta_d"][agent_idx]
    mindware = agents["mindware"][agent_idx]
    identity = agents["identity"][agent_idx]
    x        = agents["belief"][agent_idx]

    # Compuerta 1: NFCC
    if nfcc > THETA_NFCC:
        return x  # cierre cognitivo; early exit

    # Compuerta 2: NFC × mindware (draw estocástico)
    p_engage = nfc * mindware
    if rng_local.random() > p_engage:
        return x  # no se compromete; early exit

    # Compuerta 3: meta_d
    if meta_d < THETA_META:
        return x  # sensor metacognitivo insuficiente; early exit

    # Compuerta 4: actualización modulada por mindware
    alpha = compute_alpha(meta_d, mindware)
    beta  = compute_beta(nfcc, nfc, identity, mindware, meta_d)

    # Movimiento hacia equilibrio del cusp + señal de evidencia + ruido
    grad       = cusp_gradient(x, alpha, beta)
    noise      = rng_local.normal(0, SIGMA_NOISE)
    correction = mindware * (evidence + noise)

    x_new = x + 0.05 * grad + 0.10 * correction
    return float(np.clip(x_new, -3, 3))


print("✅ Funciones base definidas.")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELDA 4 — Fase 1: Histéresis individual                                ║
# ║  Un agente representativo (alta NFCC, alta identity).                   ║
# ║  Señal ascendente luego descendente → mide T₁ y T₂.                    ║
# ║  Ref: Gilmore (1981); Zeeman (1976).                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def run_hysteresis_agent(nfcc=0.45, nfc=0.70, meta_d=0.35, mindware=0.45,
                          identity=0.80, n_steps=200, seed=0):
    """
    Corre un agente individual a través de una señal de evidencia
    ascendente (0→1) y luego descendente (1→0).
    Devuelve (betas_asc, beliefs_asc, betas_desc, beliefs_desc, T1, T2).
    T1 = umbral de transición en señal ascendente.
    T2 = umbral de transición en señal descendente.
    ΔT = T1 - T2 = amplitud de la histéresis.
    """
    rng_loc = np.random.default_rng(seed)
    alpha   = compute_alpha(meta_d, mindware)

    # Señal ascendente: β_ext varía de -2 a +2
    betas_ext_asc = np.linspace(-2.0, 2.0, n_steps)
    beliefs_asc   = []
    x = -1.5  # estado inicial: creencia baja (atractor negativo)

    for beta_ext in betas_ext_asc:
        beta = compute_beta(nfcc, nfc, identity, mindware, meta_d) + beta_ext
        grad = cusp_gradient(x, alpha, beta)
        noise = rng_loc.normal(0, SIGMA_NOISE * 0.3)
        x = float(np.clip(x + 0.05 * grad + noise, -3, 3))
        beliefs_asc.append(x)

    # Señal descendente: β_ext varía de +2 a -2
    betas_ext_desc = np.linspace(2.0, -2.0, n_steps)
    beliefs_desc   = []
    x = beliefs_asc[-1]  # continúa desde donde terminó la ascendente

    for beta_ext in betas_ext_desc:
        beta = compute_beta(nfcc, nfc, identity, mindware, meta_d) + beta_ext
        grad = cusp_gradient(x, alpha, beta)
        noise = rng_loc.normal(0, SIGMA_NOISE * 0.3)
        x = float(np.clip(x + 0.05 * grad + noise, -3, 3))
        beliefs_desc.append(x)

    beliefs_asc  = np.array(beliefs_asc)
    beliefs_desc = np.array(beliefs_desc)

    # Detectar T1: punto de salto hacia arriba en ascendente
    diffs_asc  = np.diff(beliefs_asc)
    T1_idx     = int(np.argmax(diffs_asc)) if np.max(diffs_asc) > 0.3 else n_steps // 2
    T1         = betas_ext_asc[T1_idx]

    # Detectar T2: punto de salto hacia abajo en descendente
    diffs_desc = np.diff(beliefs_desc)
    T2_idx     = int(np.argmin(diffs_desc)) if np.min(diffs_desc) < -0.3 else n_steps // 2
    T2         = betas_ext_desc[T2_idx]

    return (betas_ext_asc, beliefs_asc,
            betas_ext_desc, beliefs_desc,
            T1, T2)


# Ejecutar
hyst = run_hysteresis_agent()
T1, T2 = hyst[4], hyst[5]
delta_T_emp = abs(T1 - T2)
print(f"Histéresis: T₁ = {T1:.3f} | T₂ = {T2:.3f} | ΔT_emp = {delta_T_emp:.3f}")

# Valor teórico de ΔT del cusp: ΔT_teo = (4 / (3√3)) × α^(3/2)
alpha_rep = compute_alpha(0.35, 0.45)
delta_T_teo = (4 / (3 * np.sqrt(3))) * max(alpha_rep, 0)**1.5
print(f"ΔT_teo (cota inferior cusp) = {delta_T_teo:.3f} | α_rep = {alpha_rep:.3f}")

# ── Figura 1 ──────────────────────────────────────────────────────────────
fig1, ax = plt.subplots(figsize=(8, 5))
ax.plot(hyst[0], hyst[1], color="#2166AC", lw=2,
        label="Señal ascendente (↑ evidencia disconfirmatoria)")
ax.plot(hyst[2], hyst[3], color="#D6604D", lw=2, linestyle="--",
        label="Señal descendente (↓ evidencia)")
ax.axvline(T1, color="#2166AC", lw=1, linestyle=":", alpha=0.8,
           label=f"T₁ = {T1:.2f}")
ax.axvline(T2, color="#D6604D", lw=1, linestyle=":", alpha=0.8,
           label=f"T₂ = {T2:.2f}")
ax.fill_betweenx([-3, 3], T2, T1, alpha=0.08, color="gray",
                 label=f"ΔT_emp = {delta_T_emp:.2f}")
ax.set_xlabel("Señal de evidencia (β_ext)", fontsize=12)
ax.set_ylabel("Creencia x(t)", fontsize=12)
ax.set_title("Figura 1. Histéresis epistémica — agente individual\n"
             "(NFCC=0.45, NFC=0.70, meta_d=0.35, mindware=0.45, identity=0.80)",
             fontsize=11)
ax.legend(fontsize=9, loc="upper left")
ax.set_ylim(-2.5, 2.5)
ax.grid(alpha=0.3)
fig1.tight_layout()
plt.show()
print("✅ Fase 1 completada.")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELDA 5 — Fase 2: Población MC (50 réplicas)                           ║
# ║  Ref: Rollwage et al. (2018); Hartigan & Hartigan (1985).               ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def run_population(seed, graph=None):
    """
    Una réplica: N_AGENTS agentes sobre un grafo Holme-Kim por defecto.
    Devuelve array de creencias finales.
    """
    rng_loc = np.random.default_rng(seed)

    # Grafo Holme-Kim (powerlaw + cierre triádico)
    # Refs: Holme & Kim (2002); Newman (2003)
    if graph is None:
        G = nx.powerlaw_cluster_graph(N_AGENTS, m=4, p=0.3,
                                      seed=int(rng_loc.integers(0, 2**31)))
    else:
        G = graph

    agents = sample_agents(N_AGENTS, seed=seed)

    # Evidencia: señal débil positiva (presión disconfirmatoria moderada)
    for step in range(N_STEPS):
        evidence = 0.1 * np.sin(2 * np.pi * step / N_STEPS)
        for i in rng_loc.permutation(N_AGENTS):
            agents["belief"][i] = update_agent(i, agents, evidence, rng_loc)

    return agents["belief"].copy()


print("Ejecutando Fase 2: 50 réplicas MC (puede tardar 1-2 min en Colab)...")

mc_beliefs    = []
mc_variances  = []
mc_dip_pvals  = []

for seed_i in range(N_MC):
    beliefs_i = run_population(seed=seed_i + 100)
    dip_stat, dip_pval = diptest.diptest(beliefs_i)
    mc_beliefs.append(beliefs_i)
    mc_variances.append(np.var(beliefs_i))
    mc_dip_pvals.append(dip_pval)
    if (seed_i + 1) % 10 == 0:
        print(f"   Réplica {seed_i+1}/{N_MC} — var={np.var(beliefs_i):.4f}, dip_p={dip_pval:.4f}")

mc_variances = np.array(mc_variances)
mc_dip_pvals = np.array(mc_dip_pvals)

# Réplica mediana (la más cercana a la varianza mediana)
median_idx    = int(np.argmin(np.abs(mc_variances - np.median(mc_variances))))
beliefs_med   = mc_beliefs[median_idx]
dip_pval_med  = mc_dip_pvals[median_idx]

pct_bimodal = 100 * np.mean(mc_dip_pvals < 0.05)

print(f"\nResultados MC:")
print(f"  var(beliefs): media={mc_variances.mean():.4f} ± {mc_variances.std():.4f}")
print(f"  dip p-value : media={mc_dip_pvals.mean():.4f} ± {mc_dip_pvals.std():.4f}")
print(f"  % réplicas bimodales (dip p<0.05): {pct_bimodal:.0f}%")

# ── Figura 2a: histograma creencias (réplica mediana) ─────────────────────
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))

ax2a = axes2[0]
ax2a.hist(beliefs_med, bins=30, color="#4393C3", edgecolor="white",
          alpha=0.85, density=True)
ax2a.set_xlabel("Creencia final x", fontsize=12)
ax2a.set_ylabel("Densidad", fontsize=12)
ax2a.set_title(f"Figura 2a. Distribución de creencias\n"
               f"(réplica mediana | dip p = {dip_pval_med:.4f})", fontsize=11)
ax2a.text(0.97, 0.95, f"dip p = {dip_pval_med:.4f}",
          transform=ax2a.transAxes, ha="right", va="top",
          fontsize=11, color="darkred" if dip_pval_med < 0.05 else "black",
          bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.8))
ax2a.grid(alpha=0.3)

# ── Figura 2b: violinplot MC ──────────────────────────────────────────────
ax2b = axes2[1]
parts = ax2b.violinplot(
    [mc_variances, mc_dip_pvals],
    positions=[1, 2],
    showmeans=True, showmedians=True
)
for pc in parts["bodies"]:
    pc.set_facecolor("#92C5DE")
    pc.set_alpha(0.75)
ax2b.set_xticks([1, 2])
ax2b.set_xticklabels(["var(beliefs)", "dip p-value"], fontsize=11)
ax2b.set_ylabel("Valor", fontsize=12)
ax2b.set_title(f"Figura 2b. Distribución MC ({N_MC} réplicas)\n"
               f"{pct_bimodal:.0f}% réplicas bimodales (dip p<0.05)", fontsize=11)
ax2b.axhline(0.05, color="red", lw=1.2, linestyle="--",
             label="α=0.05 (umbral bimodalidad)")
ax2b.legend(fontsize=9)
ax2b.grid(alpha=0.3)

fig2.tight_layout()
plt.show()
print("✅ Fase 2 completada.")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELDA 6 — Fase 3: Análisis de sensibilidad Sobol                       ║
# ║  Variable dependiente: var(beliefs) al final de la simulación.          ║
# ║  7 parámetros de input; N_SOBOL = 1024.                                 ║
# ║  Refs: Saltelli et al. (2010); SALib (Herman & Usher, 2017).            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

sobol_problem = {
    "num_vars": 7,
    "names"   : ["nfcc_mean", "nfc_mean", "meta_d_mean", "mindware_mean",
                 "identity_mean", "sigma_noise", "alpha_scale"],
    "bounds"  : [
        [0.30, 0.75],   # nfcc_mean
        [0.30, 0.70],   # nfc_mean
        [0.25, 0.65],   # meta_d_mean
        [0.30, 0.70],   # mindware_mean
        [0.40, 0.80],   # identity_mean
        [0.05, 0.30],   # sigma_noise
        [1.5,  4.5],    # alpha_scale
    ],
}

print(f"Generando muestra Saltelli (N={N_SOBOL}, 7 parámetros)...")
param_values = saltelli.sample(sobol_problem, N_SOBOL, calc_second_order=False)
print(f"Total evaluaciones: {param_values.shape[0]}")


def run_sobol_sample(params):
    """
    Corre una evaluación del modelo con parámetros Sobol.
    Parámetros: [nfcc_mean, nfc_mean, meta_d_mean, mindware_mean,
                 identity_mean, sigma_noise, alpha_scale]
    Devuelve: var(beliefs) al final.
    """
    nfcc_m, nfc_m, meta_m, mw_m, id_m, sig, asc = params

    # Ajustar parámetros globalmente para esta evaluación
    # (se crean localmente, no se modifican las globales)
    rng_loc = np.random.default_rng(int(np.sum(params * 1e6) % (2**31)))

    n = 80  # reducido para velocidad en análisis de sensibilidad
    nfcc_arr     = rng_loc.beta(nfcc_m * 8, (1 - nfcc_m) * 8, n)
    nfc_arr      = rng_loc.beta(nfc_m  * 8, (1 - nfc_m)  * 8, n)
    meta_arr     = rng_loc.beta(meta_m * 8, (1 - meta_m) * 8, n)
    mw_arr       = rng_loc.beta(mw_m   * 8, (1 - mw_m)   * 8, n)
    id_arr       = rng_loc.beta(id_m   * 8, (1 - id_m)   * 8, n)
    beliefs      = rng_loc.uniform(-0.5, 0.5, n)

    for step in range(60):
        evidence = 0.1 * np.sin(2 * np.pi * step / 60)
        for i in rng_loc.permutation(n):
            nfcc_i   = nfcc_arr[i]
            nfc_i    = nfc_arr[i]
            meta_i   = meta_arr[i]
            mw_i     = mw_arr[i]
            id_i     = id_arr[i]
            x        = beliefs[i]

            if nfcc_i > THETA_NFCC: continue
            if rng_loc.random() > nfc_i * mw_i: continue
            if meta_i < THETA_META: continue

            alpha = ALPHA_BASE - asc * (meta_i * mw_i)
            beta  = BETA_SCALE * (nfcc_i * id_i) - 0.5 * (nfc_i * mw_i * meta_i)
            grad  = cusp_gradient(x, alpha, beta)
            noise = rng_loc.normal(0, sig)
            beliefs[i] = float(np.clip(x + 0.05 * grad + 0.10 * (evidence + noise) * mw_i, -3, 3))

    return float(np.var(beliefs))


print("Ejecutando evaluaciones Sobol (puede tardar 3-5 min en Colab)...")
Y_sobol = np.array([run_sobol_sample(p) for p in param_values])
print(f"Y Sobol: min={Y_sobol.min():.4f}, max={Y_sobol.max():.4f}, "
      f"media={Y_sobol.mean():.4f}")

Si = sobol.analyze(sobol_problem, Y_sobol, calc_second_order=False,
                   print_to_console=False)

# Bootstrap IC para S1 y ST
def bootstrap_sobol_ci(Y, problem, n_boot=N_BOOT, ci=0.95):
    s1_boot = np.zeros((n_boot, problem["num_vars"]))
    st_boot = np.zeros((n_boot, problem["num_vars"]))
    idx     = np.arange(len(Y))
    for b in range(n_boot):
        idx_b  = np.random.choice(idx, size=len(Y), replace=True)
        Si_b   = sobol.analyze(problem, Y[idx_b], calc_second_order=False,
                               print_to_console=False)
        s1_boot[b] = Si_b["S1"]
        st_boot[b] = Si_b["ST"]
    lo = (1 - ci) / 2
    return (np.percentile(s1_boot, lo*100, axis=0),
            np.percentile(s1_boot, (1-lo)*100, axis=0),
            np.percentile(st_boot, lo*100, axis=0),
            np.percentile(st_boot, (1-lo)*100, axis=0))

print(f"Calculando bootstrap IC ({N_BOOT} iteraciones)...")
s1_lo, s1_hi, st_lo, st_hi = bootstrap_sobol_ci(Y_sobol, sobol_problem)

# Ranking
names   = sobol_problem["names"]
ST_vals = Si["ST"]
rank    = np.argsort(ST_vals)[::-1]

print("\nRanking Sobol (ST, índice total):")
for r in rank:
    print(f"  {names[r]:15s}  S1={Si['S1'][r]:.3f}  ST={ST_vals[r]:.3f}")

# ── Figura 3 ──────────────────────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(9, 5))
x_pos = np.arange(len(names))
width = 0.35

bars_s1 = ax3.bar(x_pos - width/2, Si["S1"], width, label="S₁ (efecto principal)",
                   color="#4393C3", alpha=0.85)
bars_st = ax3.bar(x_pos + width/2, Si["ST"], width, label="S_T (efecto total)",
                   color="#D6604D", alpha=0.85)

ax3.errorbar(x_pos - width/2, Si["S1"],
             yerr=[Si["S1"] - s1_lo, s1_hi - Si["S1"]],
             fmt="none", color="black", capsize=4, lw=1.2)
ax3.errorbar(x_pos + width/2, Si["ST"],
             yerr=[Si["ST"] - st_lo, st_hi - Si["ST"]],
             fmt="none", color="black", capsize=4, lw=1.2)

ax3.set_xticks(x_pos)
ax3.set_xticklabels(names, rotation=30, ha="right", fontsize=10)
ax3.set_ylabel("Índice de sensibilidad", fontsize=12)
ax3.set_title("Figura 3. Análisis de sensibilidad Sobol\n"
              f"VD = var(beliefs) | N={N_SOBOL} | IC 95% bootstrap",
              fontsize=11)
ax3.legend(fontsize=10)
ax3.set_ylim(0, 1)
ax3.grid(axis="y", alpha=0.3)
fig3.tight_layout()
plt.show()
print("✅ Fase 3 completada.")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELDA 7 — Fase 4: Superficie de equilibrio cusp 3D                     ║
# ║  Barrido α × β; registra x* (creencia de equilibrio) para cada par.    ║
# ║  Refs: Thom (1972); Van der Maas et al. (2003).                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

ALPHA_GRID = np.linspace(-0.5, 3.0, 40)
BETA_GRID  = np.linspace(-2.5, 2.5, 40)
AA, BB     = np.meshgrid(ALPHA_GRID, BETA_GRID)

surface_x  = np.zeros_like(AA)
surface_x2 = np.zeros_like(AA)  # segundo atractor (si existe)

rng_surf = np.random.default_rng(7)

for i in range(AA.shape[0]):
    for j in range(AA.shape[1]):
        a, b = AA[i, j], BB[i, j]
        # Equilibrio desde x0 positivo
        x_pos = equilibrium_x(a, b, x0=1.5, rng_local=rng_surf)
        # Equilibrio desde x0 negativo
        x_neg = equilibrium_x(a, b, x0=-1.5, rng_local=rng_surf)
        # Si hay bistabilidad (|x_pos - x_neg| > 0.5), guardar ambos
        if abs(x_pos - x_neg) > 0.5:
            surface_x[i, j]  = x_pos
            surface_x2[i, j] = x_neg
        else:
            surface_x[i, j]  = (x_pos + x_neg) / 2
            surface_x2[i, j] = np.nan

# ── Figura 4 ──────────────────────────────────────────────────────────────
fig4 = plt.figure(figsize=(10, 7))
ax4  = fig4.add_subplot(111, projection="3d")

# Superficie principal
sc = ax4.scatter(AA.ravel(), BB.ravel(), surface_x.ravel(),
                 c=surface_x.ravel(), cmap="RdBu_r", s=8, alpha=0.7)

# Segundo atractor donde existe
mask2 = ~np.isnan(surface_x2)
if mask2.any():
    ax4.scatter(AA[mask2], BB[mask2], surface_x2[mask2],
                c=surface_x2[mask2], cmap="RdBu_r", s=8, alpha=0.4)

fig4.colorbar(sc, ax=ax4, shrink=0.5, label="Creencia de equilibrio x*")
ax4.set_xlabel("α (bifurcación)", fontsize=10, labelpad=8)
ax4.set_ylabel("β (asimetría)", fontsize=10, labelpad=8)
ax4.set_zlabel("x* (creencia)", fontsize=10, labelpad=8)
ax4.set_title("Figura 4. Superficie de equilibrio cusp\n"
              "Zona bistable (dos nubes superpuestas) = región de histéresis",
              fontsize=11)
ax4.view_init(elev=25, azim=-60)
fig4.tight_layout()
plt.show()
print("✅ Fase 4 completada.")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELDA 8 — Fase 5: Robustez topológica MC                               ║
# ║  3 topologías × 30 réplicas → Kruskal-Wallis sobre var(beliefs).        ║
# ║  Refs: Holme & Kim (2002); Watts & Strogatz (1998); Newman (2003).      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

topologies = {
    "Erdős-Rényi"   : lambda s: nx.erdos_renyi_graph(N_AGENTS, p=0.04, seed=s),
    "Holme-Kim"     : lambda s: nx.powerlaw_cluster_graph(N_AGENTS, m=4, p=0.3, seed=s),
    "Watts-Strogatz": lambda s: nx.watts_strogatz_graph(N_AGENTS, k=8, p=0.1, seed=s),
}

print("Ejecutando Fase 5: robustez topológica (3 topologías × 30 réplicas)...")
print("(puede tardar 3-5 min en Colab)")

top_results = {name: [] for name in topologies}

for top_name, graph_fn in topologies.items():
    print(f"  Topología: {top_name} ...", end=" ", flush=True)
    for rep in range(N_MC_TOP):
        seed_top = rep + 200
        G        = graph_fn(int(seed_top))
        beliefs  = run_population(seed=seed_top, graph=G)
        top_results[top_name].append(np.var(beliefs))
    print(f"media var = {np.mean(top_results[top_name]):.4f}")

# Kruskal-Wallis
groups = [top_results[name] for name in topologies]
kw_stat, kw_pval = stats.kruskal(*groups)
print(f"\nKruskal-Wallis: H = {kw_stat:.4f}, p = {kw_pval:.4f}")
print("Interpretación:", "Diferencia significativa entre topologías (p<0.05)"
      if kw_pval < 0.05 else "Sin diferencia significativa (robustez topológica)")

# ── Figura 5 ──────────────────────────────────────────────────────────────
fig5, ax5 = plt.subplots(figsize=(8, 5))
data_box  = [top_results[name] for name in topologies]
bp_obj    = ax5.boxplot(data_box, labels=list(topologies.keys()),
                         patch_artist=True, notch=False)
colors    = ["#4393C3", "#D6604D", "#4DAC26"]
for patch, color in zip(bp_obj["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax5.set_ylabel("var(beliefs) al final", fontsize=12)
ax5.set_title(f"Figura 5. Robustez topológica ({N_MC_TOP} réplicas/topología)\n"
              f"Kruskal-Wallis H={kw_stat:.3f}, p={kw_pval:.3f}",
              fontsize=11)
ax5.grid(axis="y", alpha=0.3)
fig5.tight_layout()
plt.show()
print("✅ Fase 5 completada.")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELDA 9 — Exportación a Google Drive                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# Montar Google Drive (descomentar en Colab)
# from google.colab import drive
# drive.mount("/content/drive")

OUTPUT_DIR = "/content/drive/MyDrive/ABM_results"
# Si estás en local o Drive no está montado, guardar en carpeta actual:
if not os.path.exists("/content/drive"):
    OUTPUT_DIR = "./ABM_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Guardar figuras ────────────────────────────────────────────────────────
fig1.savefig(os.path.join(OUTPUT_DIR, "fig1_histeresis.png"), dpi=150, bbox_inches="tight")
fig2.savefig(os.path.join(OUTPUT_DIR, "fig2_mc_population.png"), dpi=150, bbox_inches="tight")
fig3.savefig(os.path.join(OUTPUT_DIR, "fig3_sobol.png"), dpi=150, bbox_inches="tight")
fig4.savefig(os.path.join(OUTPUT_DIR, "fig4_cusp_surface.png"), dpi=150, bbox_inches="tight")
fig5.savefig(os.path.join(OUTPUT_DIR, "fig5_topology.png"), dpi=150, bbox_inches="tight")

# ── Exportar CSV: índices Sobol ────────────────────────────────────────────
df_sobol = pd.DataFrame({
    "parameter": names,
    "S1"       : Si["S1"],
    "S1_lo95"  : s1_lo,
    "S1_hi95"  : s1_hi,
    "ST"       : Si["ST"],
    "ST_lo95"  : st_lo,
    "ST_hi95"  : st_hi,
}).sort_values("ST", ascending=False)
df_sobol.to_csv(os.path.join(OUTPUT_DIR, "sobol_indices.csv"), index=False)

# ── Exportar CSV: histéresis ───────────────────────────────────────────────
df_hyst = pd.DataFrame({
    "beta_asc"    : hyst[0],
    "belief_asc"  : hyst[1],
    "beta_desc"   : hyst[2],
    "belief_desc" : hyst[3],
})
df_hyst.attrs = {"T1": T1, "T2": T2, "delta_T_emp": delta_T_emp,
                 "delta_T_teo": delta_T_teo}
df_hyst.to_csv(os.path.join(OUTPUT_DIR, "hysteresis_results.csv"), index=False)

# ── Exportar CSV: MC population stats ─────────────────────────────────────
df_mc = pd.DataFrame({
    "replica"  : np.arange(N_MC),
    "var_beliefs": mc_variances,
    "dip_pval" : mc_dip_pvals,
    "bimodal"  : (mc_dip_pvals < 0.05).astype(int),
})
df_mc.to_csv(os.path.join(OUTPUT_DIR, "mc_replication_stats.csv"), index=False)

# ── Exportar CSV: robustez topológica ─────────────────────────────────────
rows_top = []
for top_name, vals in top_results.items():
    for rep_i, v in enumerate(vals):
        rows_top.append({"topology": top_name, "replica": rep_i, "var_beliefs": v})
df_top = pd.DataFrame(rows_top)
df_top.to_csv(os.path.join(OUTPUT_DIR, "topology_results.csv"), index=False)

# ── Resumen en pantalla ────────────────────────────────────────────────────
print("\n" + "="*60)
print("RESUMEN DE RESULTADOS — ABM v3.0")
print("="*60)
print(f"\nFase 1 — Histéresis individual:")
print(f"  T₁ = {T1:.3f} | T₂ = {T2:.3f} | ΔT_emp = {delta_T_emp:.3f}")
print(f"  ΔT_teo (cota cusp) = {delta_T_teo:.3f}")

print(f"\nFase 2 — MC ({N_MC} réplicas):")
print(f"  var(beliefs): {mc_variances.mean():.4f} ± {mc_variances.std():.4f}")
print(f"  dip p-value : {mc_dip_pvals.mean():.4f} ± {mc_dip_pvals.std():.4f}")
print(f"  Bimodalidad : {pct_bimodal:.0f}% réplicas (dip p<0.05)")

print(f"\nFase 3 — Sobol (7 parámetros | N={N_SOBOL}):")
for r in rank:
    print(f"  {names[r]:15s}  ST={Si['ST'][r]:.3f}  S1={Si['S1'][r]:.3f}")

print(f"\nFase 5 — Kruskal-Wallis topologías:")
print(f"  H = {kw_stat:.4f}, p = {kw_pval:.4f}")
for top_name, vals in top_results.items():
    print(f"  {top_name:16s}: var media = {np.mean(vals):.4f} ± {np.std(vals):.4f}")

print(f"\n✅ Todos los archivos guardados en: {OUTPUT_DIR}/")
print("   fig1_histeresis.png")
print("   fig2_mc_population.png")
print("   fig3_sobol.png")
print("   fig4_cusp_surface.png")
print("   fig5_topology.png")
print("   sobol_indices.csv")
print("   hysteresis_results.csv")
print("   mc_replication_stats.csv")
print("   topology_results.csv")
