# abm_v1_colab — Modelo de Histéresis Epistémica

**Modelo Basado en Agentes (ABM) con arquitectura disposicional y catástrofe cusp**

> Millar, F. J., & Contreras, G. (2026). *abm_v1_colab: Modelo basado en agentes de histéresis epistémica* (Versión 1.0.0) [Software]. GitHub. https://github.com/fcojaviermillar/abm-epistemic-hysteresis

Desarrollado como material computacional de la tesis:

> Millar, F. J. (2026). *Sesgo de confirmación como falla del monitor de segundo orden: un modelo disposicional-dinámico de la histéresis epistémica*. Licenciatura en Psicología, Universidad SEK.

---

## Descripción del modelo

Este ABM implementa un marco disposicional-dinámico para explicar la **histéresis epistémica**: el fenómeno por el cual una creencia persiste ante evidencia disconfirmatoria y solo se revierte cuando esa evidencia supera un umbral superior al que la generó originalmente. La asimetría entre el umbral de adopción (T₁) y el umbral de abandono (T₂) define la amplitud de la histéresis (ΔT = T₁ − T₂).

El modelo conecta cuatro disposiciones cognitivas del agente — **NFCC** (*Need for Cognitive Closure*), **NFC** (*Need for Cognition*), **meta-d'** (eficiencia metacognitiva) y **mindware** (heurísticas de pensamiento crítico) — con los parámetros de bifurcación (α, β) de una **catástrofe cusp** (Thom, 1972; Zeeman, 1976), generando predicciones sobre polarización bimodal y dinámica de transiciones de fase en creencias.

### Resultados esperados del modelo de referencia

| Medida | Valor |
|--------|-------|
| Umbral de transición ascendente T₁ | ≈ +1.20 |
| Umbral de transición descendente T₂ | ≈ −1.17 |
| Amplitud empírica ΔT_emp | ≈ 2.37 |
| Cota teórica cusp ΔT_teo | ≈ 1.12 |
| Bimodalidad (Hartigan dip *p* < 0.05) | 100% de réplicas MC |
| Robustez topológica (Kruskal-Wallis) | *H* = 0.035, *p* = 0.98 |

**Ranking Sobol** (VD = var(creencias), índice total *S*_T):

| Rango | Parámetro | *S*_T |
|-------|-----------|-------|
| 1 | Carga identitaria | 0.356 |
| 2 | Mindware | 0.297 |
| 3 | NFC | 0.247 |
| 4 | Meta-d' | 0.144 |
| 5 | NFCC | 0.091 |

---

## Parámetros del modelo

### Distribuciones de agentes (Beta calibrada desde literatura)

| Parámetro | Distribución | Media | Referencia |
|-----------|-------------|-------|------------|
| NFCC | Beta(5.5, 4.5) | 0.55 | Webster & Kruglanski (1994); Roets & Van Hiel (2011) |
| NFC | Beta(5.0, 5.0) | 0.50 | Cacioppo & Petty (1982); NCS-18 norms |
| Meta-d' | Beta(4.5, 5.5) | 0.45 | Rollwage et al. (2018); M-ratio dist. |
| Mindware | Beta(5.0, 5.0) | 0.50 | Stanovich (2011); CRT norms |
| Identidad | Beta(6.0, 4.0) | 0.60 | Kahan et al. (2012) |

### Parámetros de las 4 compuertas secuenciales

| Compuerta | Variable | Condición para pasar | Referencia |
|-----------|----------|----------------------|------------|
| 1 | NFCC | NFCC < θ_NFCC = 0.60 | Schulz et al. (2020) |
| 2 | NFC × mindware | Draw estocástico: *p* = NFC × mindware | Pennycook et al. (2015) |
| 3 | Meta-d' | meta_d > θ_meta = 0.40 | Rollwage & Fleming (2021) |
| 4 | Mindware | Corrección *= mindware | Fischer et al. (2025) |

### Parámetros del cusp

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `ALPHA_BASE` | 2.0 | Valor base que crea zona de bistabilidad |
| `ALPHA_SCALE` | 3.0 | Escala del efecto meta-d' × mindware sobre α |
| `BETA_SCALE` | 1.5 | Escala del efecto NFCC × identidad sobre β |
| `SIGMA_NOISE` | 0.15 | Ruido de la señal de evidencia |

Las funciones de mapeo son:

```
α = ALPHA_BASE − ALPHA_SCALE × (meta_d × mindware)
β = BETA_SCALE × (nfcc × identity) − 0.5 × (nfc × mindware × meta_d)
```

### Parámetros de red y simulación

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `N_AGENTS` | 200 | Tamaño poblacional |
| `N_STEPS` | 120 | Pasos de simulación por réplica |
| `N_MC` | 50 | Réplicas Monte Carlo (Fases 2 y 5) |
| `N_SOBOL` | 1024 | Base N para Saltelli sampler |
| `GLOBAL_SEED` | 42 | Semilla global para reproducibilidad |

---

## Estructura del script

El script `abm_v1_colab.py` equivale a 10 celdas de Google Colab:

| Celda | Contenido |
|-------|-----------|
| 0 | Instalación de dependencias (SALib, diptest) |
| 1 | Imports y semilla global |
| 2 | Parámetros globales con referencias inline |
| 3 | Funciones base: `cusp_potential`, `cusp_gradient`, `compute_alpha`, `compute_beta`, `equilibrium_x`, `sample_agents`, `update_agent` |
| 4 | **Fase 1**: Histéresis individual (agente representativo) |
| 5 | **Fase 2**: Población MC (50 réplicas) + test de Hartigan |
| 6 | **Fase 3**: Análisis de sensibilidad Sobol (7 parámetros) |
| 7 | **Fase 4**: Superficie de equilibrio cusp 3D (barrido α × β) |
| 8 | **Fase 5**: Robustez topológica MC (3 topologías × 30 réplicas) |
| 9 | Exportación a Google Drive / carpeta local |

---

## Dependencias

```
numpy
pandas
matplotlib
networkx
scipy
SALib
diptest
```

Instalar dependencias no incluidas en Colab:

```bash
pip install SALib diptest
```

El resto (`numpy`, `pandas`, `matplotlib`, `networkx`, `scipy`) vienen preinstalados en Google Colab.

---

## Cómo reproducir

### Google Colab (recomendado)

1. Subir `abm_v1_colab.py` a la sesión de Colab (o abrir desde Drive).
2. Ejecutar:
   ```python
   exec(open('abm_v1_colab.py').read())
   ```
3. Para guardar los resultados en Google Drive, descomentar las líneas de `drive.mount` en la Celda 9.

**Tiempo estimado de ejecución completa en Colab:** ~8–12 minutos (CPU gratuita).

### Ejecución local

```bash
# Instalar dependencias
pip install SALib diptest numpy pandas matplotlib networkx scipy

# Ejecutar
python abm_v1_colab.py
```

Los resultados se guardan automáticamente en `./ABM_results/`.

---

## Salidas generadas

| Archivo | Contenido |
|---------|-----------|
| `fig1_histeresis.png` | Curva de histéresis individual (señal ascendente y descendente) |
| `fig2_mc_population.png` | Distribución de creencias + violinplot MC (50 réplicas) |
| `fig3_sobol.png` | Índices Sobol S₁ y S_T con IC 95% bootstrap |
| `fig4_cusp_surface.png` | Superficie de equilibrio cusp 3D (α × β × x*) |
| `fig5_topology.png` | Boxplots de robustez topológica |
| `sobol_indices.csv` | S₁, S_T e IC 95% para los 7 parámetros |
| `hysteresis_results.csv` | Trayectorias forward/backward (β, x) |
| `mc_replication_stats.csv` | var(creencias) y dip p-value por réplica |
| `topology_results.csv` | var(creencias) por topología × réplica |

---

## Marco teórico

| Componente | Implementación | Referencias |
|------------|---------------|-------------|
| Potencial cusp | V(x) = −¼x⁴ + ½αx² + βx | Thom (1972); Zeeman (1976) |
| α = f(meta-d', mindware) | α decrece con meta-d' × mindware | Rollwage & Fleming (2021) |
| β = f(NFCC, NFC, identidad) | β aumenta con NFCC × identidad | Schulz et al. (2020) |
| 4 compuertas secuenciales | NFCC → NFC → meta-d' → mindware | Pennycook et al. (2015); Fischer et al. (2025) |
| Topologías de red | Erdős-Rényi, Holme-Kim, Watts-Strogatz | Holme & Kim (2002); Newman (2003) |
| Análisis de sensibilidad | Sobol quasi-MC (SALib) | Saltelli et al. (2010); Herman & Usher (2017) |
| Test de bimodalidad | Test dip de Hartigan | Hartigan & Hartigan (1985) |

---

## Cita sugerida (APA 7)

```
Millar, F. J., & Contreras, G. (2026). abm_v1_colab: Modelo basado en agentes
de histéresis epistémica (Versión 1.0.0) [Software]. GitHub.
https://github.com/fcojaviermillar/abm-epistemic-hysteresis
```

Para citas en texto: (Millar & Contreras, 2026)

Ver también el archivo `CITATION.cff` — GitHub lo despliega automáticamente como botón "Cite this repository".

---

## Licencia

MIT — libre uso y adaptación con atribución. Ver archivo `LICENSE`.
