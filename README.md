# Mineplan — parámetros por período

Optimizador de planificación minera de largo plazo (matheurística VND sobre un
modelo de bloques estocástico), extendido para aceptar **parámetros económicos y
de capacidad variables por período**.

## Atribución

- **Optimizador (`Optimizer_3.1_FV/`)**: autoría de **Aldo Quelopana**
  (aldo.quelopana@ucn.cl), Universidad Católica del Norte. Derivado de
  *AmtanaOptimizer*. La matheurística VND sigue a Lamghari et al. (2014).
- **MineFlow (`MineFlow/`)**: de **Matthew Deutsch**, bajo licencia MIT
  (ver `MineFlow/LICENSE`). Upstream: https://github.com/MineFlowCSM/MineFlow
- Este repositorio no declara licencia propia: los derechos del optimizador
  pertenecen a sus autores. Consultar antes de reutilizar.

## Cómo empezar

```bash
./build_linux.sh                       # compila mineplan y mineflow
pip install -r requirements.txt        # dependencias de la capa Python
python3 -m pytest tests -q             # 71 pruebas, ~2 min, sin tocar mineplan
./run_test.sh tpe 20 0                 # una corrida: TPE, 20 evaluaciones, semilla 0
```

La última línea deja los resultados en `resultados/runs/<run_id>/` y el log en
`logs/<run_id>/`. Si eso funciona, todo lo demás también.

## Mapa del repositorio

```
capacity_problem.py      el problema: tabla de capacidades, regla de validez,
                         enumeración de las 3003 secuencias, caché y RealRun
executer.py              corre mineplan y devuelve (VAN, tiempo)
console_ui.py            barra de progreso de las corridas largas
main.py                  una corrida suelta de mineplan, sin optimizador
datos.py                 reconstruye resultados/corridas.db desde los CSV
run_test.sh              lanza un optimizador (o los siete con run_all)
build_linux.sh           compila el C++

optimizers/              un archivo por método; ver «Optimizadores» abajo
experimentos/            lanzadores de tandas largas (horas o días)
  anteriores/            versiones superadas, se conservan por historia
analisis/                informes, gráficos y estadística sobre los resultados
tests/                   pruebas unitarias, rápidas y sin mineplan
docs/                    notas de diseño

Optimizer_3.1_FV/        el optimizador en C++ (Aldo Quelopana)
MineFlow/                MineFlow (Matthew Deutsch, MIT)
resultados/runs/         los CSV crudos de cada corrida, versionados
logs/                    un log por corrida, versionado
```

Las carpetas `resultados/` y `logs/` **se versionan a propósito**: cuestan horas
de cómputo y son el resultado del trabajo, no algo regenerable barato. La base
`resultados/corridas.db` sí es un artefacto: se reconstruye de los CSV con
`python3 datos.py`.

## Qué hace el cambio por período

Estos campos aceptan un escalar (se repite en todo el horizonte) o una lista con
exactamente `NumberOfPeriods` valores, del período 0 al N−1:

| Campo | Unidad | Regla |
|---|---|---|
| `Investment` | moneda total | No negativo; si se omite, cero |
| `MiningCapacity` | toneladas por período | No negativo |
| `MiningCost` | moneda por tonelada extraída | No negativo |
| `ProcessingCapacity` | horas de planta por período | No negativo |
| `ProcessingRate` (por modo) | toneladas por hora | Estrictamente positivo |
| `ProcessingCost` (por modo) | moneda por tonelada procesada | No negativo |

```text
Investment=0,0,0,0,0
MiningCapacity=1000000,1200000,1500000,1500000,1200000
MiningCost=25,25,23,23,24
ProcessingCapacity=4100,4500,5000,5000,4500
OperationalMode=Name=1;ProcessingRate=225,225,260,260,260;ProcessingCost=13,13,12,12,12;Recoveries=0.89,0.89;w=0.70,0.30
```

VAN por período: `VAN_t = (Ingresos_t − CostoProc_t − CostoMina_t − Investment_t) / (1+r)^t`.
El período 0 no se descuenta. La inversión se cobra aunque el período no tenga
actividad, y no se cobra en el período ficticio de bloques no extraídos.

Con parámetros variables los adelantos (*shift-before*) consideran **destinos
anteriores no adyacentes**, respetando capacidades y precedencias. Con parámetros
constantes se conserva el movimiento adyacente original.

## Compilar

Requiere `g++` con C++17 y OpenMP.

```bash
./build_linux.sh
```

Compila `MineFlow/mineflow` y `Optimizer_3.1_FV/mineplan`, respalda cualquier
binario previo como `mineplan.orig` y verifica con `ldd` que OpenMP quedó enlazado.

## Ejecutar

```bash
cd Optimizer_3.1_FV
OMP_NUM_THREADS=12 ./mineplan configuration/configuration.txt
```

El `cd` es obligatorio: el código abre `mineblocks/`, `configuration/`,
`dataForUPL/`, `sensor/` y llama a `../MineFlow/mineflow` con rutas relativas.

Salidas: `sensor/result.txt` (plan) y `sensor/period_results.csv` (20 columnas por
período: inversión, capacidad y tonelaje de mina, horas disponibles y usadas,
costos descontados, VAN por período y acumulado, tasa/costo/mineral por modo).

## Optimizadores (capa Python)

Sobre el binario hay una capa de Python que BUSCA la mejor secuencia de
capacidades: elige un ID de `configuration/casos_capacidad.csv` para cada
período, escribe `configuration.txt`, corre `mineplan` y se queda con el VAN.
La restricción del problema es que la capacidad no puede bajar entre períodos,
así que de las 11⁵ = 161051 combinaciones sólo **3003** son válidas.

Por defecto **no hay capacidad previa**: antes del período 0 no hay nada
construido, así que el período 0 elige libre entre los 11 IDs y paga la
inversión **completa** del que elija. Con `--base-id ID3` se parte de una
planta ya construida y pagada: acota `h(x[0]) >= h(ID3)` —`ID1` e `ID2` quedan
fuera, 9 elegibles y 1287 secuencias— y el período 0 cobra sólo el incremento
sobre lo ya desembolsado.

```bash
pip install -r requirements.txt
./run_test.sh smac 20 0 --scenarios 50      # un método
./run_test.sh run_all 50 0 5 --scenarios 50 # los siete en secuencia
```

`--trials` cuenta **secuencias distintas** (corridas reales de `mineplan`), no
rondas del algoritmo: las repetidas las sirve una caché y no gastan
presupuesto, para que todos los métodos se comparen con el mismo número de
corridas. `--scenarios` es cuántas realizaciones geológicas promedia cada
corrida; por defecto 1, hay que pedir 50 explícitamente.

Resultados en `resultados/runs/<run_id>/` (un CSV y un JSON de metadatos por
método) y logs en `logs/<run_id>/`, con el mismo `run_id` en ambos.

### Métodos sobre Optuna

`optimizers/optimizer_optuna.py` es un solo bucle ask/tell para todos; el
método *es* el sampler:

| `run_test.sh` | `--sampler` | Qué es |
|---|---|---|
| `random_search` | `random` | Muestreo uniforme del conjunto válido |
| `tpe` | `tpe` | TPE, Bergstra et al. (2011) |
| `smac` | `smac` | SMAC3, Hutter et al. (2011), vía OptunaHub |
| `gp` | `gp` | BO con proceso gaussiano de Optuna (necesita PyTorch) |

**SMAC3 no viene en `optuna` ni en `optuna-integration`**: el `SMACSampler`
está en OptunaHub (paquete `samplers/smac_sampler`, de Difan Deng, MIT). La
primera carga necesita red y queda en `~/.cache/optunahub`; de ahí en adelante
corre sin red. El registro apunta a la rama `main`, que puede cambiar, así que
`--optunahub-ref` permite fijar un commit y el sha256 del código que se usó de
verdad queda en los metadatos de la corrida.

### Las dos codificaciones del espacio

Cómo se le presenta la secuencia al sampler depende de lo que el sampler
acepte, y eso cambia las garantías:

- **`index`** (`random`) — un solo categórico: el índice de la secuencia en el
  conjunto válido enumerado. Exacta y **uniforme** sobre las 3003, que es lo
  que *random search* significa en la literatura (Bergstra & Bengio, 2012).
  Inútil para un sampler con modelo sustituto: miles de niveles sin relación entre
  sí no ofrecen estructura que aprender.
- **`conditional`** (`tpe`) — espacio *define-by-run*: el dominio de cada
  período ya viene restringido por el ID del anterior, y el contexto va en el
  nombre del parámetro (`period_2_after_ID7`). Exacta, pero **no uniforme**:
  elegir en cada período entre los IDs que no bajan es un camino no
  decreciente y los niveles altos lo absorben — medido con 200.000 sorteos,
  `ID11;ID11;ID11;ID11;ID11` sale 11,02% y `ID3;ID3;ID4;ID5;ID6` 0,0005%, una
  razón de 22.000x. Por eso `random` **no** la usa: el sesgo concentra el
  presupuesto donde está el óptimo y la línea base ganaría por construcción.
- **`flat`** (`smac`, `gp`) — espacio fijo `period_0..period_4`, cada uno sobre
  todos los IDs elegibles. Hace falta porque `SMACSampler` y `GPSampler`
  necesitan el espacio completo por adelantado, y el `ConfigurationSpace` que
  SMAC construye no lleva *forbidden clauses*: el sampler no puede saber que
  una combinación es inválida. La validez se consigue **reparando** la
  propuesta, ordenándola por capacidad ascendente — proyección que siempre cae
  dentro del conjunto válido, lo alcanza por completo y preserva el
  multiconjunto de capacidades elegidas. El precio es que es muchos-a-uno.

Por eso `smac` (Optuna, reparado) y `smac_directo` (SMAC3 directo con
`ForbiddenAndConjunction`, exacto sobre el conjunto válido) **no son el mismo
algoritmo**. `smac_directo`, `tpe_directo` y `random_directo` son las
implementaciones de antes de unificar; siguen disponibles para comparar
codificación contra codificación, y no entran en `run_all`.

Al sampler se le informa el VAN dividido por `1e6`. No es cosmético: SMAC
entrena su random forest sobre el costo log-escalado, y con VAN del orden de
5.6e7 el desplazamiento interno de 1e-10 se pierde en float64, los costos
empatados en el mínimo caen en `log(0) = -inf` y falla con *"Input y contains
infinity"*. La reparación muchos-a-uno produce justo esos empates. Lo que se
reporta y se guarda en el CSV es el VAN real.

### Métodos propios, sin equivalente en Optuna

`gridsearch`, `mcs` (Multilevel Coordinate Search), `bo_gp` (BO-GP sobre
scikit-learn, sin PyTorch) y `combo` (kernel bayesiano sobre grafo).

### Pruebas

```bash
python3 -m pytest tests -q        # 71 pruebas, ~2 min
```

Corren contra objetivos sintéticos instantáneos: no compilan ni llaman a
`mineplan`. Verifican que ningún método proponga una secuencia inválida, que
el presupuesto se gaste en secuencias distintas, el determinismo por semilla,
las propiedades de la reparación del espacio plano, y que los niveles de
GridSearch queden repartidos en capacidad y no en el orden alfabético de los
IDs. `test_prueba_finde.py` revisa además los comandos que arma el lanzador de
la tanda grande, corriéndolo en seco.

## Experimentos

Una corrida suelta tarda minutos; una tanda, horas o días. Los lanzadores de
`experimentos/` las organizan: son **reanudables** (saltan lo que ya tenga su
CSV completo), traen `--dry-run` para ver los comandos sin evaluar nada, y
`--smoke` para probar con presupuesto mínimo que todo corre antes de reservar
el servidor.

| Lanzador | Qué compara | Tamaño |
|---|---|---|
| `experimentos/prueba_finde.sh` | TPE vs Random vs GridSearch, con **enumeración completa** | 63.021 evaluaciones, 45 h |
| `experimentos/mttpe.sh` | TPE a 200 trials, mismos escenarios y semillas | 70.000 evaluaciones, 57 h |
| `experimentos/prueba_bayes.sh` | Los 4 bayesianos sobre un escenario | 20 trials × N repeticiones |
| `experimentos/prueba_escenarios.sh` | Los 4 bayesianos sobre varios escenarios | configurable |
| `experimentos/tres_pruebas.sh` | Tres tandas en secuencia | — |

Antes de lanzar una tanda larga:

```bash
./experimentos/preflight.sh          # 7 chequeos y una proyección de duración
./experimentos/prueba_finde.sh --dry-run
./experimentos/prueba_finde.sh --smoke
screen -S tanda
./experimentos/prueba_finde.sh
```

`preflight.sh` corre una evaluación real para medir la velocidad de **esta**
máquina y proyectar las horas. Si la tanda ya está corriendo y parece colgada,
`./experimentos/estado.sh` dice si avanza: una corrida de 200 trials tarda unos
10 minutos y entre línea y línea la pantalla queda muda, lo que se confunde
fácil con estar trabado.

## Informes y análisis

Los scripts de `analisis/` leen `resultados/corridas.db` y escriben a
`~/Desktop/resultados/` por defecto (`--salida` lo cambia). Ninguna cifra de los
informes está escrita a mano: todas salen de la base, así que no pueden
desincronizarse de los datos.

```bash
python3 datos.py                        # primero: CSV -> SQLite
python3 analisis/informe_finde.py       # el informe grande, 18 hojas + CSV
python3 analisis/explicacion_finde.py   # la hoja N explica la hoja N
python3 analisis/resumen_finde.py       # el experimento en texto plano
python3 analisis/indice_resultados.py   # índice de toda la carpeta de informes
```

| Script | Qué produce |
|---|---|
| `informe_finde.py` | El informe de la tanda grande: 18 hojas y 8 CSV |
| `explicacion_finde.py` | Documento gemelo: la hoja N explica la hoja N |
| `resumen_finde.py` | `RESUMEN.txt`, el experimento entero en texto |
| `indice_resultados.py` | `LEEME.txt` con qué es cada carpeta de informes |
| `informe_comparacion.py` | Los 4 bayesianos, 11 hojas |
| `informe_bayes.py` | Tablas y barras de máximo, promedio y desviación |
| `grafico_cortes.py` | Trials contra % que alcanza el top-1, top-5 y top-10 |
| `regresion_valida.py` | La regresión que cumple los cuatro supuestos |
| `diagnostico_2x2.py` | El `plot(modelo)` de R en 2×2 |
| `csv_para_r.py` | Exporta a CSV para analizar en R |

## Barrido de cantidad de escenarios

```bash
cd Optimizer_3.1_FV
nohup ./sweep_escenarios.sh 1 50 12 > sweep.out 2>&1 &
```

Argumentos: `DESDE HASTA HILOS`. Genera `resultados_sweep/sweep_vpn.csv`
(`cantescenarios,VPN`), el `result.txt` de cada corrida y un log por corrida.
Es reanudable: al relanzarlo salta las corridas ya completadas.

## Datos

`Optimizer_3.1_FV/mineblocks/` trae 150 realizaciones del modelo de bloques
(`realizacion000..149`), 14040 bloques cada una (27 × 40 × 13), en formato
`X,Y,Z,tonelaje,ley1,ley2,tipoRoca`. `configuration.txt` usa las primeras 50.

`MineFlow/data/` (datos de ejemplo del upstream, 46 MB) no se incluye: no lo usa
este flujo.

## Qué se midió

La tanda de `prueba_finde.sh` enumeró las 3003 secuencias de 7 escenarios, así
que por primera vez hay un **óptimo exacto** contra el que medir. Los informes
de `analisis/` salen de ahí. En una línea:

| | Brecha al óptimo, 60 evaluaciones | Encuentra el óptimo exacto |
|---|---|---|
| TPE | **0,137 %** | 213/350 corridas |
| Random Search | 1,423 % | 5/350 |
| GridSearch completo | 0 % por construcción | 7/7, gastando 3003 evaluaciones |

TPE alcanza en 6 evaluaciones lo que Random logra en 60, y en los 119 minutos
que cuesta enumerar un escenario entran 41 corridas suyas. Con 200 trials
(`mttpe.sh`) llega al óptimo exacto en el 86 % de las corridas y al top-10 en
el 100 %, ya desde el trial 78.

El detalle, con sus intervalos de confianza y sus advertencias de
interpretación, está en `~/Desktop/resultados/informe_finde/RESUMEN.txt`.

## Estado de verificación

Verificado en Linux (g++ 13.3.0, OpenMP, 40 núcleos):

- Compila sin advertencias; `libgomp` enlazado.
- La validación de entradas rechaza listas incompletas, valores vacíos,
  negativos, no numéricos y tasas de procesamiento nulas.
- Corrida completa de punta a punta. `period_results.csv` cuadra en todas sus
  identidades: costo minero = tonelaje × costo unitario; horas = mineral / tasa;
  suma del mineral por modo = total procesado; `PeriodTotal =
  DiscountedValueNoMiningCost − DiscountedMiningCost − DiscountedInvestment`;
  `CumulativeNPV` final = VAN reportado. Capacidades de mina y planta respetadas.
- **Determinancia paralela**: md5 idéntico de `sensor/result.txt` con 1, 2 y 40
  hilos (`a38565597b437d6a1211371a1192b6c3`, 2 escenarios).

Pendiente de verificar: la ruta de destinos anteriores no adyacentes, que queda
inerte mientras la configuración tenga parámetros constantes en el horizonte.
