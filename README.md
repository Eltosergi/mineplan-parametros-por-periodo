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
