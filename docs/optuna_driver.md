# El driver unificado sobre Optuna

Notas de diseño de `optimizers/optimizer_optuna.py` y
`optimizers/space_encoding.py`. Lo que está acá es el *por qué*: las decisiones
que no se leen en el código y las mediciones que las respaldan.

Un solo bucle ask/tell sirve a todos los samplers. Lo único que cambia entre
métodos es **qué sampler se construye** y **con qué codificación** se le
presenta la secuencia de capacidad. El objetivo que ve el algoritmo es
siempre el mismo: `objective_fn(sequence) -> float` a MAXIMIZAR, con
`CachedEvaluator` para no evaluar dos veces la misma secuencia.

| `--sampler` | Clase | Codificación | Referencia |
|---|---|---|---|
| `random` | `RandomSampler` | `index` | Bergstra & Bengio (2012) |
| `tpe` | `TPESampler` | `conditional` | Bergstra et al. (2011) |
| `gp` | `GPSampler` | `flat` | nativo de Optuna, necesita PyTorch |
| `smac` | `SMACSampler` | `flat` | Hutter et al. (2011), vía OptunaHub |

## Las tres codificaciones

La restricción es que `h` (por defecto `"Capacidad Mina"`) no puede bajar
entre períodos: `h(x[0]) >= h(base)` y `h(x[t+1]) >= h(x[t])`. Sólo una
fracción chica de las combinaciones es válida — **3003** de 11⁵ = 161051
(1,9 %) sin capacidad previa, que es el default; **1287** de 9⁵ con
`--base-id ID3` — así que proponer y descartar no es opción: la validez tiene
que venir de la codificación.

Las mediciones de esta página se tomaron con `--base-id ID3` (9 elegibles,
1287 válidas), que era el default cuando se hicieron. Las conclusiones no
dependen del tamaño del conjunto: el sesgo de `conditional` y el `log(0)` de
SMAC salen de la forma de cada codificación, no de cuántas secuencias haya.

### `conditional` — exacta, pero no uniforme

Espacio *define-by-run*: el contexto (el ID del período anterior) va **dentro
del nombre del parámetro**, `period_{t}_after_{previous_id}`. Optuna exige que
una misma clave tenga siempre las mismas opciones entre trials
(*"CategoricalDistribution does not support dynamic value space"*); metiendo
el contexto en el nombre, para una clave concreta las opciones nunca cambian,
y el dominio ofrecido ya está restringido a los IDs con `h >= h` del período
anterior. Es el patrón que Optuna documenta para espacios condicionales.

Cada propuesta es válida por construcción y el mapeo es biyectivo sobre las
el conjunto válido. La usa `tpe`.

**Pero muestrearla al azar NO es uniforme.** Elegir en cada período entre los
IDs que no bajan es un camino no decreciente, y los niveles altos lo absorben.
Medido con 200.000 sorteos sobre el caso real:

| Secuencia | Frecuencia | Uniforme sería |
|---|---|---|
| `ID11;ID11;ID11;ID11;ID11` | 11,02 % | 0,0777 % |
| `ID10;ID11;ID11;ID11;ID11` | 5,53 % | 0,0777 % |
| `ID3;ID3;ID4;ID5;ID6` | 0,0005 % | 0,0777 % |

Razón entre la más y la menos probable: **22.041x**. Por eso `random` **no**
usa esta codificación. El sesgo concentra el presupuesto en las capacidades
altas, que es justo donde está el óptimo, así que la línea base ganaría por
construcción y no por mérito del azar — el mismo razonamiento que ya estaba en
el docstring de `optimizer_random_search.py`.

### `index` — exacta y uniforme

Un solo parámetro categórico: el índice de la secuencia dentro del conjunto
válido ya enumerado. Muestrearlo al azar es uniforme sobre el conjunto por
definición, que es lo que *random search* significa en la literatura
(Bergstra & Bengio, 2012) y lo que hace `optimizer_random_search.py`.

Verificado con 200.000 sorteos sobre las 1287 de `--base-id ID3`: las 1287
alcanzadas, razón max/min **1,82x**, χ² = 1229 con 1286 gdl.

Sólo la usa `random`. Para un sampler con modelo sustituto sería inútil: miles
de niveles categóricos sin relación entre sí no le dan ninguna estructura que
aprender, mientras que una codificación por período sí.

### `flat` — espacio fijo + reparación por orden

Espacio plano y fijo: `period_0..period_{T-1}`, cada uno categórico sobre los
mismos IDs elegibles. Hace falta porque `SMACSampler` y `GPSampler` necesitan
el `search_space` **completo por adelantado** (SMAC lo traduce a un
`ConfigurationSpace` en su constructor), y ese `ConfigurationSpace` **no lleva
forbidden clauses**: el sampler no puede saber que una combinación es
inválida.

La validez se consigue **reparando** la propuesta: se ordena por `h`
ascendente. Ordenar es la proyección natural sobre el conjunto válido:

- siempre cae dentro (ordenada = no decreciente, y todos los elegibles
  cumplen `h >= h_base`);
- es sobreyectiva (una secuencia ya válida se ordena en sí misma);
- preserva el **multiconjunto** de capacidades elegidas: sólo decide el orden,
  que en el conjunto válido es único.

Las tres propiedades están verificadas por enumeración exhaustiva de las m^T
combinaciones en `tests/test_optuna.py`.

Por eso se ordena y **no** se hace running-max, que descarta información:
`(ID11,ID3,ID3,ID3,ID3)` con running-max daría `ID11` en los cinco períodos
—pierde cuatro coordenadas—, mientras ordenar da `(ID3,ID3,ID3,ID3,ID11)`.

La reparación es determinista, así que el sampler modela una función bien
definida sobre el espacio plano: la composición (ordenar → mineplan). A Optuna
se le informan los parámetros **tal como los propuso** —su modelo depende de
eso— y la secuencia realmente evaluada queda en el `user_attr` `"sequence"`
del trial. El precio es que el mapeo es muchos-a-uno: varias propuestas
distintas caen en la misma secuencia, que la caché sirve sin gastar una
corrida de mineplan.

> **`smac` no es el mismo algoritmo que `optimizer_smac.py`.** Aquél usa SMAC3
> directo en ask/tell con `ForbiddenAndConjunction` y es exacto sobre el conjunto.
> Sigue disponible como `./run_test.sh smac_directo`, para comparar
> codificación contra codificación.

## La escala del valor que se le informa al sampler

Al sampler se le informa `value / TELL_SCALE` (default `1e6`), no el VAN
crudo. No es cosmético: sin esto SMAC se cae, y no siempre, sino según la
semilla.

SMAC3 entrena su random forest sobre el costo log-escalado
(`RunHistoryLogScaledEncoder`). Ese encoder normaliza entre un mínimo
desplazado y el máximo, y el desplazamiento del mínimo termina en

```
min_y = min_y - VERY_SMALL_NUMBER        # VERY_SMALL_NUMBER = 1e-10
```

Con costos del orden de `1e7` esa resta **no existe** en float64
(`7e6 - 1e-10 == 7e6`), así que `min_y` queda igual al mínimo real. Entonces
las entradas **empatadas en el mínimo** dan

```
log((y - min_y) / (max_y - min_y)) = log(0) = -inf
```

y scikit-learn rechaza la matriz:

```
ValueError: Input y contains infinity or a value too large for dtype('float64')
```

Verificado sobre la aritmética del encoder con costos
`[-7e6, -7e6, -7e6, -6e6, -5e6]`:

| | `y` transformado |
|---|---|
| crudo | `[-inf, -inf, -inf, -0.693, 0]` |
| `/1e6` | `[-23.7, -23.7, -23.7, -0.693, 0]` |

Con el VAN real del proyecto (~5,6e7) el costo escalado queda en ~56 y la
resta sobrevive. Es el mismo escalado, por la misma razón, que ya usaba
`optimizer_smac.py` con SMAC3 directo (*"underflow de epsilon en float64"*).

Hacen falta **empates en el mínimo** para disparar el `log(0)`, y la
codificación `flat` los produce sola: al ser muchos-a-uno, varias propuestas
distintas caen en la misma secuencia y el runhistory se llena de costos
repetidos. De ahí que el fallo dependa de la semilla.

La escala sólo afecta lo que ve el sampler. Lo que se reporta, se registra en
el CSV y se compara para elegir el mejor es el **VAN real**, que sale de
`CachedEvaluator` y nunca pasa por esta división. `tpe` y `random` son
invariantes a la escala (deciden por rangos); a `smac` le importa.

## El presupuesto

`--trials` cuenta **secuencias distintas**, no rondas ask/tell: los samplers
reproponen seguido algo ya evaluado (y más aún con la codificación `flat`, por
ser muchos-a-uno), y esas las sirve la caché sin gastar una corrida real.
Contar rondas le daría a estos métodos un presupuesto menor que al resto y la
comparación sería injusta.

`--max-rounds` (default `--trials × 50`) acota el total de rondas por si el
sampler se estanca reproponiendo lo mismo.

## Reproducibilidad de SMAC

`SMACSampler` **no viene en `optuna` ni en `optuna-integration`** —
verificadas las versiones 4.1, 4.5, 4.9 y 5.1 del paquete. Se carga de
**OptunaHub**: paquete `samplers/smac_sampler`, de Difan Deng, MIT.

La primera carga baja el código a `~/.cache/optunahub` y de ahí en adelante
corre sin red. El registro apunta por defecto a la rama `main`, que puede
cambiar entre corridas, así que:

- `--optunahub-ref` permite fijar un commit;
- el **sha256** del `sampler.py` que se usó de verdad queda en
  `metadata_<método>.json`, junto al nombre del paquete.

El sha256 se resuelve **antes** de abrir la corrida: si OptunaHub no está
disponible, el fallo ocurre sin haber tocado `configuration.txt` ni escrito un
CSV a medias.

## Por qué no está `BruteForceSampler`

Avisa que agotó el espacio llamando a `study.stop()`, que sólo vale dentro de
`study.optimize()`. En ask/tell revienta con *"`Study.stop` is supposed to be
invoked inside an objective function or a callback"*.

Para recorrer el espacio completo no hace falta un sampler:
`cp.valid_sequences()` ya lo enumera, y del muestreo sistemático se encarga
`optimizers/optimizer_gridsearch.py`.

## `GPSampler` y PyTorch

`GPSampler` construye sin problemas sin `torch` y recién lo importa cuando
ajusta el GP, o sea **después** de `n_startup_trials` corridas reales de
mineplan. Fallar ahí sería tirar horas de cómputo, así que la dependencia se
comprueba antes de arrancar.

Se le pasa `deterministic_objective=True`: a `NumberOfScenarios` fijo mineplan
devuelve siempre el mismo VAN para la misma secuencia (es lo que permite usar
`CachedEvaluator`). Sin eso, `GPSampler` ajusta un término de ruido como si la
evaluación fuese estocástica y se guarda incertidumbre en puntos ya medidos.
Es el equivalente del `WhiteKernel` de ruido fijo en `1e-6` de
`optimizer_bo_gp.py`, y da la misma cota: el `DEFAULT_MINIMUM_NOISE_VAR` de
Optuna también es `1e-6`.
