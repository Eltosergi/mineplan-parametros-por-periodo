# Lanzadores superados

Lo de esta carpeta funciona, pero quedó reemplazado por algo mejor. Se conserva
porque produjo resultados que están en `resultados/runs/` y conviene poder
reconstruir con qué se generaron.

| Archivo | Lo reemplaza | Por qué |
|---|---|---|
| `prueba_masiva.py` / `.sh` | `experimentos/prueba_finde.sh` | Elegía la rejilla más fina que cupiera en el presupuesto; la tanda definitiva enumera el espacio entero y obtiene el óptimo exacto |
| `prueba_bayes_py.py` / `.sh` | `experimentos/prueba_bayes.sh` | Dos implementaciones del mismo experimento, una en Python y otra en bash. La de bash es la que se usó y la que tiene `--prefijo` |

Las rutas de estos scripts están ajustadas a esta subcarpeta, así que siguen
corriendo:

```bash
./experimentos/anteriores/prueba_masiva.sh --horas-max 55
```
