"""Prueba de experimentos/prueba_finde.py: que los comandos que arma sean los que
los optimizadores aceptan. Corre con --dry-run, asi que no evalua nada ni
necesita los binarios compilados.

Existe por un bug concreto: main() reusaba el nombre `extra` —los flags que
se reenvian a los optimizadores— para los escenarios sorteados, asi que
"11 70" se colaba al final del comando. Como van DESPUES de los flags,
run_test.sh los clasificaba como flags y los reenviaba a Python, que moria
con "unrecognized arguments: 11 70". Las 63.021 evaluaciones no empezaron
nunca.

Uso:
    pytest tests/test_prueba_finde.py -v
"""
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_DIR / "experimentos" / "prueba_finde.py"

#: Flags que prueba_finde reenvia, con su valor. Lo que no este aca y no sea
#: un posicional del principio no tiene por que aparecer en el comando.
FLAGS_CON_VALOR = {"--scenarios", "--scene-index", "--run-id",
                   "--base-id", "--h-column"}


@pytest.fixture(scope="module")
def comandos():
    """Los comandos de una tanda en seco, uno por linea que empieza con bash."""
    r = subprocess.run([sys.executable, str(SCRIPT), "--dry-run"],
                       capture_output=True, text=True, cwd=PROJECT_DIR)
    assert r.returncode == 0, r.stderr
    cmds = [l.strip().split() for l in r.stdout.splitlines() if l.strip().startswith("bash")]
    assert cmds, f"--dry-run no imprimio ningun comando:\n{r.stdout}"
    return cmds


def test_no_hay_argumentos_sueltos_despues_de_los_flags(comandos):
    """El bug: un valor suelto al final del comando. Los posicionales van
    ANTES del primer flag; una vez que empiezan los flags, cada token que no
    sea un flag tiene que ser el valor del flag anterior."""
    for cmd in comandos:
        # cmd = [bash, run_test.sh, metodo, pos..., --flag, valor, ...]
        i = next((j for j, t in enumerate(cmd) if t.startswith("--")), len(cmd))
        resto = cmd[i:]
        while resto:
            flag = resto.pop(0)
            assert flag.startswith("--"), (
                f"argumento suelto {flag!r} en: {' '.join(cmd)}")
            assert flag in FLAGS_CON_VALOR, f"flag inesperado {flag!r} en: {' '.join(cmd)}"
            assert resto and not resto[0].startswith("--"), (
                f"{flag} sin valor en: {' '.join(cmd)}")
            resto.pop(0)


def test_todos_los_tokens_son_texto(comandos):
    """subprocess exige str en cada elemento, y un int suelto no falla al
    armar la lista: falla al hacer fork, ya con el log abierto."""
    for cmd in comandos:
        for t in cmd:
            assert isinstance(t, str) and t != ""


def test_la_enumeracion_pide_el_espacio_entero(comandos):
    """Fase 1: gridsearch con 3003 puntos y 11 niveles, o sea las 3003
    secuencias validas sobre los 11 IDs. Si el k baja, deja de ser el optimo
    exacto y toda la tanda pierde su referencia absoluta.

    Van como POSICIONALES (run_test.sh los traduce a --trials y --levels), y
    por eso se leen por posicion: [bash, run_test.sh, metodo, pos...].""" 
    enum = [c for c in comandos if "gridsearch" in c]
    assert enum, "la fase 1 no armo ningun comando de gridsearch"
    for cmd in enum:
        assert (cmd[3], cmd[4]) == ("3003", "11"), f"{cmd[3:5]} en: {' '.join(cmd)}"
        assert cmd[cmd.index("--scenarios") + 1] == "1"
        assert cmd[cmd.index("--run-id") + 1].startswith("enum_sc")


def test_la_comparacion_usa_los_dos_metodos_con_la_misma_semilla(comandos):
    """Fase 2: TPE y Random tienen que recibir el MISMO escenario, la misma
    semilla y el mismo presupuesto. Si no, la comparacion no es pareja."""
    busq = [c for c in comandos if c[-1].startswith("fds_sc")]
    assert busq, "la fase 2 no armo ningun comando"

    por_run_id = {}
    for cmd in busq:
        por_run_id.setdefault(cmd[cmd.index("--run-id") + 1], []).append(cmd)

    for run_id, cmds in por_run_id.items():
        metodos = {c[2] for c in cmds}
        assert metodos == {"tpe_directo", "random_directo"}, f"{run_id}: {metodos}"
        # Mismo presupuesto, misma semilla, mismo escenario.
        assert len({(c[3], c[4], c[c.index("--scene-index") + 1]) for c in cmds}) == 1, \
            f"{run_id}: TPE y Random no reciben lo mismo"
        # El run_id codifica escenario y semilla, y tienen que coincidir.
        esc, sem = run_id.removeprefix("fds_sc").split("_s")
        for c in cmds:
            assert c[c.index("--scene-index") + 1] == esc
            assert c[4] == sem


def test_cada_run_id_es_unico_por_escenario_y_semilla(comandos):
    """Dos corridas con el mismo run_id se pisarian el CSV: los resultados
    se abren en modo "w". Ya paso una vez con los de la semilla 67."""
    ids = [c[c.index("--run-id") + 1] for c in comandos]
    enum = [i for i in ids if i.startswith("enum_sc")]
    assert len(enum) == len(set(enum))
