#!/usr/bin/env python3
"""Presentacion en consola del avance de un optimizador.

Separa dos salidas con proposito distinto, porque no pueden convivir en el
mismo flujo:

  - stderr: la vista animada (cabecera, barra de avance, skeleton mientras
    mineplan corre). Solo si stderr es un terminal.
  - stdout: una linea limpia por corrida, sin codigos de color, que es lo
    que queda en logs/<id>/<metodo>.log.

run_all manda stdout al log y deja stderr en el terminal, asi que se ve la
animacion en vivo y el log queda legible. Si se redirige todo (o se corre
sin terminal), la animacion se apaga sola y solo quedan las lineas limpias.
Cuando ambos son el terminal, se omiten las lineas limpias para no
duplicar la informacion en pantalla.
"""
import os
import shutil
import sys
import threading
import time

AZUL = "\033[38;5;33m"
VERDE = "\033[38;5;28m"
AMBAR = "\033[38;5;178m"
GRIS = "\033[38;5;245m"
ROJO = "\033[38;5;160m"
NEGRITA = "\033[1m"
RESET = "\033[0m"

#: Fotogramas del skeleton: una banda que se desplaza mientras se espera.
SKELETON = ["▓▓▒▒░░░░", "░▓▓▒▒░░░", "░░▓▓▒▒░░", "░░░▓▓▒▒░",
            "░░░░▓▓▒▒", "▒░░░░▓▓▒", "▒▒░░░░▓▓", "▓▒▒░░░░▓"]
INTERVALO = 0.12  # segundos entre fotogramas


def _formato_miles(valor, decimales=2) -> str:
    """Formato espanol: punto de miles, coma decimal."""
    texto = f"{float(valor):,.{decimales}f}"
    return texto.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def _duracion(segundos: float) -> str:
    if segundos < 90:
        return f"{segundos:.0f} s"
    if segundos < 5400:
        return f"{segundos/60:.0f} min"
    return f"{segundos/3600:.1f} h".replace(".", ",")


class ConsolaOptimizador:
    """Vista del avance de UN optimizador. `animar` se decide sola segun si
    stderr es un terminal; se puede forzar para las pruebas."""

    def __init__(self, nombre: str, total: int, detalle: str = "", animar: "bool | None" = None):
        self.nombre = nombre
        self.total = total
        self.detalle = detalle
        self.animar = sys.stderr.isatty() if animar is None else animar
        # Si la animacion ya ocupa el terminal y stdout tambien es ese
        # terminal, las lineas limpias duplicarian todo en pantalla.
        self.lineas_limpias = not (self.animar and sys.stdout.isatty())

        self._inicio = time.monotonic()
        self._hechas = 0
        self._mejor_npv = None
        self._mejor_secuencia = None
        self._mejor_corrida = None
        self._historial: "list[str]" = []
        self._parar = threading.Event()
        self._hilo: "threading.Thread | None" = None
        self._lineas_pintadas = 0
        self._actual = ""

    # -- utilidades de terminal -------------------------------------------

    @property
    def _ancho(self) -> int:
        return min(shutil.get_terminal_size((100, 24)).columns, 100)

    def _escribir(self, texto: str) -> None:
        sys.stderr.write(texto)
        sys.stderr.flush()

    def _borrar_vista(self) -> None:
        if self._lineas_pintadas:
            self._escribir(f"\033[{self._lineas_pintadas}A\033[J")
            self._lineas_pintadas = 0

    # -- composicion de la vista ------------------------------------------

    def _restante(self) -> str:
        """Estimacion con las corridas ya hechas: se afina sola."""
        if self._hechas == 0:
            return "?"
        por_corrida = (time.monotonic() - self._inicio) / self._hechas
        return _duracion(por_corrida * max(0, self.total - self._hechas))

    def _vista(self, fase: int) -> str:
        ancho = self._ancho
        pct = self._hechas / self.total if self.total else 0
        barra_n = max(10, min(30, ancho - 48))
        barra = "█" * int(barra_n * pct) + "░" * (barra_n - int(barra_n * pct))

        lineas = [
            f"{AZUL}{'━' * ancho}{RESET}",
            f"  {NEGRITA}{AZUL}{self.nombre.upper()}{RESET}  {GRIS}{self.detalle}{RESET}",
            f"  {AZUL}{barra}{RESET}  {NEGRITA}{self._hechas}/{self.total}{RESET}"
            f"  {GRIS}({pct*100:.0f}%)  transcurrido {_duracion(time.monotonic()-self._inicio)}"
            f"  resta ~{self._restante()}{RESET}",
            f"{AZUL}{'━' * ancho}{RESET}",
        ]
        if self._mejor_npv is not None:
            lineas.append(
                f"  {GRIS}mejor hasta ahora{RESET}  {NEGRITA}{VERDE}"
                f"{_formato_miles(self._mejor_npv)}{RESET}  "
                f"{GRIS}{';'.join(self._mejor_secuencia)}  (corrida {self._mejor_corrida}){RESET}"
            )
        lineas.append("")
        lineas.extend(self._historial[-6:])
        if self._actual:
            lineas.append(f"  {GRIS}[{self._hechas + 1:>2}]{RESET} {self._actual:<26} "
                          f"  {AMBAR}{SKELETON[fase % len(SKELETON)]}{RESET} "
                          f"{GRIS}evaluando…{RESET}")
        return "\n".join(lineas) + "\n"

    def _pintar(self, fase: int) -> None:
        self._borrar_vista()
        vista = self._vista(fase)
        self._escribir(vista)
        self._lineas_pintadas = vista.count("\n")

    # -- ciclo de vida -----------------------------------------------------

    def iniciar(self) -> None:
        if self.animar:
            self._pintar(0)

    def comenzar_corrida(self, secuencia) -> None:
        """Hay una evaluacion en curso: arranca el skeleton."""
        self._actual = ";".join(secuencia)
        if not self.animar:
            return
        self._parar.clear()

        def bucle():
            fase = 0
            while not self._parar.is_set():
                self._pintar(fase)
                fase += 1
                self._parar.wait(INTERVALO)

        self._hilo = threading.Thread(target=bucle, daemon=True)
        self._hilo.start()

    def terminar_corrida(self, secuencia, npv, segundos: float, es_mejor: bool) -> None:
        """Llego el NPV: detiene el skeleton y lo reemplaza por el valor."""
        self._parar.set()
        if self._hilo is not None:
            self._hilo.join(timeout=1)
            self._hilo = None

        self._hechas += 1
        self._actual = ""
        if es_mejor:
            self._mejor_npv = npv
            self._mejor_secuencia = tuple(secuencia)
            self._mejor_corrida = self._hechas

        marca = f"{VERDE}▲{RESET}" if es_mejor else " "
        color = VERDE if es_mejor else ""
        self._historial.append(
            f"  {GRIS}[{self._hechas:>2}]{RESET} {';'.join(secuencia):<26} {marca} "
            f"{NEGRITA}{color}{_formato_miles(npv):>16}{RESET} {GRIS}{_duracion(segundos):>7}{RESET}"
        )
        if self.animar:
            self._pintar(0)
        if self.lineas_limpias:
            nuevo = "  <- nuevo mejor" if es_mejor else ""
            print(f"[{self._hechas}/{self.total}] {';'.join(secuencia)}  "
                  f"NPV={_formato_miles(npv)}  {_duracion(segundos)}{nuevo}", flush=True)

    def fallo_corrida(self, secuencia, error: str) -> None:
        """Una evaluacion no pudo completarse; la busqueda sigue."""
        self._parar.set()
        if self._hilo is not None:
            self._hilo.join(timeout=1)
            self._hilo = None
        self._actual = ""
        self._historial.append(
            f"  {GRIS}[--]{RESET} {';'.join(secuencia):<26} {ROJO}✗ {error[:40]}{RESET}"
        )
        if self.animar:
            self._pintar(0)
        if self.lineas_limpias:
            print(f"[fallo] {';'.join(secuencia)}: {error}", flush=True)

    def cerrar(self, interrumpido: str = "") -> None:
        """Deja la vista final fija en pantalla (sin borrarla)."""
        self._parar.set()
        if self._hilo is not None:
            self._hilo.join(timeout=1)
        if self.animar:
            self._pintar(0)
            self._lineas_pintadas = 0  # no borrar: queda como resumen
        if interrumpido:
            self._escribir(f"  {ROJO}interrumpido: {interrumpido}{RESET}\n")
