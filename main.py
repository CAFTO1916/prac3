"""
Practica 3 - Laboratorio de procesamiento multirresolucion de video.

Interfaz grafica (PyQt5 + pyqtgraph) con la misma estructura que la Practica 1:
    Columna 1: Fuente de video (sintetico o MP4) y reproduccion
    Columna 2: Lienzo (cuadro original / luminancia + un modo por bloque del curso)
    Columna 3: Inspector de datos (tabla + monitoreo)

El nucleo de procesamiento esta en utils.py (el mismo que usa practica3.ipynb).
"""
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
import pywt
import pyqtgraph as pg
from scipy import signal
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (QApplication, QButtonGroup, QComboBox, QDoubleSpinBox, QFileDialog,
                             QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLCDNumber,
                             QMainWindow, QMessageBox, QPushButton, QSlider, QSpinBox,
                             QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

import utils as U

RUTA_SINTETICO = os.path.join("video", "entrada.mp4")
AZUL, VERDE, NARANJA, MORADO, ROSA = "#89B4FA", "#A6E3A1", "#FAB387", "#CBA6F7", "#F38BA8"

ESTILO = """
    QMainWindow, QWidget { background-color: #1E1E2E; color: #CDD6F4; }
    QGroupBox { border: 1px solid #45475A; border-radius: 5px; margin-top: 10px; color: #89B4FA; font-weight: bold; }
    QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }
    QPushButton { background-color: #313244; color: #CDD6F4; border: 2px solid #45475A; border-radius: 5px; padding: 7px; }
    QPushButton:hover { border: 2px solid #89B4FA; background-color: #45475A; }
    QPushButton:checked { background-color: #89B4FA; color: #1E1E2E; font-weight: bold; border: 2px solid #89B4FA; }
    QPushButton:disabled { color: #6C7086; }
    QLabel { color: #CDD6F4; }
    QTableWidget { background-color: #181825; color: #CDD6F4; gridline-color: #313244; border: 1px solid #45475A; }
    QHeaderView::section { background-color: #313244; color: #CDD6F4; }
    QLCDNumber { color: #A6E3A1; border: 1px solid #45475A; background-color: #181825; }
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background-color: #313244; color: white; border: 1px solid #45475A; padding: 3px; }
    QComboBox QAbstractItemView { background-color: #313244; color: white; selection-background-color: #45475A; }
    QSlider::groove:horizontal { height: 6px; background: #313244; border-radius: 3px; }
    QSlider::handle:horizontal { background: #89B4FA; width: 14px; margin: -5px 0; border-radius: 7px; }
"""

pg.setConfigOption("background", "#181825")
pg.setConfigOption("foreground", "#A6ADC8")
pg.setConfigOptions(antialias=True, imageAxisOrder="row-major")


def niveles_auto(arr, bajo=1.0, alto=99.5):
    """Niveles de contraste robustos (percentiles) para mostrar una imagen."""
    lo, hi = np.percentile(arr, [bajo, alto])
    return (float(lo), float(hi if hi > lo else lo + 1e-6))


# ======================================================================
#                 WIDGET AUXILIAR: imagen dentro de un PlotWidget
# ======================================================================
class VistaImagen(pg.PlotWidget):
    def __init__(self, titulo, cmap=None, ejes=False):
        super().__init__(title=titulo)
        self.img = pg.ImageItem()
        self.addItem(self.img)
        self.invertY(True)
        self.setAspectLocked(True)
        self.setMenuEnabled(False)
        if not ejes:
            self.hideAxis("left")
            self.hideAxis("bottom")
        if cmap:
            self.img.setLookupTable(pg.colormap.get(cmap).getLookupTable(nPts=256))
        self._forma = None

    def mostrar(self, arr, niveles=None):
        arr = np.asarray(arr)
        if niveles is None:
            niveles = (0, 255) if arr.dtype == np.uint8 else niveles_auto(arr)
        self.img.setImage(arr, levels=niveles, autoLevels=False)
        if arr.shape[:2] != self._forma:  # ajustar la vista si cambio el tamano
            self._forma = arr.shape[:2]
            self.autoRange(padding=0)

    def limpiar(self):
        self.img.clear()
        self._forma = None


def plot_simple(titulo, xlab="", ylab=""):
    p = pg.PlotWidget(title=titulo)
    p.showGrid(x=True, y=True, alpha=0.25)
    p.getAxis("bottom").enableAutoSIPrefix(False)
    p.getAxis("left").enableAutoSIPrefix(False)
    if xlab:
        p.setLabel("bottom", xlab)
    if ylab:
        p.setLabel("left", ylab)
    return p


# ======================================================================
#                     DISENO y ESTRUCTURA de la INTERFAZ
# ======================================================================
class InterfazVideo(QMainWindow):
    MODOS = ["1. Luminancia Y", "2. FFT 2D", "3. Transformada Z", "4. Filtros FIR", "5. Wavelets"]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Práctica 3 - Procesamiento Multirresolución de Video")
        self.setGeometry(60, 40, 1500, 900)
        self.setStyleSheet(ESTILO)

        # ---------------- Estado ----------------
        self.ruta_archivo = None
        self.cuadros = None          # lista de cuadros BGR (archivo / sintetico)
        self.k = 0                   # indice del cuadro actual
        self.k_total = 0             # cuadros procesados (eje temporal)
        self.fps = 30.0
        self.bgr = None
        self.Y = None                # x[:, :, k] (float32)
        self.y_fondo = None          # estado del filtro recursivo y[k-1]
        self.pixel = None            # (n, m) del pixel analizado en el tiempo
        self.hist_x = deque(maxlen=300)
        self.hist_y = deque(maxlen=300)
        self.t_ultimo = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.avanzar_cuadro)

        self.kernels = dict(U.kernels_fir())
        self.kernels["|Sobel| (magnitud)"] = None
        h1 = signal.firwin(21, 0.25, window="hamming")
        self.kernels["Pasa-bajas ventana Hamming 21x21"] = np.outer(h1, h1).astype(np.float32)

        central = QWidget()
        self.setCentralWidget(central)
        layout_principal = QHBoxLayout(central)
        layout_principal.addLayout(self.crear_columna_fuente(), 2)
        layout_principal.addLayout(self.crear_columna_lienzo(), 8)
        layout_principal.addLayout(self.crear_columna_inspector(), 3)

        self.actualizar_controles_fuente()
        self.actualizar_sistema_z()
        self.actualizar_kernel()
        self.cambiar_modo(0)

    # ------------------------------------------------------------------
    # COLUMNA 1: FUENTE DE VIDEO
    # ------------------------------------------------------------------
    def crear_columna_fuente(self):
        col = QVBoxLayout()
        col.setContentsMargins(6, 6, 6, 6)

        grupo = QGroupBox("Fuente de Video")
        self.form_fuente = QFormLayout()
        self.combo_fuente = QComboBox()
        self.combo_fuente.addItems(["Video sintético", "Archivo MP4"])
        self.combo_fuente.currentIndexChanged.connect(self.actualizar_controles_fuente)
        self.form_fuente.addRow("Entrada:", self.combo_fuente)

        self.btn_subir = QPushButton("Subir archivo de video")
        self.btn_subir.clicked.connect(self.abrir_dialogo_archivo)
        self.lbl_archivo = QLabel("Ningún archivo seleccionado")
        self.lbl_archivo.setStyleSheet("color: #A6ADC8; font-size: 10px;")
        self.lbl_archivo.setWordWrap(True)
        self.form_fuente.addRow(self.btn_subir)
        self.form_fuente.addRow(self.lbl_archivo)

        self.lbl_max = QLabel("Máx. cuadros:")
        self.spin_max = QSpinBox()
        self.spin_max.setRange(10, 2000)
        self.spin_max.setValue(300)
        self.form_fuente.addRow(self.lbl_max, self.spin_max)

        self.spin_ancho = QSpinBox()
        self.spin_ancho.setRange(160, 960)
        self.spin_ancho.setSingleStep(32)
        self.spin_ancho.setValue(320)
        self.form_fuente.addRow("Ancho (px):", self.spin_ancho)
        grupo.setLayout(self.form_fuente)

        grupo_rep = QGroupBox("Reproducción")
        lay_rep = QVBoxLayout()
        self.lbl_cuadro = QLabel("Cuadro k = –")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.sliderMoved.connect(self.buscar_cuadro)
        fila = QHBoxLayout()
        self.btn_play = QPushButton("⏸ Pausar")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self.alternar_reproduccion)
        self.btn_paso = QPushButton("Paso ▶|")
        self.btn_paso.setEnabled(False)
        self.btn_paso.clicked.connect(self.avanzar_cuadro)
        fila.addWidget(self.btn_play)
        fila.addWidget(self.btn_paso)
        lay_rep.addWidget(self.lbl_cuadro)
        lay_rep.addWidget(self.slider)
        lay_rep.addLayout(fila)
        grupo_rep.setLayout(lay_rep)

        grupo_pix = QGroupBox("Píxel analizado (eje temporal)")
        lay_pix = QVBoxLayout()
        self.lbl_pixel = QLabel("Haz clic sobre la imagen Y\npara elegir el píxel x[n, m, :]")
        self.lbl_pixel.setStyleSheet("color: #A6ADC8;")
        lay_pix.addWidget(self.lbl_pixel)
        grupo_pix.setLayout(lay_pix)

        self.btn_iniciar = QPushButton("Iniciar Análisis")
        self.btn_iniciar.setStyleSheet("background-color: #A6E3A1; color: #1E1E2E; font-weight: bold;")
        self.btn_iniciar.clicked.connect(self.iniciar_fuente)
        self.btn_limpiar = QPushButton("Detener / Limpiar")
        self.btn_limpiar.clicked.connect(self.limpiar_interfaz)
        self.btn_captura = QPushButton("Guardar captura (PNG)")
        self.btn_captura.clicked.connect(self.guardar_captura)
        self.btn_exportar = QPushButton("Exportar video 4 paneles")
        self.btn_exportar.clicked.connect(self.exportar_video)

        col.addWidget(grupo)
        col.addWidget(grupo_rep)
        col.addWidget(grupo_pix)
        col.addStretch()
        for b in (self.btn_iniciar, self.btn_limpiar, self.btn_captura, self.btn_exportar):
            col.addWidget(b)
        return col

    # ------------------------------------------------------------------
    # COLUMNA 2: LIENZO
    # ------------------------------------------------------------------
    def crear_columna_lienzo(self):
        col = QVBoxLayout()

        fila_sup = QHBoxLayout()
        self.vista_color = VistaImagen("Cuadro original (color)")
        self.vista_y = VistaImagen("Luminancia Y = x[n, m, k]  (clic = elegir píxel)")
        self.marcador = pg.ScatterPlotItem(size=12, pen=pg.mkPen(ROSA, width=2), brush=None, symbol="+")
        self.vista_y.addItem(self.marcador)
        self.vista_y.scene().sigMouseClicked.connect(self.click_en_imagen)
        fila_sup.addWidget(self.vista_color)
        fila_sup.addWidget(self.vista_y)

        fila_modos = QHBoxLayout()
        self.grupo_modos = QButtonGroup(self)
        for i, nombre in enumerate(self.MODOS):
            b = QPushButton(nombre)
            b.setCheckable(True)
            self.grupo_modos.addButton(b, i)
            fila_modos.addWidget(b)
        self.grupo_modos.buttonClicked[int].connect(self.cambiar_modo)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.crear_pagina_luminancia())
        self.stack.addWidget(self.crear_pagina_fft())
        self.stack.addWidget(self.crear_pagina_z())
        self.stack.addWidget(self.crear_pagina_fir())
        self.stack.addWidget(self.crear_pagina_wavelet())

        col.addLayout(fila_sup, 4)
        col.addLayout(fila_modos)
        col.addWidget(self.stack, 6)
        return col

    def crear_pagina_luminancia(self):
        w = QWidget()
        g = QGridLayout(w)
        self.v1_y = VistaImagen("Y (luminancia)")
        self.v1_cb = VistaImagen("Cb (diferencia al azul)")
        self.v1_cr = VistaImagen("Cr (diferencia al rojo)")
        self.p1_hist = plot_simple("Histograma de Y", "nivel de gris", "píxeles")
        g.addWidget(self.v1_y, 0, 0)
        g.addWidget(self.v1_cb, 0, 1)
        g.addWidget(self.v1_cr, 0, 2)
        g.addWidget(self.p1_hist, 0, 3)
        return w

    def crear_pagina_fft(self):
        w = QWidget()
        g = QGridLayout(w)
        self.v2_mag = VistaImagen("|X(u,v)| en dB  (fftshift)", cmap="magma")
        self.v2_fase = VistaImagen("Fase ∠X(u,v)  (fftshift)", cmap="CET-C2")
        self.p2_perfil = plot_simple("Perfiles centrales del espectro", "frecuencia (ciclos/píxel)", "|X| (dB)")
        self.p2_perfil.addLegend()
        self.c2_h = self.p2_perfil.plot(pen=AZUL, name="eje horizontal")
        self.c2_v = self.p2_perfil.plot(pen=NARANJA, name="eje vertical")
        g.addWidget(self.v2_mag, 0, 0)
        g.addWidget(self.v2_fase, 0, 1)
        g.addWidget(self.p2_perfil, 0, 2)
        return w

    def crear_pagina_z(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        controles = QHBoxLayout()
        controles.addWidget(QLabel("α (polo):"))
        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.50, 0.999)
        self.spin_alpha.setDecimals(3)
        self.spin_alpha.setSingleStep(0.01)
        self.spin_alpha.setValue(0.95)
        self.spin_alpha.valueChanged.connect(self.actualizar_sistema_z)
        controles.addWidget(self.spin_alpha)
        controles.addWidget(QLabel("   Umbral |x − y|:"))
        self.spin_umbral = QSpinBox()
        self.spin_umbral.setRange(1, 150)
        self.spin_umbral.setValue(25)
        self.spin_umbral.valueChanged.connect(self.refrescar)
        controles.addWidget(self.spin_umbral)
        btn_reset = QPushButton("Reiniciar fondo")
        btn_reset.clicked.connect(self.reiniciar_fondo)
        controles.addWidget(btn_reset)
        lbl = QLabel("   y[k] = α·y[k−1] + (1−α)·x[k]      H(z) = (1−α) / (1 − α z⁻¹)")
        lbl.setStyleSheet(f"color: {VERDE}; font-weight: bold;")
        controles.addWidget(lbl)
        controles.addStretch()

        g = QGridLayout()
        self.v3_fondo = VistaImagen("Fondo adaptativo y[n, m, k]")
        self.v3_masc = VistaImagen("Máscara de movimiento |x − y| > T")
        self.p3_pixel = plot_simple("Señal temporal del píxel", "k (cuadros)", "Y")
        self.p3_pixel.addLegend()
        self.c3_x = self.p3_pixel.plot(pen=pg.mkPen("#7F849C"), name="x[k]")
        self.c3_y = self.p3_pixel.plot(pen=pg.mkPen(VERDE, width=2), name="y[k] fondo")

        self.p3_pz = plot_simple("Diagrama de polos y ceros", "Re{z}", "Im{z}")
        self.p3_pz.setAspectLocked(True)
        t = np.linspace(0, 2 * np.pi, 300)
        self.p3_pz.plot(np.cos(t), np.sin(t), pen=pg.mkPen("#A6ADC8", style=Qt.DashLine))
        self.p3_pz.addItem(pg.InfiniteLine(0, angle=0, pen="#45475A"))
        self.p3_pz.addItem(pg.InfiniteLine(0, angle=90, pen="#45475A"))
        self.s3_cero = pg.ScatterPlotItem(size=14, symbol="o", pen=pg.mkPen(AZUL, width=2), brush=None)
        self.s3_polo = pg.ScatterPlotItem(size=14, symbol="x", pen=pg.mkPen(ROSA, width=2), brush=ROSA)
        self.c3_roc = self.p3_pz.plot(pen=pg.mkPen(NARANJA, width=1, style=Qt.DotLine))
        self.p3_pz.addItem(self.s3_cero)
        self.p3_pz.addItem(self.s3_polo)
        self.p3_pz.setXRange(-1.3, 1.3)
        self.p3_pz.setYRange(-1.3, 1.3)

        self.p3_freq = plot_simple("|H(e^jω)| (dB)", "frecuencia temporal (Hz)", "dB")
        self.c3_freq = self.p3_freq.plot(pen=pg.mkPen(MORADO, width=2))
        self.l3_fc = pg.InfiniteLine(angle=90, pen=pg.mkPen(NARANJA, style=Qt.DashLine))
        self.p3_freq.addItem(self.l3_fc)

        self.p3_h = plot_simple("Respuesta al impulso h[k]", "k", "h[k]")
        self.b3_h = pg.BarGraphItem(x=[0], height=[0], width=0.6, brush=AZUL)
        self.p3_h.addItem(self.b3_h)

        g.addWidget(self.v3_fondo, 0, 0)
        g.addWidget(self.v3_masc, 0, 1)
        g.addWidget(self.p3_pixel, 0, 2)
        g.addWidget(self.p3_pz, 1, 0)
        g.addWidget(self.p3_freq, 1, 1)
        g.addWidget(self.p3_h, 1, 2)
        lay.addLayout(controles)
        lay.addLayout(g)
        return w

    def crear_pagina_fir(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        controles = QHBoxLayout()
        controles.addWidget(QLabel("Kernel h[n, m]:"))
        self.combo_kernel = QComboBox()
        self.combo_kernel.addItems(list(self.kernels.keys()))
        self.combo_kernel.currentIndexChanged.connect(self.actualizar_kernel)
        controles.addWidget(self.combo_kernel)
        controles.addStretch()
        g = QGridLayout()
        self.v4_filtrada = VistaImagen("Salida y = x * h")
        self.v4_H = VistaImagen("|H(ω1, ω2)|   (ejes ω/π de −1 a 1)", cmap="viridis")
        self.p4_cortes = plot_simple("Cortes de |H(ω1, ω2)|", "ω/π", "|H|")
        self.p4_cortes.addLegend(offset=(-5, 5))
        self.c4_h = self.p4_cortes.plot(pen=pg.mkPen(AZUL, width=2), name="ω1 = 0")
        self.c4_v = self.p4_cortes.plot(pen=pg.mkPen(NARANJA, width=2, style=Qt.DashLine), name="ω2 = 0")
        g.addWidget(self.v4_filtrada, 0, 0)
        g.addWidget(self.v4_H, 0, 1)
        g.addWidget(self.p4_cortes, 0, 2)
        lay.addLayout(controles)
        lay.addLayout(g)
        return w

    def crear_pagina_wavelet(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        controles = QHBoxLayout()
        controles.addWidget(QLabel("Wavelet:"))
        self.combo_wav = QComboBox()
        self.combo_wav.addItems(["haar", "db2", "db4", "sym4", "coif1", "bior2.2"])
        self.combo_wav.currentIndexChanged.connect(self.refrescar)
        controles.addWidget(self.combo_wav)
        controles.addWidget(QLabel("   Niveles:"))
        self.spin_niv = QSpinBox()
        self.spin_niv.setRange(1, 5)
        self.spin_niv.setValue(3)
        self.spin_niv.valueChanged.connect(self.refrescar)
        controles.addWidget(self.spin_niv)
        controles.addStretch()

        g = QGridLayout()
        self.v5_mosaico = VistaImagen("Descomposición multinivel (LL arriba-izquierda)")
        self.v5_ll = VistaImagen("LL (aproximación)")
        self.v5_lh = VistaImagen("LH1 (detalle horizontal)")
        self.v5_hl = VistaImagen("HL1 (detalle vertical)")
        self.v5_hh = VistaImagen("HH1 (detalle diagonal)")
        self.p5_energia = plot_simple("Energía detalles (%)", "", "%")
        self.b5_energia = pg.BarGraphItem(x=[0], height=[0], width=0.7, brush=MORADO)
        self.p5_energia.addItem(self.b5_energia)
        g.addWidget(self.v5_ll, 0, 0)
        g.addWidget(self.v5_lh, 0, 1)
        g.addWidget(self.v5_hl, 1, 0)
        g.addWidget(self.v5_hh, 1, 1)
        fila = QHBoxLayout()
        fila.addWidget(self.v5_mosaico, 4)
        fila.addLayout(g, 4)
        fila.addWidget(self.p5_energia, 3)
        lay.addLayout(controles)
        lay.addLayout(fila)
        return w

    # ------------------------------------------------------------------
    # COLUMNA 3: INSPECTOR DE DATOS
    # ------------------------------------------------------------------
    def crear_columna_inspector(self):
        col = QVBoxLayout()
        self.lbl_inspector = QLabel("Inspector de Datos")
        self.lbl_inspector.setFont(QFont("Arial", 12, QFont.Bold))
        self.tabla = QTableWidget(0, 2)
        self.tabla.setHorizontalHeaderLabels(["Parámetro", "Valor"])
        self.tabla.horizontalHeader().setStretchLastSection(True)
        self.tabla.verticalHeader().setVisible(False)
        self.tabla.setColumnWidth(0, 170)

        grupo = QGroupBox("Monitoreo en Vivo")
        lay = QVBoxLayout()
        lay.addWidget(QLabel("Tiempo de procesamiento (ms):"))
        self.lcd_ms = QLCDNumber()
        self.lcd_ms.setSegmentStyle(QLCDNumber.Flat)
        self.lcd_ms.setDigitCount(6)
        self.lcd_ms.setMinimumHeight(40)
        lay.addWidget(self.lcd_ms)
        lay.addWidget(QLabel("Cuadros por segundo (real):"))
        self.lcd_fps = QLCDNumber()
        self.lcd_fps.setSegmentStyle(QLCDNumber.Flat)
        self.lcd_fps.setDigitCount(6)
        self.lcd_fps.setMinimumHeight(40)
        lay.addWidget(self.lcd_fps)
        grupo.setLayout(lay)

        col.addWidget(self.lbl_inspector)
        col.addWidget(self.tabla, 1)
        col.addWidget(grupo)
        return col

    def llenar_tabla(self, filas):
        self.tabla.setRowCount(len(filas))
        for i, (p, v) in enumerate(filas):
            a, b = QTableWidgetItem(str(p)), QTableWidgetItem(str(v))
            b.setTextAlignment(Qt.AlignCenter)
            self.tabla.setItem(i, 0, a)
            self.tabla.setItem(i, 1, b)
        self.tabla.resizeRowsToContents()

    # ==================================================================
    #                 LOGICA CONDICIONAL DE LA INTERFAZ
    # ==================================================================
    def actualizar_controles_fuente(self):
        sel = self.combo_fuente.currentText()
        archivo = sel == "Archivo MP4"
        self.btn_subir.setVisible(archivo)
        self.lbl_archivo.setVisible(archivo)

    def abrir_dialogo_archivo(self):
        archivo, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar video", "", "Videos (*.mp4 *.avi *.mov *.mkv);;Todos los archivos (*)")
        if archivo:
            self.ruta_archivo = archivo
            self.lbl_archivo.setText("Archivo: " + os.path.basename(archivo))

    def cambiar_modo(self, i):
        self.grupo_modos.button(i).setChecked(True)
        self.stack.setCurrentIndex(i)
        self.lbl_inspector.setText(f"Inspector de Datos – {self.MODOS[i]}")
        if i == 2:
            self.actualizar_sistema_z()
        elif i == 3:
            self.actualizar_kernel()
        else:
            self.refrescar()

    def click_en_imagen(self, ev):
        if self.Y is None:
            return
        vb = self.vista_y.getPlotItem().vb
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        p = vb.mapSceneToView(ev.scenePos())
        n, m = int(p.y()), int(p.x())
        if 0 <= n < self.Y.shape[0] and 0 <= m < self.Y.shape[1]:
            self.fijar_pixel(n, m)
            self.refrescar()

    def fijar_pixel(self, n, m):
        self.pixel = (n, m)
        self.hist_x.clear()
        self.hist_y.clear()
        self.marcador.setData([m + 0.5], [n + 0.5])
        self.lbl_pixel.setText(f"Píxel seleccionado: n = {n}, m = {m}\n(se grafica en el modo 3)")

    # ==================================================================
    #                        ADQUISICION DE VIDEO
    # ==================================================================
    def iniciar_fuente(self):
        self.detener()
        sel = self.combo_fuente.currentText()
        ancho = self.spin_ancho.value()
        try:
            if sel == "Video sintético":
                if not os.path.exists(RUTA_SINTETICO):
                    U.generar_video_sintetico(RUTA_SINTETICO)
                ruta = RUTA_SINTETICO
            else:
                if not self.ruta_archivo:
                    raise RuntimeError("Primero selecciona un archivo de video.")
                ruta = self.ruta_archivo
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.cuadros, _, self.fps = U.leer_video(ruta, self.spin_max.value(), ancho)
            finally:
                QApplication.restoreOverrideCursor()
            self.slider.setRange(0, len(self.cuadros) - 1)
            self.slider.setEnabled(True)
        except Exception as exc:
            QMessageBox.warning(self, "No se pudo iniciar la fuente", str(exc))
            return

        self.k, self.k_total = -1, 0
        self.y_fondo = None
        self.Y = None
        self.pixel = None
        self.marcador.setData([], [])
        self.btn_play.setEnabled(True)
        self.btn_paso.setEnabled(True)
        self.actualizar_sistema_z()          # el eje en Hz depende de los fps de la fuente
        self.avanzar_cuadro()
        if self.pixel is None and self.Y is not None:  # pixel por defecto: centro
            self.fijar_pixel(self.Y.shape[0] // 2, self.Y.shape[1] // 2)
        self.reproducir()

    def leer_siguiente(self):
        """Devuelve el siguiente cuadro BGR (al final del video vuelve al inicio)."""
        if self.cuadros:
            self.k = (self.k + 1) % len(self.cuadros)
            return self.cuadros[self.k]
        return None

    def avanzar_cuadro(self):
        c = self.leer_siguiente()
        if c is None:
            self.detener()
            return
        self.procesar_cuadro(c)
        ahora = time.perf_counter()
        if self.t_ultimo is not None and self.timer.isActive():
            self.lcd_fps.display(f"{1.0 / max(ahora - self.t_ultimo, 1e-6):.1f}")
        self.t_ultimo = ahora

    def buscar_cuadro(self, k):
        if self.cuadros:
            self.k = k - 1
            self.avanzar_cuadro()

    def reproducir(self):
        self.timer.start(max(1, int(1000 / self.fps)))
        self.btn_play.setText("⏸ Pausar")

    def alternar_reproduccion(self):
        if self.timer.isActive():
            self.timer.stop()
            self.btn_play.setText("▶ Reproducir")
            self.t_ultimo = None
        elif self.cuadros:
            self.reproducir()

    def detener(self):
        self.timer.stop()
        self.t_ultimo = None
        self.btn_play.setText("▶ Reproducir")

    def limpiar_interfaz(self):
        self.detener()
        self.cuadros, self.Y, self.bgr, self.y_fondo, self.pixel = None, None, None, None, None
        self.hist_x.clear()
        self.hist_y.clear()
        self.slider.setEnabled(False)
        self.btn_play.setEnabled(False)
        self.btn_paso.setEnabled(False)
        self.lbl_cuadro.setText("Cuadro k = –")
        self.lbl_pixel.setText("Haz clic sobre la imagen Y\npara elegir el píxel x[n, m, :]")
        self.marcador.setData([], [])
        for v in self.findChildren(VistaImagen):
            v.limpiar()
        for c in (self.c2_h, self.c2_v, self.c3_x, self.c3_y, self.c4_h, self.c4_v):
            c.clear()
        self.p1_hist.clear()
        self.b5_energia.setOpts(x=[0], height=[0])
        self.tabla.setRowCount(0)
        self.lcd_ms.display(0)
        self.lcd_fps.display(0)

    def closeEvent(self, event):
        self.detener()
        super().closeEvent(event)

    # ==================================================================
    #                    PROCESAMIENTO POR CUADRO
    # ==================================================================
    def procesar_cuadro(self, bgr):
        t0 = time.perf_counter()
        self.bgr = bgr
        self.Y = U.bgr_a_Y(bgr).astype(np.float32)

        # Bloque 3: el filtro recursivo corre siempre, en el eje temporal
        a = self.spin_alpha.value()
        if self.y_fondo is None or self.y_fondo.shape != self.Y.shape:
            self.y_fondo = self.Y.copy()
        else:
            self.y_fondo = a * self.y_fondo + (1 - a) * self.Y
        if self.pixel is not None:
            n, m = self.pixel
            self.hist_x.append(float(self.Y[n, m]))
            self.hist_y.append(float(self.y_fondo[n, m]))
        self.k_total += 1

        self.vista_color.mostrar(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self.vista_y.mostrar(self.Y, (0, 255))
        total = f" / {len(self.cuadros) - 1}" if self.cuadros else ""
        self.lbl_cuadro.setText(f"Cuadro k = {self.k}{total}")
        if self.cuadros and not self.slider.isSliderDown():
            self.slider.blockSignals(True)
            self.slider.setValue(self.k)
            self.slider.blockSignals(False)

        self.refrescar()
        self.lcd_ms.display(f"{1000 * (time.perf_counter() - t0):.1f}")

    def refrescar(self, *_):
        """Actualiza solo la pagina visible (para no gastar computo en las demas)."""
        if self.Y is None:
            return
        [self.modo_luminancia, self.modo_fft, self.modo_z, self.modo_fir, self.modo_wavelet][
            self.stack.currentIndex()]()

    # ----------------------------- Bloque 1 -----------------------------
    def modo_luminancia(self):
        ycrcb = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2YCrCb)
        self.v1_y.mostrar(ycrcb[..., 0])
        self.v1_cb.mostrar(ycrcb[..., 2])
        self.v1_cr.mostrar(ycrcb[..., 1])
        hist = np.bincount(ycrcb[..., 0].ravel(), minlength=256)
        self.p1_hist.clear()
        self.p1_hist.plot(np.arange(257), hist, stepMode="center", fillLevel=0, brush=(137, 180, 250, 120), pen=AZUL)
        B, G, R = [self.bgr[..., i].astype(np.float32) for i in range(3)]
        err = np.abs(ycrcb[..., 0] - (0.299 * R + 0.587 * G + 0.114 * B)).max()
        Y = self.Y
        self.llenar_tabla([
            ("Fórmula", "Y = 0.299R + 0.587G + 0.114B"),
            ("Resolución (M×N)", f"{Y.shape[1]} × {Y.shape[0]}"),
            ("Cuadro k", self.k),
            ("fps de la fuente", f"{self.fps:.1f}"),
            ("Media de Y", f"{Y.mean():.2f}"),
            ("Desv. estándar", f"{Y.std():.2f}"),
            ("Mín / Máx", f"{Y.min():.0f} / {Y.max():.0f}"),
            ("Error vs fórmula", f"{err:.3f}"),
        ])

    # ----------------------------- Bloque 2 -----------------------------
    def modo_fft(self):
        Y = self.Y
        X = np.fft.fftshift(np.fft.fft2(Y))
        mag = 20 * np.log10(np.abs(X) + 1.0)
        self.v2_mag.mostrar(mag, (float(mag.min()), float(mag.max())))
        self.v2_fase.mostrar(np.angle(X), (-np.pi, np.pi))
        F, C = Y.shape
        cf, cc = F // 2, C // 2
        self.c2_h.setData(np.arange(-cc, C - cc) / C, mag[cf, :])
        self.c2_v.setData(np.arange(-cf, F - cf) / F, mag[:, cc])

        E = np.abs(X) ** 2
        vv, uu = np.mgrid[-cf:F - cf, -cc:C - cc]
        r = np.sqrt((uu / C) ** 2 + (vv / F) ** 2)
        E_sin_dc = E.copy()
        E_sin_dc[cf, cc] = 0
        iv, iu = np.unravel_index(np.argmax(E_sin_dc), E.shape)
        self.llenar_tabla([
            ("Tamaño DFT", f"{F} × {C}"),
            ("|X(0,0)| (DC)", f"{np.abs(X[cf, cc]):.3e}"),
            ("DC / (N·M) = media", f"{np.abs(X[cf, cc]) / (F * C):.2f}"),
            ("Energía r ≤ 0.05", f"{100 * E[r <= 0.05].sum() / E.sum():.2f} %"),
            ("Energía r ≤ 0.10", f"{100 * E[r <= 0.10].sum() / E.sum():.2f} %"),
            ("Pico no-DC (u, v)", f"({(iv - cf) / F:+.3f}, {(iu - cc) / C:+.3f}) c/px"),
            ("Rango |X| (dB)", f"{mag.min():.1f} a {mag.max():.1f}"),
        ])

    # ----------------------------- Bloque 3 -----------------------------
    def actualizar_sistema_z(self, *_):
        """Recalcula H(z): polos/ceros, ROC, respuesta en frecuencia e impulso."""
        a = self.spin_alpha.value()
        self.s3_cero.setData([0], [0])
        self.s3_polo.setData([a], [0])
        t = np.linspace(0, 2 * np.pi, 200)
        self.c3_roc.setData(a * np.cos(t), a * np.sin(t))  # frontera de la ROC |z| = α
        w, H = signal.freqz([1 - a], [1, -a], worN=1024)
        f = w / (2 * np.pi) * self.fps
        self.c3_freq.setData(f, 20 * np.log10(np.abs(H)))
        self.wc = np.arccos(1 - (1 - a) ** 2 / (2 * a))
        self.l3_fc.setValue(self.wc / (2 * np.pi) * self.fps)
        K = int(min(200, max(30, 5 / (1 - a))))
        kk = np.arange(K)
        self.b3_h.setOpts(x=kk, height=(1 - a) * a ** kk, width=0.6)
        self.p3_h.setXRange(0, K)
        self.refrescar()

    def reiniciar_fondo(self):
        self.y_fondo = None if self.Y is None else self.Y.copy()
        self.hist_x.clear()
        self.hist_y.clear()
        self.refrescar()

    def modo_z(self):
        a = self.spin_alpha.value()
        T = self.spin_umbral.value()
        masc = (np.abs(self.Y - self.y_fondo) > T).astype(np.uint8) * 255
        self.v3_fondo.mostrar(self.y_fondo, (0, 255))
        self.v3_masc.mostrar(masc)
        if self.hist_x:
            k0 = self.k_total - len(self.hist_x)
            kk = np.arange(k0, self.k_total)
            self.c3_x.setData(kk, np.array(self.hist_x))
            self.c3_y.setData(kk, np.array(self.hist_y))
        tau = 1 / (1 - a)
        self.llenar_tabla([
            ("H(z)", f"{1 - a:.3f} / (1 − {a:.3f} z⁻¹)"),
            ("Cero", "z = 0"),
            ("Polo", f"z = {a:.3f}"),
            ("ROC", f"|z| > {a:.3f}"),
            ("¿Estable? (|polo|<1)", "Sí" if abs(a) < 1 else "No"),
            ("Ganancia DC H(1)", "1 (fondo estático pasa intacto)"),
            ("Constante τ", f"{tau:.1f} cuadros = {tau / self.fps:.2f} s"),
            ("fc (−3 dB)", f"{self.wc / (2 * np.pi) * self.fps:.3f} Hz"),
            ("Píxeles en movimiento", f"{100 * (masc > 0).mean():.2f} %"),
            ("Píxel (n, m)", str(self.pixel)),
        ])

    # ----------------------------- Bloque 4 -----------------------------
    def actualizar_kernel(self, *_):
        nombre = self.combo_kernel.currentText()
        h = self.kernels[nombre] if self.kernels[nombre] is not None else self.kernels["Sobel x"]
        self.h_actual = h
        Hm = U.respuesta_frecuencia_2d(h)
        self.v4_H.mostrar(Hm, (0.0, float(Hm.max())))
        N = Hm.shape[0]
        self.v4_H.img.setRect(pg.QtCore.QRectF(-1, -1, 2, 2))
        self.v4_H.autoRange(padding=0)
        self.v4_H._forma = Hm.shape
        wn = np.linspace(-1, 1, N, endpoint=False)
        self.c4_h.setData(wn, Hm[N // 2, :])
        self.c4_v.setData(wn, Hm[:, N // 2])
        self.H_max = float(Hm.max())
        self.refrescar()

    def modo_fir(self):
        nombre = self.combo_kernel.currentText()
        t0 = time.perf_counter()
        if self.kernels[nombre] is None:
            y = U.magnitud_sobel(self.Y)
        else:
            y = cv2.filter2D(self.Y, cv2.CV_32F, self.kernels[nombre], borderType=cv2.BORDER_REFLECT)
        dt = 1000 * (time.perf_counter() - t0)
        h = self.h_actual
        pasa_bajas = abs(h.sum() - 1) < 1e-3 and self.kernels[nombre] is not None
        self.v4_filtrada.mostrar(y if pasa_bajas else np.abs(y), (0, 255) if pasa_bajas else None)
        tipos = {
            "Promedio 5x5": "Pasa-bajas (sinc 2D, con lóbulos)",
            "Gaussiano 5x5 (s=1)": "Pasa-bajas (sin lóbulos)",
            "Sobel x": "Pasa-banda direccional: bordes verticales",
            "Sobel y": "Pasa-banda direccional: bordes horizontales",
            "Laplaciano": "Pasa-altas isotrópico (2ª derivada)",
            "|Sobel| (magnitud)": "No lineal: √(gx² + gy²) (se grafica H de Sobel x)",
            "Pasa-bajas ventana Hamming 21x21": "Pasa-bajas por ventana, ωc = 0.25π",
        }
        filas = [
            ("Kernel", nombre),
            ("Tipo", tipos.get(nombre, "")),
            ("Tamaño", f"{h.shape[0]} × {h.shape[1]}"),
            ("Σh = H(0,0) (ganancia DC)", f"{h.sum():.4f}"),
            ("máx |H(ω1,ω2)|", f"{self.H_max:.3f}"),
            ("Tiempo filter2D", f"{dt:.2f} ms"),
        ]
        if h.shape[0] <= 3:
            filas.append(("h[n, m]", "\n".join(" ".join(f"{v:6.3f}" for v in fila) for fila in h)))
        self.llenar_tabla(filas)

    # ----------------------------- Bloque 5 -----------------------------
    def modo_wavelet(self):
        wav = self.combo_wav.currentText()
        img = self.Y.astype(np.float64)
        niv = min(self.spin_niv.value(), pywt.dwt_max_level(min(img.shape), pywt.Wavelet(wav).dec_len))
        mosaico, coefs = U.mosaico_wavelet(img, wav, niv)
        self.v5_mosaico.mostrar(np.sqrt(mosaico), (0, 1))
        cH, cV, cD = coefs[-1]
        self.v5_ll.setTitle(f"LL{niv} (aproximación)")
        self.v5_ll.mostrar(coefs[0])
        self.v5_lh.mostrar(np.abs(cH))
        self.v5_hl.mostrar(np.abs(cV))
        self.v5_hh.mostrar(np.abs(cD))

        tot = np.sum(coefs[0] ** 2) + sum(np.sum(c ** 2) for t in coefs[1:] for c in t)
        nombres, valores = [], []
        for i, (h_, v_, d_) in enumerate(coefs[1:]):
            lvl = niv - i
            for nom, c in ((f"LH{lvl}", h_), (f"HL{lvl}", v_), (f"HH{lvl}", d_)):
                nombres.append(nom)
                valores.append(100 * np.sum(c ** 2) / tot)
        colores = [pg.mkBrush(c) for _ in coefs[1:] for c in (AZUL, NARANJA, MORADO)]
        self.b5_energia.setOpts(x=np.arange(len(valores)), height=valores, width=0.7, brushes=colores)
        self.p5_energia.getAxis("bottom").setTicks(
            [[(3 * i + 1, f"nivel {niv - i}") for i in range(len(coefs) - 1)]])
        self.p5_energia.setXRange(-0.6, len(valores) - 0.4, padding=0)
        self.p5_energia.setYRange(0, max(valores) * 1.08, padding=0)

        rec = pywt.waverec2(coefs, wav)[:img.shape[0], :img.shape[1]]
        filas = [
            ("Wavelet", f"{wav}  (filtro de {pywt.Wavelet(wav).dec_len} coef.)"),
            ("Niveles", niv),
            ("Error de reconstrucción", f"{np.abs(rec - img).max():.2e}"),
            (f"Energía LL{niv}", f"{100 * np.sum(coefs[0] ** 2) / tot:.3f} %"),
            ("Colores de barras", "LH azul · HL naranja · HH morado"),
        ]
        filas += [(f"Energía {n}", f"{v:.4f} %") for n, v in zip(nombres, valores)]
        self.llenar_tabla(filas)

    # ==================================================================
    #                         EXPORTAR RESULTADOS
    # ==================================================================
    def guardar_captura(self):
        os.makedirs(U.DIR_RESULTADOS, exist_ok=True)
        modo = self.MODOS[self.stack.currentIndex()].split(".")[0]
        ruta = os.path.join(U.DIR_RESULTADOS, f"captura_modo{modo}_{time.strftime('%H%M%S')}.png")
        self.centralWidget().grab().save(ruta)
        QMessageBox.information(self, "Captura guardada", f"Se guardó:\n{os.path.abspath(ruta)}")

    def exportar_video(self):
        if not self.cuadros:
            QMessageBox.warning(self, "Exportar", "Carga primero un video (sintético o MP4).")
            return
        estaba = self.timer.isActive()
        self.timer.stop()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            x = np.stack([U.bgr_a_Y(c) for c in self.cuadros], axis=2).astype(np.float32)
            a, T = self.spin_alpha.value(), self.spin_umbral.value()
            y, masc = U.fondo_adaptativo(x, a, T)
            F, C, K = x.shape
            os.makedirs(U.DIR_RESULTADOS, exist_ok=True)
            ruta = os.path.join(U.DIR_RESULTADOS, "salida_4paneles.mp4")
            esc = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (2 * C, 2 * F))

            def rot(im, txt):
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                cv2.putText(im, txt, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
                return im

            for k in range(K):
                p1 = rot(x[:, :, k].astype(np.uint8), "1) Luminancia Y")
                p2 = rot(np.clip(y[:, :, k], 0, 255).astype(np.uint8), f"3) Fondo IIR a={a:.3f}")
                p3 = rot(masc[:, :, k], f"3) Mascara |x-y|>{T}")
                p4 = rot(np.clip(U.magnitud_sobel(x[:, :, k]), 0, 255).astype(np.uint8), "4) |Sobel|")
                esc.write(np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])]))
            esc.release()
        finally:
            QApplication.restoreOverrideCursor()
        QMessageBox.information(self, "Video exportado", f"Se guardó:\n{os.path.abspath(ruta)}")
        if estaba:
            self.reproducir()


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))  # rutas relativas al proyecto
    app = QApplication(sys.argv)
    app.setApplicationName("Práctica 3")
    ventana = InterfazVideo()
    ventana.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
