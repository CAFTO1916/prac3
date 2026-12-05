"""
Utilidades para la Practica 3: Laboratorio de procesamiento multirresolucion de video.

Convencion: el video se guarda como un arreglo 3D x[n, m, k]
    n -> fila, m -> columna, k -> cuadro (tiempo)
de modo que x[:, :, k] es un cuadro (senal 2D) y x[n, m, :] es la evolucion
temporal de un pixel (senal 1D).
"""
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pywt

DIR_RESULTADOS = "resultados"


# ----------------------------------------------------------------------------
# Bloque 1: adquisicion y luminancia
# ----------------------------------------------------------------------------
def generar_video_sintetico(ruta, filas=240, cols=320, n_cuadros=150, fps=30, semilla=0):
    """Crea un MP4 de prueba: fondo fijo con textura + objetos en movimiento + ruido de camara."""
    rng = np.random.default_rng(semilla)
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)

    # Fondo estatico en color: degradado + figuras + textura fina
    yy, xx = np.mgrid[0:filas, 0:cols]
    fondo = np.zeros((filas, cols, 3), np.float32)
    fondo[..., 0] = 60 + 100 * xx / cols          # B
    fondo[..., 1] = 80 + 80 * yy / filas          # G
    fondo[..., 2] = 120 + 40 * np.sin(xx / 15.0)  # R
    cv2.rectangle(fondo, (20, 20), (110, 90), (40, 160, 220), -1)
    cv2.circle(fondo, (250, 170), 40, (200, 90, 60), -1)
    for i in range(0, cols, 16):                  # lineas verticales (detalle de alta frecuencia)
        cv2.line(fondo, (i, 180), (i, filas - 1), (30, 30, 30), 1)
    fondo += rng.normal(0, 4, fondo.shape).astype(np.float32)

    escritor = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cols, filas))
    for k in range(n_cuadros):
        cuadro = fondo.copy()
        # Pelota que cruza horizontalmente
        cx = int(-30 + (cols + 60) * k / n_cuadros)
        cy = int(120 + 40 * np.sin(2 * np.pi * k / 50))
        cv2.circle(cuadro, (cx, cy), 18, (20, 230, 240), -1)
        # Cuadro que aparece a la mitad del video y baja
        if k > n_cuadros // 2:
            y0 = 10 + 2 * (k - n_cuadros // 2)
            cv2.rectangle(cuadro, (150, y0), (190, y0 + 30), (240, 240, 240), -1)
        cuadro += rng.normal(0, 6, cuadro.shape).astype(np.float32)  # ruido de camara
        escritor.write(np.clip(cuadro, 0, 255).astype(np.uint8))
    escritor.release()
    return ruta


def bgr_a_Y(cuadro_bgr):
    """Canal de luminancia Y de YCbCr: Y = 0.299 R + 0.587 G + 0.114 B."""
    return cv2.cvtColor(cuadro_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]  # OpenCV ordena Y, Cr, Cb


def leer_video(fuente, max_cuadros=300, ancho=320):
    """
    Lee un archivo de video (MP4, AVI, ...).
    Devuelve (cuadros_bgr, x, fps) con x[n, m, k] en float32 [0, 255].
    """
    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente de video: {fuente!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cuadros = []
    while len(cuadros) < max_cuadros:
        ok, cuadro = cap.read()
        if not ok:
            break
        if ancho and cuadro.shape[1] != ancho:  # redimensionar para que todo sea rapido
            alto = int(round(cuadro.shape[0] * ancho / cuadro.shape[1]))
            cuadro = cv2.resize(cuadro, (ancho, alto), interpolation=cv2.INTER_AREA)
        cuadros.append(cuadro)
    cap.release()
    if not cuadros:
        raise RuntimeError("La fuente no entrego ningun cuadro.")
    x = np.stack([bgr_a_Y(c) for c in cuadros], axis=2).astype(np.float32)
    return cuadros, x, fps


# ----------------------------------------------------------------------------
# Bloque 2: FFT 2D
# ----------------------------------------------------------------------------
def espectro_2d(img):
    """Devuelve (magnitud en dB centrada, fase centrada) de la DFT 2D."""
    X = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    mag_log = 20 * np.log10(np.abs(X) + 1.0)
    fase = np.angle(X)
    return mag_log, fase


# ----------------------------------------------------------------------------
# Bloque 3: fondo adaptativo (IIR de primer orden en el eje temporal)
# ----------------------------------------------------------------------------
def fondo_adaptativo(x, alpha, umbral=25.0):
    """
    y[n,m,k] = alpha * y[n,m,k-1] + (1 - alpha) * x[n,m,k]     (por pixel)
    H(z) = (1 - alpha) / (1 - alpha z^-1)   -> polo en z = alpha
    Devuelve el fondo y y la mascara de movimiento |x - y| > umbral.
    """
    y = np.empty_like(x)
    y[:, :, 0] = x[:, :, 0]  # condicion inicial: el primer cuadro
    for k in range(1, x.shape[2]):
        y[:, :, k] = alpha * y[:, :, k - 1] + (1 - alpha) * x[:, :, k]
    mascara = (np.abs(x - y) > umbral).astype(np.uint8) * 255
    return y, mascara


def diagrama_polos_ceros(b, a, ax, titulo=""):
    """Diagrama de polos y ceros para H(z) = B(z)/A(z) (coeficientes en potencias de z^-1)."""
    b = np.atleast_1d(np.asarray(b, float))
    a = np.atleast_1d(np.asarray(a, float))
    # Igualar longitudes para obtener las raices en z (no en z^-1)
    L = max(len(b), len(a))
    ceros = np.roots(np.pad(b, (0, L - len(b))))
    polos = np.roots(np.pad(a, (0, L - len(a))))
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), "k--", lw=0.8, label="|z| = 1")
    ax.scatter(ceros.real, ceros.imag, s=80, facecolors="none", edgecolors="C0", label="ceros")
    ax.scatter(polos.real, polos.imag, s=80, marker="x", color="C3", label="polos")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    lim = max(1.3, *(np.abs(polos) + 0.2), *(np.abs(ceros) + 0.2)) if len(polos) else 1.3
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Re{z}")
    ax.set_ylabel("Im{z}")
    ax.set_title(titulo)
    ax.legend(loc="upper right", fontsize=8)
    return ceros, polos


# ----------------------------------------------------------------------------
# Bloque 4: filtros FIR espaciales
# ----------------------------------------------------------------------------
def kernels_fir():
    """Kernels FIR 2D clasicos."""
    g1 = cv2.getGaussianKernel(5, 1.0)
    return {
        "Promedio 5x5": np.ones((5, 5), np.float32) / 25.0,
        "Gaussiano 5x5 (s=1)": (g1 @ g1.T).astype(np.float32),
        "Sobel x": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32),
        "Sobel y": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32),
        "Laplaciano": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32),
    }


def respuesta_frecuencia_2d(h, N=256):
    """|H(w1, w2)| del kernel h evaluada con una FFT 2D de N x N (centrada)."""
    return np.abs(np.fft.fftshift(np.fft.fft2(h, (N, N))))


def magnitud_sobel(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2)


# ----------------------------------------------------------------------------
# Bloque 5: wavelets
# ----------------------------------------------------------------------------
def mosaico_wavelet(img, wavelet="haar", niveles=3):
    """Mosaico clasico de la descomposicion multinivel (LL arriba a la izquierda)."""
    coefs = pywt.wavedec2(img.astype(np.float64), wavelet, level=niveles)
    # Normalizar cada subbanda para que se vea bien
    norm = [coefs[0] / (np.abs(coefs[0]).max() + 1e-9)]
    for (cH, cV, cD) in coefs[1:]:
        norm.append(tuple(np.abs(c) / (np.abs(c).max() + 1e-9) for c in (cH, cV, cD)))
    arr, _ = pywt.coeffs_to_array(norm)
    return np.abs(arr), coefs


# ----------------------------------------------------------------------------
# Generales
# ----------------------------------------------------------------------------
def a_uint8(img):
    """Escala cualquier arreglo a [0, 255] uint8 para mostrarlo o guardarlo."""
    img = np.asarray(img, np.float32)
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-9:
        return np.zeros(img.shape, np.uint8)
    return ((img - mn) / (mx - mn) * 255).astype(np.uint8)


def guardar_figura(fig, nombre):
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    ruta = os.path.join(DIR_RESULTADOS, nombre)
    fig.savefig(ruta, dpi=120, bbox_inches="tight")
    return ruta


def mostrar(imgs, titulos, cmap="gray", figsize=None, nombre=None, cols=None):
    """Muestra una lista de imagenes en una cuadricula."""
    n = len(imgs)
    cols = cols or n
    filas = int(np.ceil(n / cols))
    fig, axs = plt.subplots(filas, cols, figsize=figsize or (4 * cols, 3.3 * filas))
    axs = np.atleast_1d(axs).ravel()
    for ax, im, t in zip(axs, imgs, titulos):
        h = ax.imshow(im, cmap=cmap)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
        if cmap != "gray":
            fig.colorbar(h, ax=ax, fraction=0.046)
    for ax in axs[n:]:
        ax.axis("off")
    fig.tight_layout()
    if nombre:
        guardar_figura(fig, nombre)
    return fig
