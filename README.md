# Práctica 3: Laboratorio de procesamiento multirresolución de video

El video se trata como una señal 3D `x[n, m, k]` (fila, columna, cuadro), y la práctica tiene un bloque por cada tema del curso:

| Bloque | Opción elegida |
|---|---|
| 1. Sistemas discretos | Adquisición de video y luminancia Y (YCbCr) |
| 2. Fourier | FFT 2D por cuadro: magnitud y fase |
| 3. Transformada Z | Fondo adaptativo `y[k] = α·y[k−1] + (1−α)·x[k]` (polos, ceros, ROC, estabilidad, h[k]) |
| 4. Filtros digitales | FIR espaciales (promedio, gaussiano, Sobel, Laplaciano, ventana Hamming) y su respuesta 2D |
| 5. Wavelets | Descomposición multinivel 2D (Haar, db4, sym4…) con subbandas LL, LH, HL, HH |

## Archivos

- `main.py`: interfaz gráfica (PyQt5 + pyqtgraph), con el mismo estilo que la Práctica 1.
- `practica3.ipynb`: notebook con la teoría, el análisis y las figuras para el reporte.
- `utils.py`: núcleo de procesamiento, compartido por la interfaz y el notebook.
- `video/entrada.mp4`: video de prueba sintético (se genera solo si no existe).
- `resultados/`: figuras PNG, capturas de la interfaz y video de 4 paneles.

## Ejecutar

```powershell
python -m pip install -r requirements.txt
python main.py
```

## Uso de la interfaz

1. **Fuente de Video:** elige *Video sintético* o *Archivo MP4* y pulsa **Iniciar Análisis**.
2. Usa los botones **1 a 5** para cambiar de bloque. El **Inspector de Datos** muestra los valores numéricos del bloque activo.
3. Haz **clic sobre la imagen Y** para elegir el píxel cuya señal temporal se grafica en el modo 3.
4. En el modo 3 cambia **α** para mover el polo y observa el efecto en el fondo, en |H(e^jω)| y en h[k].
5. **Guardar captura** genera un PNG para el reporte. **Exportar video 4 paneles** genera `resultados/salida_4paneles.mp4`.
