# -*- coding: utf-8 -*-
"""
dibujar_zonas_interactivas.py
=============================
Herramienta visual interactiva para que el usuario dibuje con el ratón
las zonas restringidas (polígonos de cualquier número de vértices) sobre
el video: 54_atencion_mostrador_frontal.mp4.

Instrucciones de uso:
  - Clic Izquierdo : Agregar un nuevo vértice al polígono actual.
  - Clic Derecho   : Deshacer el último vértice agregado.
  - Tecla 'N'      : Finalizar la figura actual y empezar una NUEVA figura/zona adicional.
  - Tecla 'C'      : Borrar todos los puntos y reiniciar.
  - Tecla 'S' / 'G': Guardar las figuras creadas en 'zonas_usuario.json' y salir.
  - Tecla 'ESC' / 'Q': Salir sin guardar.
"""

import sys
import json
from pathlib import Path
import cv2
import numpy as np

# Configurar UTF-8
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

base_dir = Path(r"C:\Users\Usuario VJAQP\OneDrive\Investigación")
video_path = base_dir / "videos_prueba_laboratorio" / "54_atencion_mostrador_frontal.mp4"
json_out = base_dir / "scratch" / "zonas_usuario.json"

cap = cv2.VideoCapture(str(video_path))
cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
ret, base_frame = cap.read()
cap.release()

if not ret or base_frame is None:
    print(f"Error abriendo video {video_path}")
    sys.exit(1)

h, w = base_frame.shape[:2]

# Variables de dibujo
poligonos_guardados = [] # Lista de listas de vertices: [ [(x1,y1), (x2,y2), ...], [...] ]
vertices_actuales = []
zoom_factor = 2 # Escalar a 768x576 para hacer los clics cómodos y precisos

def mouse_callback(event, x_window, y_window, flags, param):
    global vertices_actuales
    # Convertir coordenadas de ventana escalada a coordenadas nativas
    x_orig = int(round(x_window / zoom_factor))
    y_orig = int(round(y_window / zoom_factor))
    x_orig = max(0, min(w - 1, x_orig))
    y_orig = max(0, min(h - 1, y_orig))

    if event == cv2.EVENT_LBUTTONDOWN:
        vertices_actuales.append((x_orig, y_orig))
        print(f" [+] Vértice agregado: ({x_orig}, {y_orig}) - Total en figura: {len(vertices_actuales)}")
    elif event == cv2.EVENT_RBUTTONDOWN:
        if vertices_actuales:
            rem = vertices_actuales.pop()
            print(f" [-] Vértice eliminado: {rem}")

cv2.namedWindow("Definir Zonas Restringidas - Clic para crear vertices", cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback("Definir Zonas Restringidas - Clic para crear vertices", mouse_callback)

print("=" * 75)
print(" HERRAMIENTA INTERACTIVA DE DELIMITACIÓN DE ZONAS RESTRINGIDAS")
print(" Video: 54_atencion_mostrador_frontal.mp4")
print(" Dimensiones Nativas: 384 x 288 (Ventana ampliada 2x para precisión)")
print("=" * 75)
print(" Controles:")
print("   - Clic Izquierdo : Agregar vértice")
print("   - Clic Derecho   : Borrar último vértice")
print("   - Tecla 'N'      : Finalizar figura actual y crear OTRA zona")
print("   - Tecla 'C'      : Limpiar todo")
print("   - Tecla 'S' o 'G': Guardar y salir")
print("   - Tecla 'ESC'    : Salir")
print("=" * 75)

colores_zonas = [
    (0, 220, 80),   # verde
    (0, 165, 255),  # naranja
    (255, 100, 0),  # cian
    (200, 0, 200),  # magenta
    (0, 255, 255)   # amarillo
]

while True:
    display = base_frame.copy()

    # Dibujar polígonos ya finalizados
    for idx, poly in enumerate(poligonos_guardados):
        col = colores_zonas[idx % len(colores_zonas)]
        pts = np.array(poly, dtype=np.int32)
        overlay = display.copy()
        cv2.fillPoly(overlay, [pts], col)
        display = cv2.addWeighted(overlay, 0.25, display, 0.75, 0)
        cv2.polylines(display, [pts], isClosed=True, color=col, thickness=2)
        # Etiqueta de zona
        c_x = int(np.mean([p[0] for p in poly]))
        c_y = int(np.mean([p[1] for p in poly]))
        cv2.putText(display, f"Zona {idx + 1}", (c_x - 20, c_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

    # Dibujar polígono en curso
    if len(vertices_actuales) > 0:
        col_actual = colores_zonas[len(poligonos_guardados) % len(colores_zonas)]
        for i, (vx, vy) in enumerate(vertices_actuales):
            cv2.circle(display, (vx, vy), 4, (0, 0, 255), -1)
            cv2.putText(display, f"V{i+1}({vx},{vy})", (vx + 4, vy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)

        if len(vertices_actuales) > 1:
            pts_cur = np.array(vertices_actuales, dtype=np.int32)
            cv2.polylines(display, [pts_cur], isClosed=False, color=col_actual, thickness=2)

    # Escalar a 2x para visualización nítida
    vis_scaled = cv2.resize(display, (w * zoom_factor, h * zoom_factor), interpolation=cv2.INTER_NEAREST)

    # Barra informativa en pantalla
    cv2.rectangle(vis_scaled, (0, 0), (w * zoom_factor, 32), (20, 20, 20), -1)
    info_txt = f"Zonas guardadas: {len(poligonos_guardados)} | Vertices en curso: {len(vertices_actuales)} | [Clic Izq: Anadir | Clic Der: Deshacer | 'N': Nueva Zona | 'S': Guardar]"
    cv2.putText(vis_scaled, info_txt, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 200), 1)

    cv2.imshow("Definir Zonas Restringidas - Clic para crear vertices", vis_scaled)
    key = cv2.waitKey(20) & 0xFF

    if key == 27 or key == ord('q'): # ESC o Q
        print("\nCancelado por el usuario.")
        break
    elif key == ord('n'): # Nueva zona
        if len(vertices_actuales) >= 3:
            poligonos_guardados.append(list(vertices_actuales))
            print(f" [OK] Zona {len(poligonos_guardados)} guardada con {len(vertices_actuales)} vértices.")
            vertices_actuales = []
        else:
            print(" Aviso: Se requieren al menos 3 vértices para cerrar una figura.")
    elif key == ord('c'): # Limpiar
        vertices_actuales = []
        poligonos_guardados = []
        print(" [RESET] Puntos y zonas reiniciadas.")
    elif key in (ord('s'), ord('g')): # Guardar
        if len(vertices_actuales) >= 3:
            poligonos_guardados.append(list(vertices_actuales))
            vertices_actuales = []
        if len(poligonos_guardados) > 0:
            datos_salida = {
                "video": str(video_path),
                "ancho": w,
                "alto": h,
                "total_zonas": len(poligonos_guardados),
                "zonas": poligonos_guardados
            }
            with open(json_out, "w", encoding="utf-8") as f_j:
                json.dump(datos_salida, f_j, indent=2)
            print("\n" + "=" * 70)
            print(f" [EXITO] Se guardaron {len(poligonos_guardados)} zonas en:")
            print(f"         {json_out}")
            for z_i, poly in enumerate(poligonos_guardados, 1):
                print(f"   Zona {z_i} ({len(poly)} vertices): {poly}")
            print("=" * 70)
            break
        else:
            print(" Aviso: No hay figuras con al menos 3 vértices para guardar.")

cv2.destroyAllWindows()
