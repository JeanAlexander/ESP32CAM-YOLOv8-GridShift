# -*- coding: utf-8 -*-
"""
vigilancia_en_vivo.py
=====================
Sistema Híbrido de Videovigilancia Autónoma para Cámaras en Vivo y Streaming en Tiempo Real:
- Soporta:
  1. Transmisiones en vivo de YouTube (ej. cámaras públicas de Arequipa, plazas, avenidas, transeúntes)
  2. Cámara inalámbrica ESP32-CAM (HTTP MJPEG en puerto 81 o red local)
  3. Cámaras IP de seguridad vía RTSP / HTTP HLS
  4. Webcams USB locales (índice 0, 1, etc.)
  5. Archivos de video locales MP4/AVI
- Herramienta interactiva de dibujo:
  Permite hacer clic con el mouse en la ventana para delimitar cualquier zona perimétrica no cuadrada
  (en L, oblicua, hexagonal, rampa, puerta) adaptada a la cámara en vivo.
- Pipeline Híbrido:
  YOLOv8 (modelo entrenado custom) + GridShift Anisotrópico + Kalman 2D + Ray-Casting.
- Registro forense en CSV y captura automática de intrusiones.
"""

import os
import sys
import time
import csv
import argparse
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

# Configurar encoding en Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent.parent
base_dir = SCRIPT_DIR
sys.path.insert(0, str(base_dir))

from procesar_video_avanzado import (
    GridShiftTrackerAvanzado,
    KalmanTrack2D,
    ZonaRestringida,
    C_ZONA_LIBRE,
    C_ZONA_ALERTA,
    C_BBOX_YOLO,
    C_BBOX_GRID,
    C_TRACK_LIBRE,
    C_TRACK_DENTRO,
    ALPHA_ZONA
)
from ultralytics import YOLO

# Extractor de URLs de YouTube Live mediante yt_dlp
def resolver_stream_youtube(youtube_url: str) -> Optional[str]:
    print(f"\n[INFO] Resolviendo flujo en vivo desde: {youtube_url}")
    try:
        import yt_dlp
        ydl_opts = {
            'format': 'best[ext=mp4]/best',
            'quiet': True,
            'no_warnings': True
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=False)
            stream_url = info.get('url', None)
            title = info.get('title', 'Transmisión en Vivo')
            print(f"[OK] Conectado a: '{title}'")
            return stream_url
    except Exception as e:
        print(f"[ERROR] No se pudo extraer el flujo de YouTube: {e}")
        return None


class StreamReceiverMJPEG:
    """Hilo dedicado con política LIFO (zero-lag) para streams MJPEG (como ESP32-CAM)."""
    def __init__(self, url: str):
        self.url = url
        self.frame: Optional[np.ndarray] = None
        self.running = False
        self.lock = threading.Lock()
        self.connected = False

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        import urllib.request
        while self.running:
            try:
                req = urllib.request.Request(self.url, headers={'User-Agent': 'Mozilla/5.0'})
                stream = urllib.request.urlopen(req, timeout=10)
                bytes_buf = b''
                self.connected = True
                print(f"[OK] Conexión establecida con cámara MJPEG: {self.url}")
                while self.running:
                    chunk = stream.read(8192)
                    if not chunk:
                        break
                    bytes_buf += chunk
                    a = bytes_buf.find(b'\xff\xd8')
                    b = bytes_buf.find(b'\xff\xd9')
                    if a != -1 and b != -1:
                        jpg = bytes_buf[a:b+2]
                        bytes_buf = bytes_buf[b+2:]
                        img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            with self.lock:
                                self.frame = img
            except Exception as e:
                self.connected = False
                time.sleep(2.0)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self.lock:
            if self.frame is not None:
                return True, self.frame.copy()
            return False, None

    def stop(self):
        self.running = False


class DibujadorZonaInteractivo:
    """Manejador de eventos de mouse para dibujar polígonos perimétricos interactivos."""
    def __init__(self):
        self.puntos: List[Tuple[int, int]] = []
        self.zona_activa: Optional[ZonaRestringida] = None
        self.dibujando = True

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.puntos.append((x, y))
            print(f" [Vértice agregado] P{len(self.puntos)}: ({x}, {y})")
            if len(self.puntos) >= 3:
                try:
                    self.zona_activa = ZonaRestringida(self.puntos)
                except Exception:
                    pass
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Botón derecho limpia los puntos
            self.limpiar()

    def limpiar(self):
        self.puntos.clear()
        self.zona_activa = None
        print(" [INFO] Zona perimétrica limpiada.")

    def dibujar_preview(self, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        if len(self.puntos) > 0:
            for i, p in enumerate(self.puntos):
                cv2.circle(out, p, 5, (0, 255, 255), -1)
                cv2.putText(out, f"{i+1}", (p[0]+7, p[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            
            if len(self.puntos) >= 2:
                for i in range(len(self.puntos) - 1):
                    cv2.line(out, self.puntos[i], self.puntos[i+1], (0, 255, 255), 2)
                    
            if len(self.puntos) >= 3 and self.zona_activa:
                out = self.zona_activa.dibujar(out, alerta=False)
        return out


def main():
    parser = argparse.ArgumentParser(description="Vigilancia en Vivo con IA Híbrida y Zonas Arbitrarias")
    parser.add_argument("--source", type=str, default="0", 
                        help="Fuente de video: '0' (webcam USB), 'esp32' (http://192.168.4.1:81/stream), URL de YouTube Live, o URL RTSP/HLS.")
    parser.add_argument("--modelo", type=str, default=str(ROOT_DIR / "02_Codigo_y_Pipeline" / "modelos" / "yolov8n_vigilancia_custom.pt"), 
                        help="Ruta al modelo YOLOv8 entrenado.")
    parser.add_argument("--k", type=int, default=5, help="Intervalo de desacoplamiento Skip-YOLO (default: 5).")
    parser.add_argument("--conf", type=float, default=0.40, help="Umbral de confianza YOLO (default: 0.40).")
    parser.add_argument("--guardar-video", action="store_true", help="Guardar video anotado en 'resultados_pruebas_vigilancia'.")
    args = parser.parse_args()

    # 1. Configurar Fuente de Video
    source_str = args.source.strip()
    receiver_mjpeg = None
    cap = None
    
    if source_str.lower() in ["esp32", "esp32cam", "esp"]:
        url_esp32 = "http://192.168.4.1:81/stream"
        print(f"\n[MODO ESP32-CAM] Conectando a red del ESP32: {url_esp32}")
        receiver_mjpeg = StreamReceiverMJPEG(url_esp32)
        receiver_mjpeg.start()
    elif "youtube.com" in source_str or "youtu.be" in source_str:
        stream_url = resolver_stream_youtube(source_str)
        if not stream_url:
            print("[ERROR] No se pudo iniciar el flujo de YouTube.")
            sys.exit(1)
        cap = cv2.VideoCapture(stream_url)
    elif source_str.isdigit():
        idx = int(source_str)
        print(f"\n[MODO WEBCAM LOCAL] Abriendo cámara índice {idx}...")
        cap = cv2.VideoCapture(idx)
    else:
        # URL HTTP, RTSP o archivo local
        print(f"\n[MODO STREAM / URL] Abriendo: {source_str} ...")
        cap = cv2.VideoCapture(source_str)

    # 2. Cargar Modelo YOLOv8
    modelo_path = Path(args.modelo)
    if not modelo_path.exists():
        fallback = ROOT_DIR / "02_Codigo_y_Pipeline" / "modelos" / "yolov8n.pt"
        print(f"[AVISO] No se encontró {modelo_path}. Usando modelo base: {fallback}")
        modelo_path = fallback

    print(f"[CARGANDO] Modelo YOLOv8: {modelo_path.name} ...")
    yolo = YOLO(str(modelo_path))

    # 3. Inicializar Tracker y Dibujador Interactivo
    tracker = GridShiftTrackerAvanzado(cell_size=35, dist_umbral=60.0, max_frames_perdido=15, usar_kalman=True)
    dibujador = DibujadorZonaInteractivo()

    window_name = "Sistema de Vigilancia en Vivo (YOLOv8 + GridShift + Kalman + Ray-Casting)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, dibujador.mouse_callback)

    # Registro CSV de Intrusiones
    results_dir = ROOT_DIR / "04_Videos_y_Resultados" / "resultados_pruebas_vigilancia"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_log_path = results_dir / f"intrusiones_en_vivo_{timestamp_str}.csv"
    
    f_csv = open(csv_log_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(f_csv)
    csv_writer.writerow(["timestamp", "cuadro", "track_id", "posicion_pies_x_y", "alerta"])

    print("\n" + "=" * 75)
    print(" SISTEMA INICIADO: CONTROLES INTERACTIVOS EN TIEMPO REAL")
    print("=" * 75)
    print(" - Clic Izquierdo : Agregar vértice para delimitar la zona perimétrica no cuadrada.")
    print(" - Clic Derecho / 'C' : Borrar/limpiar polígono.")
    print(" - Tecla 'Z' / ENTER  : Confirmar zona perimétrica e iniciar monitoreo activo.")
    print(" - Tecla 'S'          : Guardar captura fotográfica instantánea en disco.")
    print(" - Tecla 'Q' / ESC    : Finalizar sesión y guardar registro de auditoría CSV.")
    print(f" - Registro CSV       : {csv_log_path}")
    print("=" * 75 + "\n")

    frame_count = 0
    fps_metric = 0.0
    t_start = time.perf_counter()
    intrusiones_totales = 0
    _estado_previo = {}

    writer_out = None
    ancho, alto = 640, 480

    while True:
        # Obtener cuadro
        if receiver_mjpeg:
            ret, frame = receiver_mjpeg.read()
            if not ret or frame is None:
                # Pantalla de espera de conexión
                wait_screen = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(wait_screen, "Conectando al stream ESP32-CAM...", (80, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
                cv2.imshow(window_name, wait_screen)
                if cv2.waitKey(30) & 0xFF == 27:
                    break
                continue
        else:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("\n[INFO] Fin de flujo o transmisión no disponible.")
                break

        frame_count += 1
        t_frame0 = time.perf_counter()
        ancho, alto = frame.shape[1], frame.shape[0]

        if args.guardar_video and writer_out is None:
            out_video_file = results_dir / f"captura_en_vivo_{timestamp_str}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer_out = cv2.VideoWriter(str(out_video_file), fourcc, 25.0, (ancho, alto))

        es_frame_yolo = (frame_count % args.k == 1) or (args.k == 1)
        detecciones = []

        if es_frame_yolo:
            res = yolo(frame, classes=[0], conf=args.conf, verbose=False, device="cpu")[0]
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx = float((x1 + x2) / 2)
                cy = float(y2)  # Anclaje a los pies del sujeto
                detecciones.append({
                    "bbox": (x1, y1, x2, y2),
                    "centro": (cx, cy),
                    "confianza": float(box.conf[0])
                })

        # Seguimiento híbrido continuo
        tracks = tracker.actualizar(detecciones, es_frame_yolo)

        # Evaluar zona restringida (Ray-Casting)
        alerta_activa = False
        if dibujador.zona_activa:
            for trk in tracks:
                tid = trk["id"]
                esta_dentro = dibujador.zona_activa.contiene(trk["centro"])
                estaba_dentro = _estado_previo.get(tid, False)
                _estado_previo[tid] = esta_dentro
                trk["en_zona"] = esta_dentro

                if esta_dentro:
                    alerta_activa = True
                    if not estaba_dentro:
                        intrusiones_totales += 1
                        ahora_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        csv_writer.writerow([ahora_iso, frame_count, tid, f"({trk['centro'][0]:.1f},{trk['centro'][1]:.1f})", "VIOLACION_PERIMETRO"])
                        f_csv.flush()
                        print(f" [ALERTA DE INTRUSIÓN] Sujeto ID #{tid} ingresó a la zona perimétrica! (Marco #{frame_count})")

        # Visualización y HUD interactivo
        display = frame.copy()

        if dibujador.zona_activa:
            display = dibujador.zona_activa.dibujar(display, alerta=alerta_activa)
        elif len(dibujador.puntos) > 0:
            display = dibujador.dibujar_preview(display)

        # Dibujar tracks y cajas
        for trk in tracks:
            tid = trk["id"]
            cx, cy = int(trk["centro"][0]), int(trk["centro"][1])
            en_z = trk.get("en_zona", False)
            color_track = C_TRACK_DENTRO if en_z else C_TRACK_LIBRE

            # Trayectoria
            hist = trk.get("historia", [])
            for h_idx in range(1, len(hist)):
                p1 = (int(hist[h_idx - 1][0]), int(hist[h_idx - 1][1]))
                p2 = (int(hist[h_idx][0]), int(hist[h_idx][1]))
                cv2.line(display, p1, p2, color_track, 2)

            if trk["bbox"]:
                x1, y1, x2, y2 = trk["bbox"]
                c_b = (0, 0, 255) if en_z else (0, 165, 255)
                cv2.rectangle(display, (x1, y1), (x2, y2), c_b, 2)

            cv2.circle(display, (cx, cy), 6, color_track, -1)
            cv2.putText(display, f"ID:{tid}", (cx - 10, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Cálculo de FPS
        t_delta = time.perf_counter() - t_frame0
        if t_delta > 0:
            fps_metric = 0.9 * fps_metric + 0.1 * (1.0 / t_delta)

        # Banner Superior HUD
        cv2.rectangle(display, (0, 0), (ancho, 45), (20, 20, 20), -1)
        info_text = f"FPS: {fps_metric:.1f} | K={args.k} | Tracks: {len(tracks)} | Intrusiones: {intrusiones_totales}"
        cv2.putText(display, info_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        if alerta_activa:
            cv2.rectangle(display, (0, 45), (ancho, 80), (0, 0, 200), -1)
            cv2.putText(display, "! ALERTA: VIOLACION DE ZONA PERIMETRICA !", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        elif not dibujador.zona_activa:
            cv2.putText(display, "Haz clic para dibujar la zona (Z: Activar, C: Limpiar)", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

        cv2.imshow(window_name, display)

        if writer_out:
            writer_out.write(display)

        # Manejo de teclas
        key = cv2.waitKey(1) & 0xFF
        if key in [ord('q'), ord('Q'), 27]: # ESC o Q
            print("\n[INFO] Deteniendo visualización a petición del usuario.")
            break
        elif key in [ord('c'), ord('C')]:
            dibujador.limpiar()
            _estado_previo.clear()
        elif key in [ord('z'), ord('Z'), 13]: # Z o ENTER
            if len(dibujador.puntos) >= 3:
                dibujador.zona_activa = ZonaRestringida(dibujador.puntos)
                print(f"[OK] Zona perimétrica activada con {len(dibujador.puntos)} vértices!")
        elif key in [ord('s'), ord('S')]:
            snap_file = results_dir / f"captura_evento_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            ok, buf = cv2.imencode(".jpg", display)
            if ok:
                buf.tofile(str(snap_file))
                print(f"[GUARDADO] Instantánea guardada en: {snap_file}")

    # Limpieza
    if receiver_mjpeg:
        receiver_mjpeg.stop()
    if cap:
        cap.release()
    if writer_out:
        writer_out.release()
    f_csv.close()
    cv2.destroyAllWindows()

    print(f"\n[FINALIZADO] Registro de auditoría guardado en: {csv_log_path}")

if __name__ == "__main__":
    main()
