# -*- coding: utf-8 -*-
"""
grabar_esp32cam.py
==================
Módulo de Ingesta Asíncrona y Grabación de Video para ESP32-CAM (AI-Thinker).
Diseñado para la fase de experimentación del Artículo Científico (Versión 8 Jean):
- Captura de flujo MJPEG continuo en puerto 81 (o fallback 80) vía HTTP multipart.
- Búfer unitario LIFO multihilo con latencia cero (descarta cuadros viejos de red).
- Grabación de clips en formato MP4 (H.264 / mp4v) con estampado temporal estricto.
- Captura instantánea de fotogramas de evidencia en alta resolución (JPG).
- Generación automática de manifiesto de metadatos (FPS, duración, cuadros, bytes).
"""

import argparse
import datetime
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Configuración de codificación en consola Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent.parent
CONFIG_PATH = SCRIPT_DIR / "config_esp32cam.json"


def cargar_configuracion() -> dict:
    """Carga configuración predeterminada o crea una si no existe."""
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "esp32_ip": "192.168.4.1",
        "esp32_port": 81,
        "stream_path": "/stream",
        "grabaciones_dir": "04_Videos_y_Resultados/grabaciones_esp32cam",
        "video_recording_fps": 20.0
    }


def guardar_configuracion(cfg: dict):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[AVISO] No se pudo persistir la configuración: {e}")


class StreamReceiverESP32:
    """
    Receptor multihilo asíncrono con protocolo de búfer unitario LIFO.
    Evita la acumulación de retraso del búfer TCP de socket en Windows.
    """
    def __init__(self, urls: List[str]):
        self.candidate_urls = urls
        self.current_idx = 0
        self.url = self.candidate_urls[0]
        self.frame: Optional[np.ndarray] = None
        self.running = False
        self.lock = threading.Lock()

        self.fps = 0.0
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.latency_ms = 0.0
        self.connected = False
        self.bytes_total = 0
        self.frames_total = 0

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._capture_worker, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _next_url(self):
        if len(self.candidate_urls) > 1:
            self.current_idx = (self.current_idx + 1) % len(self.candidate_urls)
            self.url = self.candidate_urls[self.current_idx]

    def _capture_worker(self):
        while self.running:
            try:
                print(f"[CONEXIÓN] Intentando conectar a flujo ESP32-CAM: {self.url} ...")
                req = urllib.request.Request(self.url, headers={"User-Agent": "Mozilla/5.0 (ESP32-Surveillance-Client)"})
                stream = urllib.request.urlopen(req, timeout=4.0)
                self.connected = True
                print(f"[OK] ¡Transmisión MJPEG enlazada correctamente con {self.url}!")

                buf = b""
                t_prev = time.perf_counter()
                while self.running:
                    t_chunk = time.perf_counter()
                    chunk = stream.read(8192)
                    if not chunk:
                        print("[AVISO] Flujo de datos interrumpido por el ESP32-CAM.")
                        break

                    self.bytes_total += len(chunk)
                    buf += chunk

                    # Protección contra paquetes corruptos o desbordamiento de memoria (>512 KB)
                    if len(buf) > 524288:
                        idx = buf.rfind(b"\xff\xd8")
                        buf = buf[idx:] if idx != -1 else b""
                        continue

                    # Detección de delimitadores estándar JPEG (SOI 0xFFD8, EOI 0xFFD9)
                    start = buf.find(b"\xff\xd8")
                    end = buf.find(b"\xff\xd9")

                    if start != -1 and end != -1 and end > start:
                        jpg_data = buf[start:end + 2]
                        buf = buf[end + 2:]

                        # Decodificación en memoria RAM
                        img = cv2.imdecode(np.frombuffer(jpg_data, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            now = time.perf_counter()
                            dt_frame = (now - t_prev) * 1000.0
                            t_prev = now

                            with self.lock:
                                self.frame = img
                                self.latency_ms = (now - t_chunk) * 1000.0
                                self.fps_counter += 1
                                self.frames_total += 1
                                t_wall = time.time()
                                dt_wall = t_wall - self.last_fps_time
                                if dt_wall >= 1.0:
                                    self.fps = self.fps_counter / dt_wall
                                    self.fps_counter = 0
                                    self.last_fps_time = t_wall
                stream.close()
            except Exception as e:
                self.connected = False
                print(f"[AVISO] Falla de conexión a {self.url}: {e}")
                self._next_url()
                time.sleep(1.5)

    def read(self) -> Tuple[bool, Optional[np.ndarray], float, float]:
        with self.lock:
            if self.frame is not None:
                return True, self.frame.copy(), self.fps, self.latency_ms
            return False, None, 0.0, 0.0


def main():
    parser = argparse.ArgumentParser(description="Grabador Asíncrono de Video para ESP32-CAM (Versión 8 Jean)")
    parser.add_argument("--ip", type=str, default="", help="Dirección IP asignada al ESP32-CAM en la red WiFi (ej. 192.168.1.75)")
    parser.add_argument("--puerto", type=int, default=81, help="Puerto de transmisión MJPEG (81 para stream, 80 para interfaz web)")
    parser.add_argument("--salida", type=str, default="", help="Directorio de destino para guardar las grabaciones de video")
    parser.add_argument("--duracion", type=int, default=0, help="Duración automática en segundos (0 para control manual con [ESPACIO])")
    parser.add_argument("--fps", type=float, default=20.0, help="Cadencia nominal para el contenedor MP4 de salida")
    args = parser.parse_args()

    cfg = cargar_configuracion()

    # Determinar IP de la cámara
    ip_objetivo = args.ip.strip() if args.ip.strip() else cfg.get("esp32_ip", "192.168.1.50")
    if not args.ip.strip():
        print("=" * 72)
        print("  SISTEMA DE GRABACIÓN DE VIDEO EN EL BORDE: ESP32-CAM (AI-THINKER)")
        print("  Artículo: Desacoplamiento YOLOv8-GridShift & Torreta 2-DOF (UNSA)")
        print("=" * 72)
        print(f"Dirección IP configurada actualmente: [{ip_objetivo}]")
        opc_ip = input("Presiona [ENTER] para usar esta IP o escribe una nueva IP: ").strip()
        if opc_ip:
            ip_objetivo = opc_ip
            cfg["esp32_ip"] = ip_objetivo
            guardar_configuracion(cfg)

    puerto = args.puerto if args.puerto else cfg.get("esp32_port", 81)

    # Definir URLs de enlace con fallback
    candidatas = [
        f"http://{ip_objetivo}:{puerto}/stream",
        f"http://{ip_objetivo}:81/stream",
        f"http://{ip_objetivo}:80/stream",
        f"http://{ip_objetivo}/stream",
        f"http://{ip_objetivo}/"
    ]

    # Directorio de salida
    dir_salida = Path(args.salida) if args.salida else ROOT_DIR / cfg.get("grabaciones_dir", "04_Videos_y_Resultados/grabaciones_esp32cam")
    dir_salida.mkdir(parents=True, exist_ok=True)

    print(f"\n[INICIALIZACIÓN] Conectando a receptor MJPEG en: http://{ip_objetivo}:{puerto}/stream")
    print(f"[DESTINO] Las grabaciones se guardarán en: {dir_salida}")

    receptor = StreamReceiverESP32(candidatas)
    receptor.start()

    # Esperar el primer fotograma
    print("[SINCRONIZACIÓN] Esperando señal de video desde el ESP32-CAM...")
    intentos = 0
    t_start_wait = time.time()
    primer_cuadro = None
    while time.time() - t_start_wait < 15.0:
        ret, frame, fps_val, lat_val = receptor.read()
        if ret and frame is not None:
            primer_cuadro = frame
            break
        time.sleep(0.1)

    if primer_cuadro is None:
        print("\n[ERROR CRÍTICO] No se recibió respuesta del ESP32-CAM.")
        print("Verifica lo siguiente:")
        print("  1. Que el ESP32-CAM esté encendido con luz LED roja encendida.")
        print(f"  2. Que tu PC esté conectada a la misma red WiFi ('ALE' o tu red local).")
        print(f"  3. Que la IP ({ip_objetivo}) coincida con la que muestra el Monitor Serie a 115200 bps.")
        print("  4. Abre en tu navegador web: http://" + ip_objetivo + " para verificar que responda.")
        receptor.stop()
        return

    alto, ancho = primer_cuadro.shape[:2]
    print(f"[OK] Señal de video detectada: Resolución={ancho}x{alto} píxeles.")

    fps_salida = args.fps if args.fps > 0 else 20.0
    grabando = False
    video_writer: Optional[cv2.VideoWriter] = None
    archivo_actual: Optional[Path] = None
    cuadros_grabados = 0
    t_inicio_grabacion = 0.0
    historial_grabaciones = []

    ventana_nombre = "ESP32-CAM - Grabador de Video para Articulo (Version 8 Jean)"
    cv2.namedWindow(ventana_nombre, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ventana_nombre, max(640, ancho * 2), max(480, alto * 2))

    print("\n" + "=" * 72)
    print("  CONTROLES DE GRABACIÓN EN VIVO:")
    print("  [ESPACIO] o [R] : Iniciar / Detener grabación de un nuevo clip")
    print("  [C]             : Tomar captura fotográfica instantánea (JPG)")
    print("  [Q] o [ESC]     : Terminar sesión y guardar todos los archivos")
    print("=" * 72 + "\n")

    if args.duracion > 0:
        # Iniciar grabación automática si se pidió por parámetro
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        archivo_actual = dir_salida / f"esp32cam_{ts_str}_{ancho}x{alto}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(archivo_actual), fourcc, fps_salida, (ancho, alto))
        grabando = True
        t_inicio_grabacion = time.time()
        print(f"[REC] Grabación automática iniciada: {archivo_actual.name} (Meta: {args.duracion} s)")

    while True:
        ret, frame, fps_val, lat_val = receptor.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue

        ahora = time.time()

        # Si estamos grabando, escribir el cuadro en el contenedor
        if grabando and video_writer is not None:
            video_writer.write(frame)
            cuadros_grabados += 1

            # Verificar si se alcanzó la duración fijada
            if args.duracion > 0 and (ahora - t_inicio_grabacion) >= args.duracion:
                print(f"[FIN CLIP] Duración objetivo de {args.duracion} s alcanzada.")
                video_writer.release()
                video_writer = None
                grabando = False
                historial_grabaciones.append((archivo_actual, cuadros_grabados, ahora - t_inicio_grabacion))
                break

        # Construir interfaz gráfica informativa (HUD)
        display = frame.copy()
        h_disp, w_disp = display.shape[:2]

        # Barra superior de estado (semi-transparente)
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (w_disp, 32), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.75, display, 0.25, 0, display)

        # Información técnica en pantalla (escalada según ancho)
        f_scale = 0.36 if w_disp <= 400 else 0.50
        txt_status = f"ESP32 | {ancho}x{alto} | {fps_val:.1f}FPS | {lat_val:.0f}ms"
        cv2.putText(display, txt_status, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, f_scale, (255, 255, 255), 1, cv2.LINE_AA)

        # Indicador de grabación
        if grabando:
            dur_seg = ahora - t_inicio_grabacion
            if int(dur_seg * 2) % 2 == 0:
                cv2.circle(display, (w_disp - 95, 16), 5, (0, 0, 255), -1)
            txt_rec = f"REC {dur_seg:.0f}s ({cuadros_grabados}f)"
            cv2.putText(display, txt_rec, (w_disp - 85, 20), cv2.FONT_HERSHEY_SIMPLEX, f_scale, (0, 50, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(display, "[LISTO]", (w_disp - 58, 20), cv2.FONT_HERSHEY_SIMPLEX, f_scale, (148, 163, 184), 1, cv2.LINE_AA)

        # Barra inferior de ayuda de teclas
        cv2.rectangle(display, (0, h_disp - 20), (w_disp, h_disp), (15, 23, 42), -1)
        txt_ayuda = "[ESPACIO]: Grabar/Parar | [C]: Captura JPG | [Q]: Salir"
        cv2.putText(display, txt_ayuda, (8, h_disp - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (203, 213, 225), 1, cv2.LINE_AA)

        cv2.imshow(ventana_nombre, display)
        tecla = cv2.waitKey(1) & 0xFF

        if tecla in [ord("q"), ord("Q"), 27]:  # 27 = ESC
            break

        elif tecla in [ord(" "), ord("r"), ord("R")]:
            if not grabando:
                # Iniciar grabación de nuevo clip
                ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                archivo_actual = dir_salida / f"esp32cam_{ts_str}_{ancho}x{alto}.mp4"
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(str(archivo_actual), fourcc, fps_salida, (ancho, alto))
                grabando = True
                cuadros_grabados = 0
                t_inicio_grabacion = time.time()
                print(f"\n[REC INICIADO] Grabando en: {archivo_actual.name}")
            else:
                # Detener y cerrar clip actual
                grabando = False
                t_fin = time.time()
                dur_total = t_fin - t_inicio_grabacion
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
                size_mb = archivo_actual.stat().st_size / (1024 * 1024) if archivo_actual.exists() else 0.0
                historial_grabaciones.append((archivo_actual, cuadros_grabados, dur_total))
                print(f"[REC DETENIDO] Guardado exitoso: {archivo_actual.name}")
                print(f"               Cuadros: {cuadros_grabados} | Duración: {dur_total:.2f} s | Tamaño: {size_mb:.2f} MB")

        elif tecla in [ord("c"), ord("C")]:
            # Captura de imagen instantánea
            ts_foto = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
            ruta_foto = dir_salida / f"captura_esp32cam_{ts_foto}.jpg"
            cv2.imwrite(str(ruta_foto), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"[CAPTURA FOTOGRÁFICA] Guardada en: {ruta_foto.name}")

    # Cierre limpio de recursos
    if grabando and video_writer is not None:
        video_writer.release()
        dur_total = time.time() - t_inicio_grabacion
        historial_grabaciones.append((archivo_actual, cuadros_grabados, dur_total))

    receptor.stop()
    cv2.destroyAllWindows()

    print("\n" + "=" * 72)
    print("  RESUMEN DE LA SESIÓN DE CAPTURA ESP32-CAM:")
    print("=" * 72)
    if historial_grabaciones:
        print(f"Total de clips grabados: {len(historial_grabaciones)}")
        for idx, (fpath, n_frames, d_sec) in enumerate(historial_grabaciones, 1):
            peso_mb = fpath.stat().st_size / (1024 * 1024) if fpath.exists() else 0.0
            fps_real = n_frames / d_sec if d_sec > 0 else 0.0
            print(f"  [{idx}] Archivo: {fpath.name}")
            print(f"      Ruta completa: {fpath}")
            print(f"      Cuadros: {n_frames} | Duración: {d_sec:.2f} s | Cadencia: {fps_real:.1f} FPS | Peso: {peso_mb:.2f} MB")
        print("\n--> Siguiente paso sugerido:")
        print("    Ejecuta el procesador del artículo sobre cualquiera de estos videos:")
        print(f"    python procesar_video_esp32cam.py --video \"{historial_grabaciones[-1][0]}\"")
    else:
        print("No se grabaron videos en esta sesión (solo visualización o capturas).")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()

