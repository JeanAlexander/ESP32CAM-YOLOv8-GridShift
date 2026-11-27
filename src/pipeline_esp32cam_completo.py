# -*- coding: utf-8 -*-
"""
pipeline_esp32cam_completo.py
=============================
Consola Maestra de Automatización para ESP32-CAM (Versión 8 Jean).
Permite ejecutar el ciclo completo de captura, procesamiento híbrido y generación
de datos empíricos para el Artículo de Investigación Científica (UNSA).
"""

import os
import sys
import json
import subprocess
from pathlib import Path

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


def cargar_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "esp32_ip": "192.168.4.1",
        "esp32_port": 81,
        "k_desacoplamiento": 5,
        "grabaciones_dir": "04_Videos_y_Resultados/grabaciones_esp32cam",
        "resultados_dir": "04_Videos_y_Resultados/resultados_esp32cam_articulo"
    }


def guardar_config(cfg: dict):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def menu_principal():
    while True:
        cfg = cargar_config()
        ip_actual = cfg.get("esp32_ip", "192.168.1.50")
        k_val = cfg.get("k_desacoplamiento", 5)
        dir_grab = ROOT_DIR / cfg.get("grabaciones_dir", "04_Videos_y_Resultados/grabaciones_esp32cam")
        dir_res = ROOT_DIR / cfg.get("resultados_dir", "04_Videos_y_Resultados/resultados_esp32cam_articulo")

        n_videos = len(list(dir_grab.glob("*.mp4"))) if dir_grab.exists() else 0
        n_res = len(list(dir_res.glob("*.mp4"))) if dir_res.exists() else 0

        print("\n" + "═" * 76)
        print("   SISTEMA INTEGRADO ESP32-CAM + PIPELINE HÍBRIDO (VERSIÓN 8 JEAN)")
        print("   Universidad Nacional de San Agustín de Arequipa (UNSA) - 2026")
        print("═" * 76)
        print(f" • IP ESP32-CAM actual: http://{ip_actual}:81/stream")
        print(f" • Desacoplamiento temporal: K={k_val} (20% YOLOv8n / 80% GridShift O(Nc))")
        print(f" • Videos grabados disponibles: {n_videos} en '{dir_grab.name}/'")
        print(f" • Experimentos procesados:     {n_res} en '{dir_res.name}/'")
        print("─" * 76)
        print(" [1] GRABAR nuevo video desde el ESP32-CAM (en vivo -> archivo MP4)")
        print(" [2] PROCESAR el ÚLTIMO video grabado con el Algoritmo del Artículo (K=5)")
        print(" [3] PROCESAR un video específico (con dibujo interactivo de zona con mouse)")
        print(" [4] PROCESAMIENTO EN VIVO directo desde el ESP32-CAM (HUD en tiempo real)")
        print(" [5] CAMBIAR IP del ESP32-CAM o ajustar parámetros (K, confianza)")
        print(" [6] ABRIR carpeta de grabaciones y reportes generados")
        print(" [0] Salir")
        print("═" * 76)

        opc = input(" Selecciona una opción [0-6]: ").strip()

        if opc == "1":
            # Grabar video
            cmd = [sys.executable, str(SCRIPT_DIR / "grabar_esp32cam.py"), "--ip", ip_actual]
            subprocess.run(cmd)

        elif opc == "2":
            # Procesar último video
            cmd = [sys.executable, str(SCRIPT_DIR / "procesar_video_esp32cam.py"), "--k", str(k_val)]
            subprocess.run(cmd)

        elif opc == "3":
            # Procesar video con selección y mouse
            if not dir_grab.exists() or n_videos == 0:
                print(f"\n[AVISO] No hay videos en '{dir_grab.name}'. Primero graba un video con la opción [1].")
                input("\nPresiona [ENTER] para volver al menú...")
                continue

            videos = sorted(list(dir_grab.glob("*.mp4")), key=os.path.getmtime, reverse=True)
            print("\nVideos grabados disponibles:")
            for idx, v in enumerate(videos, 1):
                peso_mb = v.stat().st_size / (1024 * 1024)
                print(f"  [{idx}] {v.name} ({peso_mb:.2f} MB)")
            
            sel = input(f"Elige el número de video [1-{len(videos)}] (o ENTER para el primero): ").strip()
            v_elegido = videos[0]
            if sel.isdigit() and 1 <= int(sel) <= len(videos):
                v_elegido = videos[int(sel) - 1]

            dibujar = input("¿Deseas dibujar la zona perimétrica con el mouse? (s/n, ENTER=s): ").strip().lower()
            flags = ["--video", str(v_elegido), "--k", str(k_val)]
            if dibujar != "n":
                flags.append("--dibujar_zona")

            cmd = [sys.executable, str(SCRIPT_DIR / "procesar_video_esp32cam.py")] + flags
            subprocess.run(cmd)

        elif opc == "4":
            # En vivo
            url_stream = f"http://{ip_actual}:81/stream"
            print(f"\n[EN VIVO] Conectando motor híbrido directamente a: {url_stream} ...")
            script_vivo = ROOT_DIR / "02_Codigo_y_Pipeline" / "nucleo" / "vigilancia_en_vivo.py"
            if script_vivo.exists():
                cmd = [sys.executable, str(script_vivo), "--fuente", url_stream, "--k", str(k_val), "--dibujar_zona"]
                subprocess.run(cmd)
            else:
                print("[AVISO] Script 'vigilancia_en_vivo.py' no encontrado. Se procesará vía grabación.")

        elif opc == "5":
            # Cambiar configuración
            print("\n" + "─" * 60)
            print(f"IP actual: [{ip_actual}]")
            nueva_ip = input("Nueva IP del ESP32-CAM (o ENTER para mantener): ").strip()
            if nueva_ip:
                cfg["esp32_ip"] = nueva_ip
                cfg["stream_url"] = f"http://{nueva_ip}:81/stream"

            print(f"Factor K actual: [{k_val}]")
            nuevo_k = input("Nuevo factor K de desacoplamiento (ej. 3, 5, 7): ").strip()
            if nuevo_k.isdigit() and int(nuevo_k) >= 1:
                cfg["k_desacoplamiento"] = int(nuevo_k)

            guardar_config(cfg)
            print("[OK] Configuración actualizada correctamente.")
            input("\nPresiona [ENTER] para continuar...")

        elif opc == "6":
            # Abrir carpetas en explorador de Windows
            dir_grab.mkdir(parents=True, exist_ok=True)
            dir_res.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(str(dir_res))
                os.startfile(str(dir_grab))
            else:
                print(f"Ruta de grabaciones: {dir_grab}")
                print(f"Ruta de resultados:  {dir_res}")

        elif opc == "0":
            print("\nSaliendo del pipeline. ¡Éxitos con tu artículo!")
            break

        else:
            print("[OPCIÓN NO VÁLIDA]")


if __name__ == "__main__":
    menu_principal()

