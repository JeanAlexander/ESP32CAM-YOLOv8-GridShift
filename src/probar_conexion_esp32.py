# -*- coding: utf-8 -*-
"""
probar_conexion_esp32.py
========================
Script de diagnóstico rápido para verificar el enlace con el ESP32-CAM (192.168.4.1).
"""

import sys
import time
import urllib.request
import cv2
import numpy as np

IP = "192.168.4.1"
URLS = [
    f"http://{IP}:81/stream",
    f"http://{IP}:80/stream",
    f"http://{IP}/stream",
    f"http://{IP}/"
]

print("=" * 60)
print(f" DIAGNÓSTICO DE ENLACE ESP32-CAM ({IP})")
print("=" * 60)

conectado = False
for url in URLS:
    print(f"Probando endpoint: {url} ...", end=" ")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        stream = urllib.request.urlopen(req, timeout=3.0)
        buf = b""
        t0 = time.time()
        while time.time() - t0 < 3.0:
            chunk = stream.read(4096)
            if not chunk:
                break
            buf += chunk
            a = buf.find(b"\xff\xd8")
            b = buf.find(b"\xff\xd9")
            if a != -1 and b != -1:
                jpg = buf[a:b+2]
                img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    h, w = img.shape[:2]
                    print(f"¡CONECTADO CON ÉXITO! [Resolución: {w}x{h}]")
                    conectado = True
                    break
        stream.close()
        if conectado:
            break
    except Exception as e:
        print(f"Falla ({e})")

print("=" * 60)
if conectado:
    print("--> El ESP32-CAM está transmitiendo correctamente.")
    print("    Ya puedes ejecutar 'EJECUTAR_PIPELINE_ESP32CAM.bat' para grabar y procesar.")
else:
    print("--> No se pudo recibir fotogramas.")
    print("    Verifica que tu PC esté conectada al WiFi del ESP32 y que el navegador")
    print(f"    pueda abrir http://{IP}/")
print("=" * 60)

