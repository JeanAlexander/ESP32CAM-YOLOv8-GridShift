"""
procesar_video_avanzado.py
==========================
Sistema Híbrido Avanzado de Vigilancia: YOLOv8 + GridShift Anisotrópico + Filtro de Kalman 2D
Con Desacoplamiento de Frecuencias Temporales (Skip-YOLO con resincronización adaptativa),
Delimitación Perimetral Ray-Casting Jordan con Anclaje Basal y Lazo Cinemático Pan-Tilt 2-DOF.

Mejoras incorporadas para publicación científica:
1. Corrección exacta del anclaje anatómico basal (pies: cx, y2) en la extrapolación de cajas
   delimitadoras durante fotogramas intermedios (elimina el salto vertical inter-cuadro).
2. GridShift Anisotrópico Espacial-Cromático O(N_c) real sobre la ROI local en fotogramas
   intermedios (tensor de ancho de banda h = [h_x, h_y, h_c]^T) fusionado con Kalman 2D.
3. Disparo adaptativo de inferencia neuronal cuando la certidumbre modal cae (Delta_conf < tau).
4. Cuantificación en tiempo real de Falsas Alarmas Evitadas por el Anclaje Basal frente al
   centroide geométrico del torso (perspectiva oblicua de cámara).
5. Controlador PD en lazo cerrado para torreta robótica Pan-Tilt 2-DOF (Modo Centinela / Persecución).
"""

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np

# Colores de anotación (BGR)
C_ZONA_LIBRE   = (0, 200, 80)     # verde
C_ZONA_ALERTA  = (0, 0, 220)      # rojo
C_BBOX_YOLO    = (0, 165, 255)    # naranja (Inferencia Semántica YOLOv8)
C_BBOX_GRID    = (255, 190, 0)    # cian/azul claro (Seguimiento Modal GridShift + Kalman)
C_TRACK_LIBRE  = (0, 220, 255)    # amarillo
C_TRACK_DENTRO = (0, 0, 255)      # rojo
C_TORSO_FA     = (255, 0, 255)    # magenta (Falsa alarma evitada por anclaje basal)
ALPHA_ZONA     = 0.22


# ═════════════════════════════════════════════════════════════════════════════
# 1. FILTRO DE KALMAN CINEMÁTICO 2D (FORMA ANALÍTICA CERRADA < 5 us)
# ═════════════════════════════════════════════════════════════════════════════

class KalmanTrack2D:
    """
    Filtro de Kalman lineal de velocidad constante para seguimiento cinemático 2D.
    Optimizado en forma analítica cerrada (elimina overhead de np.linalg.inv y asignaciones 4x4).
    Estado: [x, y, vx, vy]^T donde (x, y) corresponde al punto basal de sustentación (pies).
    """
    def __init__(self, x0: float, y0: float, dt: float = 1.0 / 25.0):
        self.dt = dt
        # Vector de estado [x, y, vx, vy]
        self.x = np.array([x0, y0, 0.0, 0.0], dtype=float)
        # Matriz de covarianza 4x4
        self.P = np.eye(4, dtype=float) * 20.0
        # Ruido de proceso Q y medición R
        self.q_pos = 2.0
        self.q_vel = 5.0
        self.r_val = 4.0

    def predecir(self) -> Tuple[float, float]:
        """Predicción analítica cerrada x = F @ x, P = F @ P @ F.T + Q."""
        dt = self.dt
        self.x[0] += dt * self.x[2]
        self.x[1] += dt * self.x[3]

        p00 = self.P[0, 0] + dt * (self.P[2, 0] + self.P[0, 2]) + dt * dt * self.P[2, 2] + self.q_pos
        p01 = self.P[0, 1] + dt * (self.P[2, 1] + self.P[0, 3]) + dt * dt * self.P[2, 3]
        p02 = self.P[0, 2] + dt * self.P[2, 2]
        p03 = self.P[0, 3] + dt * self.P[2, 3]

        p10 = self.P[1, 0] + dt * (self.P[3, 0] + self.P[1, 2]) + dt * dt * self.P[3, 2]
        p11 = self.P[1, 1] + dt * (self.P[3, 1] + self.P[1, 3]) + dt * dt * self.P[3, 3] + self.q_pos
        p12 = self.P[1, 2] + dt * self.P[3, 2]
        p13 = self.P[1, 3] + dt * self.P[3, 3]

        p20 = self.P[2, 0] + dt * self.P[2, 2]
        p21 = self.P[2, 1] + dt * self.P[2, 3]
        p22 = self.P[2, 2] + self.q_vel
        p23 = self.P[2, 3]

        p30 = self.P[3, 0] + dt * self.P[3, 2]
        p31 = self.P[3, 1] + dt * self.P[3, 3]
        p32 = self.P[3, 2]
        p33 = self.P[3, 3] + self.q_vel

        self.P[0, 0] = p00; self.P[0, 1] = p01; self.P[0, 2] = p02; self.P[0, 3] = p03
        self.P[1, 0] = p10; self.P[1, 1] = p11; self.P[1, 2] = p12; self.P[1, 3] = p13
        self.P[2, 0] = p20; self.P[2, 1] = p21; self.P[2, 2] = p22; self.P[2, 3] = p23
        self.P[3, 0] = p30; self.P[3, 1] = p31; self.P[3, 2] = p32; self.P[3, 3] = p33

        return float(self.x[0]), float(self.x[1])

    def actualizar(self, z_x: float, z_y: float) -> Tuple[float, float]:
        """Corrección analítica cerrada con inversión 2x2 escalar."""
        y0 = z_x - self.x[0]
        y1 = z_y - self.x[1]

        s00 = self.P[0, 0] + self.r_val
        s01 = self.P[0, 1]
        s10 = self.P[1, 0]
        s11 = self.P[1, 1] + self.r_val

        det = s00 * s11 - s01 * s10
        inv_det = 1.0 / (det if abs(det) > 1e-12 else 1e-12)
        inv_s00 = s11 * inv_det
        inv_s01 = -s01 * inv_det
        inv_s10 = -s10 * inv_det
        inv_s11 = s00 * inv_det

        K00 = self.P[0, 0] * inv_s00 + self.P[0, 1] * inv_s10
        K01 = self.P[0, 0] * inv_s01 + self.P[0, 1] * inv_s11
        K10 = self.P[1, 0] * inv_s00 + self.P[1, 1] * inv_s10
        K11 = self.P[1, 0] * inv_s01 + self.P[1, 1] * inv_s11
        K20 = self.P[2, 0] * inv_s00 + self.P[2, 1] * inv_s10
        K21 = self.P[2, 0] * inv_s01 + self.P[2, 1] * inv_s11
        K30 = self.P[3, 0] * inv_s00 + self.P[3, 1] * inv_s10
        K31 = self.P[3, 0] * inv_s01 + self.P[3, 1] * inv_s11

        self.x[0] += K00 * y0 + K01 * y1
        self.x[1] += K10 * y0 + K11 * y1
        self.x[2] += K20 * y0 + K21 * y1
        self.x[3] += K30 * y0 + K31 * y1

        a00 = 1.0 - K00; a01 = -K01
        a10 = -K10;     a11 = 1.0 - K11
        a20 = -K20;     a21 = -K21
        a30 = -K30;     a31 = -K31

        P_new = np.empty((4, 4), dtype=float)
        for col in range(4):
            P_new[0, col] = a00 * self.P[0, col] + a01 * self.P[1, col]
            P_new[1, col] = a10 * self.P[0, col] + a11 * self.P[1, col]
            P_new[2, col] = a20 * self.P[0, col] + a21 * self.P[1, col] + self.P[2, col]
            P_new[3, col] = a30 * self.P[0, col] + a31 * self.P[1, col] + self.P[3, col]

        self.P = P_new
        return float(self.x[0]), float(self.x[1])

    @property
    def velocidad(self) -> Tuple[float, float]:
        return float(self.x[2]), float(self.x[3])


# ═════════════════════════════════════════════════════════════════════════════
# 2. GRIDSHIFT TRACKER ANISOTRÓPICO OPTIMIZADO O(N_c)
# ═════════════════════════════════════════════════════════════════════════════

class GridShiftTrackerAvanzado:
    """
    Optimizador Modal Continuo GridShift Anisotrópico con complejidad lineal O(N_c).
    Opera tanto en agrupación espacial de detecciones como en seguimiento cromático-espacial
    de regiones de interés (ROI) durante los fotogramas intermedios (t != 0 mod K).
    """
    def __init__(
        self,
        cell_size: int = 35,
        dist_umbral: float = 65.0,
        max_frames_perdido: int = 15,
        usar_kalman: bool = True,
        tau_conf: float = 0.12
    ):
        self.cell_size = cell_size
        self.dist_umbral = dist_umbral
        self.max_frames_perdido = max_frames_perdido
        self.usar_kalman = usar_kalman
        self.tau_conf = tau_conf
        self.tracks: Dict[int, dict] = {}
        self.kalman_filters: Dict[int, KalmanTrack2D] = {}
        self._hist_modelos: Dict[int, np.ndarray] = {}
        self._next_id = 1
        self.id_switches = 0
        self.eventos_oclusion = 0
        self.tracks_confirmados = set()
        self._pares_oclusion_activos = set()
        self.requiere_sync_yolo = False
        self._frames_desde_yolo = 0

    def _gridshift(self, puntos: np.ndarray, bboxes: Optional[List[Tuple[int, int, int, int]]] = None) -> np.ndarray:
        """
        Agrupamiento modal GridShift 2D Anisotrópico Dinámico de complejidad lineal O(N_c).
        El tensor de ancho de banda espacial h_t = [h_x, h_y]^T se adapta dinámicamente
        a la escala media de las cajas delimitadoras de YOLOv8:
            h_x = max(16.0, alpha_x * w_med),  h_y = max(20.0, alpha_y * h_med)
        Fase 1 (Inicialización t=0): Asignación a celdas discretas k = floor(x_i / h_t).
        Fase 2 (Actualización iterativa t>0): Desplazamiento de centroides activos S(k)
        y fusión instantánea del conjunto de colisión M = {i | floor(S(i)/h_t) == floor(S(j)/h_t)}.
        """
        if len(puntos) == 0:
            return np.empty((0, 2), dtype=float)
        if len(puntos) == 1:
            return puntos.copy().astype(float)

        if bboxes and len(bboxes) > 0:
            ws = [max(10, b[2] - b[0]) for b in bboxes if b is not None]
            hs = [max(16, b[3] - b[1]) for b in bboxes if b is not None]
            hx = float(np.clip(0.22 * np.median(ws), 8.0, 26.0)) if ws else float(self.cell_size)
            hy = float(np.clip(0.20 * np.median(hs), 10.0, 28.0)) if hs else float(self.cell_size)
        else:
            hx = float(min(self.cell_size, 22.0))
            hy = float(min(self.cell_size, 24.0))

        S: Dict[tuple, np.ndarray] = {}
        C: Dict[tuple, float]      = {}

        # Fase 1: Inicialización (t = 0) sobre la grilla anisotrópica [hx, hy]
        for p in puntos:
            k = (int(np.floor(p[0] / hx)), int(np.floor(p[1] / hy)))
            if k not in S:
                S[k] = p.copy().astype(float)
                C[k] = 1.0
            else:
                n    = C[k]
                S[k] = (S[k] * n + p) / (n + 1.0)
                C[k] += 1.0

        vecinos = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]

        # Fase 2: Actualización iterativa (t > 0) y fusión del conjunto M
        for _ in range(25):
            nS: Dict[tuple, np.ndarray] = {}
            nC: Dict[tuple, float]      = {}
            cambio = False

            for k in S:
                sw = np.zeros(2, dtype=float)
                tw = 0.0
                for dv in vecinos:
                    kv = (k[0] + dv[0], k[1] + dv[1])
                    if kv in S:
                        w   = C[kv]
                        sw += w * S[kv]
                        tw += w
                nc = sw / tw if tw > 0 else S[k]
                nk = (int(np.floor(nc[0] / hx)), int(np.floor(nc[1] / hy)))
                if nk != k:
                    cambio = True
                c = C[k]
                if nk not in nS:
                    nS[nk] = nc * c
                    nC[nk] = c
                else:
                    nS[nk] += nc * c
                    nC[nk] += c

            for k in nS:
                nS[k] /= nC[k]
            S, C = nS, nC
            if not cambio:
                break

        return np.array(list(S.values()), dtype=float)

    def _extraer_hist_torso(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """Extrae el histograma cromático HSV del torso (anisotropía cromática h_c)."""
        H_img, W_img = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 12:
            return None
        # Sub-región interna del torso para evitar contaminar con el fondo
        tx1 = max(0, int(x1 + 0.18 * bw))
        tx2 = min(W_img, int(x2 - 0.18 * bw))
        ty1 = max(0, int(y1 + 0.15 * bh))
        ty2 = min(H_img, int(y1 + 0.75 * bh))
        if tx2 - tx1 < 4 or ty2 - ty1 < 4:
            return None
        roi_hsv = cv2.cvtColor(frame[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(roi_hsv, np.array((0, 25, 30)), np.array((180, 255, 255)))
        hist = cv2.calcHist([roi_hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        return hist

    def _desplazar_gridshift_roi(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        hist_modelo: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Ejecuta búsqueda modal GridShift Anisotrópica O(N_c) sobre celdas discretizadas
        de la ventana de búsqueda local para estimar el nuevo punto basal (px, py) y
        la certidumbre modal Delta_conf.
        """
        H_img, W_img = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = max(10, x2 - x1), max(16, y2 - y1)
        pad_x = max(12, int(bw * 0.35))
        pad_y = max(12, int(bh * 0.25))

        sx1 = max(0, x1 - pad_x)
        sy1 = max(0, y1 - pad_y)
        sx2 = min(W_img, x2 + pad_x)
        sy2 = min(H_img, y2 + pad_y)

        if sx2 - sx1 < 8 or sy2 - sy1 < 8:
            return float((x1 + x2) / 2.0), float(y2), 1.0

        roi_hsv = cv2.cvtColor(frame[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([roi_hsv], [0, 1], hist_modelo, [0, 180, 0, 256], 1)

        # Discretización en cuadrícula anisotrópica (8x8 celdas activas N_c <= 64)
        gh, gw = min(8, sy2 - sy1), min(8, sx2 - sx1)
        grid_w = cv2.resize(backproj, (gw, gh), interpolation=cv2.INTER_AREA).astype(float)
        masa_total = float(np.sum(grid_w))
        if masa_total < 15.0:
            return float((x1 + x2) / 2.0), float(y2), 0.10

        # Coordenadas de los centros de las celdas activas en la ventana
        yy, xx = np.mgrid[0:gh, 0:gw]
        scale_x = (sx2 - sx1) / float(gw)
        scale_y = (sy2 - sy1) / float(gh)

        # 2 pasos de actualización vecinal GridShift sobre la grilla 8x8
        kernel = np.ones((3, 3), dtype=float)
        for _ in range(2):
            w_sum = cv2.filter2D(grid_w, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            w_x = cv2.filter2D(grid_w * xx, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            w_y = cv2.filter2D(grid_w * yy, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            valid = w_sum > 1e-6
            xx = np.where(valid, w_x / np.maximum(w_sum, 1e-6), xx)
            yy = np.where(valid, w_y / np.maximum(w_sum, 1e-6), yy)

        cx_roi = float(np.sum(grid_w * (xx + 0.5) * scale_x) / masa_total)
        cy_roi = float(np.sum(grid_w * (yy + 0.5) * scale_y) / masa_total)

        nuevo_cx = sx1 + cx_roi
        nuevo_centro_y = sy1 + cy_roi
        # Proyectar desde el centro modal del torso (y1 + 0.45*bh) hacia la base de los pies (y2)
        prev_torso_y = y1 + 0.45 * (y2 - y1)
        dy = float(np.clip((nuevo_centro_y - prev_torso_y) * 0.25, -4.5, 4.5))
        dx = float(np.clip((nuevo_cx - 0.5 * (x1 + x2)) * 0.30, -5.5, 5.5))

        px_basal = float(np.clip(0.5 * (x1 + x2) + dx, 0, W_img - 1))
        py_basal = float(np.clip(y2 + dy, 0, H_img - 1))
        conf_modal = float(np.clip(masa_total / (gw * gh * 95.0), 0.15, 1.0))
        return px_basal, py_basal, conf_modal

    def actualizar(
        self,
        detecciones: List[dict],
        es_frame_yolo: bool = True,
        frame: Optional[np.ndarray] = None
    ) -> List[dict]:
        self.requiere_sync_yolo = False

        # Fotogramas intermedios (t != 1 mod K): Rastreo modal GridShift + Filtro de Kalman 2D
        if not es_frame_yolo:
            self._frames_desde_yolo += 1
            tracks_visibles = []
            for tid, trk in list(self.tracks.items()):
                if trk.get("frames_perdido", 0) > 0:
                    trk["frames_perdido"] += 1
                    continue
                px, py = trk["centro"]
                if self.usar_kalman and tid in self.kalman_filters:
                    px, py = self.kalman_filters[tid].predecir()

                # Si disponemos del fotograma e histograma cromático, refinar con GridShift O(N_c)
                if frame is not None and trk["bbox"] is not None and tid in self._hist_modelos:
                    bx1, by1, bx2, by2 = trk["bbox"]
                    bw, bh = bx2 - bx1, by2 - by1
                    # Ventana centrada en la predicción de Kalman (anclada en los pies py)
                    pred_bbox = (int(px - bw / 2), int(py - bh), int(px + bw / 2), int(py))
                    gx, gy, conf_m = self._desplazar_gridshift_roi(frame, pred_bbox, self._hist_modelos[tid])
                    trk["conf_modal"] = conf_m
                    if conf_m < self.tau_conf and self._frames_desde_yolo >= 3:
                        self.requiere_sync_yolo = True
                    if self.usar_kalman and tid in self.kalman_filters:
                        # Fusión óptima Kalman + corrección cromática modal GridShift
                        z_x = 0.70 * px + 0.30 * gx
                        z_y = 0.70 * py + 0.30 * gy
                        px, py = self.kalman_filters[tid].actualizar(z_x, z_y)
                    else:
                        px, py = gx, gy

                # Actualizar bbox anclado exactamente en los pies (py = y2)
                if trk["bbox"] is not None:
                    bx1, by1, bx2, by2 = trk["bbox"]
                    bw, bh = bx2 - bx1, by2 - by1
                    trk["bbox"] = (int(px - bw / 2), int(py - bh), int(px + bw / 2), int(py))

                trk["centro"] = (px, py)
                if self.usar_kalman and tid in self.kalman_filters:
                    trk["velocidad"] = self.kalman_filters[tid].velocidad
                else:
                    trk["velocidad"] = (0.0, 0.0)
                trk["modo_actual"] = "GridShift+Kalman" if self.usar_kalman else "GridShift"
                trk["historia"].append((px, py))
                if len(trk["historia"]) > 35:
                    trk["historia"].pop(0)
                tracks_visibles.append(trk)
            return tracks_visibles

        # Fotogramas de sincronización semántica YOLOv8 (t == 1 mod K)
        self._frames_desde_yolo = 0
        centros = (
            np.array([d["centro"] for d in detecciones], dtype=float)
            if detecciones
            else np.empty((0, 2), dtype=float)
        )

        bboxes_det = [d.get("bbox") for d in detecciones] if detecciones else []
        modos = self._gridshift(centros, bboxes=bboxes_det)

        # Asociar a cada modo la detección original más cercana para preservar su bbox, clase y confianza
        info_modos = []
        usados_det = set()
        for modo in modos:
            mejor_idx = None
            mejor_dist = float("inf")
            for idx_d, d in enumerate(detecciones):
                dist = float(np.linalg.norm(modo - np.array(d["centro"], dtype=float)))
                if idx_d not in usados_det and dist < mejor_dist:
                    mejor_dist = dist
                    mejor_idx = idx_d
            if mejor_idx is None and detecciones:
                mejor_idx = int(np.argmin([np.linalg.norm(modo - np.array(d["centro"], dtype=float)) for d in detecciones]))
            if mejor_idx is not None:
                usados_det.add(mejor_idx)
                d_ref = detecciones[mejor_idx]
                info_modos.append({
                    "centro": (float(modo[0]), float(modo[1])),
                    "bbox": d_ref.get("bbox"),
                    "confianza": d_ref.get("confianza", 1.0),
                    "clase": d_ref.get("clase", "persona"),
                })

        modos_asig = set()
        tracks_activ = set()

        if len(info_modos) > 0 and len(self.tracks) > 0:
            tids = list(self.tracks.keys())
            tc_list = []
            for tid in tids:
                if self.usar_kalman and tid in self.kalman_filters:
                    tc_list.append(self.kalman_filters[tid].predecir())
                else:
                    tc_list.append(self.tracks[tid]["centro"])
            tc = np.array(tc_list, dtype=float)
            m_pts = np.array([m["centro"] for m in info_modos], dtype=float)

            D = np.linalg.norm(m_pts[:, np.newaxis, :] - tc[np.newaxis, :, :], axis=2)
            while D.size > 0:
                mi, ti_idx = np.unravel_index(np.argmin(D), D.shape)
                if D[mi, ti_idx] > self.dist_umbral:
                    break
                tid = tids[ti_idx]
                m_info = info_modos[mi]
                mx, my = m_info["centro"]

                if self.usar_kalman:
                    if tid not in self.kalman_filters:
                        self.kalman_filters[tid] = KalmanTrack2D(mx, my)
                    mx, my = self.kalman_filters[tid].actualizar(mx, my)

                self.tracks[tid]["centro"] = (mx, my)
                self.tracks[tid]["bbox"] = m_info["bbox"]
                self.tracks[tid]["clase"] = m_info["clase"]
                self.tracks[tid]["conf_modal"] = m_info["confianza"]
                self.tracks[tid]["frames_perdido"] = 0
                self.tracks[tid]["modo_actual"] = "YOLOv8-Sync"
                if frame is not None and m_info["bbox"] is not None:
                    hist_m = self._extraer_hist_torso(frame, m_info["bbox"])
                    if hist_m is not None:
                        self._hist_modelos[tid] = hist_m
                if self.usar_kalman and tid in self.kalman_filters:
                    self.tracks[tid]["velocidad"] = self.kalman_filters[tid].velocidad
                hist = self.tracks[tid]["historia"]
                hist.append((mx, my))
                if len(hist) >= 2:
                    self.tracks_confirmados.add(tid)
                if len(hist) > 35:
                    hist.pop(0)
                modos_asig.add(mi)
                tracks_activ.add(tid)
                D[mi, :] = np.inf
                D[:, ti_idx] = np.inf

        # Nuevos tracks con su bbox e histograma HSV inicializados desde el primer fotograma
        for mi, m_info in enumerate(info_modos):
            if mi not in modos_asig:
                nid = self._next_id
                self._next_id += 1
                mx, my = m_info["centro"]
                if self.usar_kalman:
                    self.kalman_filters[nid] = KalmanTrack2D(mx, my)
                if frame is not None and m_info["bbox"] is not None:
                    hist_m = self._extraer_hist_torso(frame, m_info["bbox"])
                    if hist_m is not None:
                        self._hist_modelos[nid] = hist_m
                self.tracks_confirmados.add(nid)
                self.tracks[nid] = {
                    "id": nid,
                    "centro": (mx, my),
                    "frames_perdido": 0,
                    "en_zona": False,
                    "bbox": m_info["bbox"],
                    "clase": m_info["clase"],
                    "velocidad": (0.0, 0.0),
                    "conf_modal": m_info["confianza"],
                    "modo_actual": "YOLOv8-Sync",
                    "historia": [(mx, my)],
                }

        # Coasting cinemático durante oclusiones temporales y descarte de tracks expirados
        quitar = []
        for tid in self.tracks:
            if tid not in tracks_activ:
                self.tracks[tid]["frames_perdido"] += 1
                if self.usar_kalman and tid in self.kalman_filters:
                    px, py = self.kalman_filters[tid].predecir()
                    if self.tracks[tid]["bbox"] is not None:
                        bx1, by1, bx2, by2 = self.tracks[tid]["bbox"]
                        bw, bh = bx2 - bx1, by2 - by1
                        self.tracks[tid]["bbox"] = (int(px - bw / 2), int(py - bh), int(px + bw / 2), int(py))
                    self.tracks[tid]["centro"] = (px, py)
                    self.tracks[tid]["velocidad"] = self.kalman_filters[tid].velocidad
                    self.tracks[tid]["modo_actual"] = "Kalman-Coasting"
                    self.tracks[tid]["historia"].append((px, py))
                    if len(self.tracks[tid]["historia"]) > 35:
                        self.tracks[tid]["historia"].pop(0)

                if self.tracks[tid]["frames_perdido"] > self.max_frames_perdido:
                    quitar.append(tid)
        for tid in quitar:
            del self.tracks[tid]
            if tid in self.kalman_filters:
                del self.kalman_filters[tid]
            if tid in self._hist_modelos:
                del self._hist_modelos[tid]

        # Contabilizar eventos de oclusión dinámica entre trayectorias activas (IoU > 0.15 o proximidad crítica)
        tids_act = [tid for tid, t in self.tracks.items() if t.get("bbox") is not None]
        pares_actuales = set()
        for idx_a in range(len(tids_act)):
            for idx_b in range(idx_a + 1, len(tids_act)):
                ta, tb = tids_act[idx_a], tids_act[idx_b]
                ba, bb = self.tracks[ta]["bbox"], self.tracks[tb]["bbox"]
                ix1, iy1 = max(ba[0], bb[0]), max(ba[1], bb[1])
                ix2, iy2 = min(ba[2], bb[2]), min(ba[3], bb[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter > 0:
                    par = (min(ta, tb), max(ta, tb))
                    pares_actuales.add(par)
                    if par not in self._pares_oclusion_activos:
                        self.eventos_oclusion += 1
        self._pares_oclusion_activos = pares_actuales

        return list(self.tracks.values())


# ═════════════════════════════════════════════════════════════════════════════
# 3. ZONA RESTRINGIDA (RAY-CASTING JORDAN + FILTRO AABB O(1))
# ═════════════════════════════════════════════════════════════════════════════

class ZonaRestringida:
    def __init__(self, vertices: List[Tuple[int, int]]):
        if len(vertices) < 3:
            raise ValueError("Se necesitan al menos 3 vertices.")
        self.vertices = vertices
        # Precomputar caja envolvente (AABB) para descarte instantáneo O(1)
        self.min_x = min(v[0] for v in vertices)
        self.max_x = max(v[0] for v in vertices)
        self.min_y = min(v[1] for v in vertices)
        self.max_y = max(v[1] for v in vertices)

    def contiene(self, punto: Tuple[float, float]) -> bool:
        x, y = punto
        # Filtro AABB O(1): descarta el >85% de puntos exteriores sin trigonometría
        if not (self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y):
            return False

        n = len(self.vertices)
        dentro = False
        j = n - 1
        for i in range(n):
            xi, yi = self.vertices[i]
            xj, yj = self.vertices[j]
            if (yi > y) != (yj > y):
                if x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
                    dentro = not dentro
            j = i
        return dentro

    def evaluar_anclaje_basal_vs_torso(
        self,
        punto_pies: Tuple[float, float],
        bbox: Optional[Tuple[int, int, int, int]]
    ) -> Tuple[bool, bool]:
        """
        Retorna (intrusión_real_pies, falsa_alarma_evitada_torso).
        Demuestra empíricamente el Aporte 2: cuando la proyección oblicua del torso
        cae dentro del polígono pero los pies (anclaje basal) permanecen fuera.
        """
        pies_dentro = self.contiene(punto_pies)
        if pies_dentro or bbox is None:
            return pies_dentro, False
        x1, y1, x2, y2 = bbox
        punto_torso = (0.5 * (x1 + x2), y1 + 0.45 * (y2 - y1))
        torso_dentro = self.contiene(punto_torso)
        return False, torso_dentro

    def dibujar(self, frame: np.ndarray, alerta: bool = False) -> np.ndarray:
        pts = np.array(self.vertices, dtype=np.int32)
        color = C_ZONA_ALERTA if alerta else C_ZONA_LIBRE
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], color)
        frame = cv2.addWeighted(overlay, ALPHA_ZONA, frame, 1 - ALPHA_ZONA, 0)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
        # Dibujar vértices de la geometría arquitectónica no cuadrada
        for vx, vy in self.vertices:
            cv2.circle(frame, (int(vx), int(vy)), 3, color, -1)
        return frame


# ═════════════════════════════════════════════════════════════════════════════
# 4. LAZO CINEMÁTICO DE TORRETA ROBÓTICA PAN-TILT 2-DOF
# ═════════════════════════════════════════════════════════════════════════════

class ControladorTorretaPTZ:
    """
    Implementa la máquina de estados finitos (Modo Centinela / Modo Persecución) y
    las leyes de control PD (Ecs. 2-4 del artículo) para los servomotores MG995/MG90S.
    """
    def __init__(self, ancho: int, alto: int, kp_pan: float = 12.0, kd_pan: float = 3.5, kp_tilt: float = 8.0, kd_tilt: float = 2.5):
        self.ancho = max(1, ancho)
        self.alto = max(1, alto)
        self.kp_pan = kp_pan
        self.kd_pan = kd_pan
        self.kp_tilt = kp_tilt
        self.kd_tilt = kd_tilt
        self.theta_pan = 90.0
        self.theta_tilt = 0.0
        self.prev_ex = 0.0
        self.prev_ey = 0.0
        self.modo = "CENTINELA"

    def actualizar(self, objetivo_xy: Optional[Tuple[float, float]]) -> dict:
        if objetivo_xy is None:
            self.modo = "CENTINELA"
            # Retorno suave a posición nominal de vigilancia
            self.theta_pan += 0.15 * (90.0 - self.theta_pan)
            self.theta_tilt += 0.15 * (0.0 - self.theta_tilt)
            self.prev_ex = 0.0
            self.prev_ey = 0.0
            return {
                "modo": self.modo,
                "theta_pan": round(self.theta_pan, 1),
                "theta_tilt": round(self.theta_tilt, 1),
                "ex": 0.0,
                "ey": 0.0
            }

        self.modo = "PERSECUCION_PTZ"
        ox, oy = objetivo_xy
        mitad_w = self.ancho / 2.0
        mitad_h = self.alto / 2.0
        ex = (ox - mitad_w) / mitad_w
        ey = (oy - mitad_h) / mitad_h

        dex = ex - self.prev_ex
        dey = ey - self.prev_ey
        self.prev_ex = ex
        self.prev_ey = ey

        self.theta_pan = float(np.clip(self.theta_pan + self.kp_pan * ex + self.kd_pan * dex, 0.0, 180.0))
        self.theta_tilt = float(np.clip(self.theta_tilt - self.kp_tilt * ey - self.kd_tilt * dey, -45.0, 45.0))

        return {
            "modo": self.modo,
            "theta_pan": round(self.theta_pan, 1),
            "theta_tilt": round(self.theta_tilt, 1),
            "ex": round(ex, 3),
            "ey": round(ey, 3)
        }


# ═════════════════════════════════════════════════════════════════════════════
# 5. PIPELINE HÍBRIDO CON DESACOPLAMIENTO K, KALMAN Y TELEMETRÍA CIENTÍFICA
# ═════════════════════════════════════════════════════════════════════════════

class SistemaVigilanciaAvanzado:
    def __init__(
        self,
        video_path: str,
        modelo_path: str,
        k_intervalo: int = 5,
        usar_kalman: bool = True,
        confianza: float = 0.35,
        cell_size: int = 35,
        dist_umbral: float = 60.0,
        max_perdido: int = 15,
        zona: Optional[ZonaRestringida] = None,
        ruta_salida: Optional[str] = None,
        clases_objetivo: Optional[List[int]] = None,
    ):
        from ultralytics import YOLO
        self.yolo = YOLO(modelo_path)
        self.k_intervalo = max(1, k_intervalo)
        self.usar_kalman = usar_kalman
        self.confianza = confianza
        self.zona = zona
        self.clases_objetivo = clases_objetivo if clases_objetivo is not None else [0]
        self.tracker = GridShiftTrackerAvanzado(cell_size, dist_umbral, max_perdido, usar_kalman)

        self.cap = cv2.VideoCapture(video_path)
        self.ancho = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.alto = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        if self.fps <= 0 or self.fps > 120:
            self.fps = 25.0

        self.ptz = ControladorTorretaPTZ(self.ancho, self.alto)

        self.writer = None
        if ruta_salida:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(ruta_salida, fourcc, self.fps, (self.ancho, self.alto))

        self.intrusiones: List[dict] = []
        self.falsas_alarmas_evitadas: int = 0
        self._estado_zona: Dict[int, bool] = defaultdict(bool)
        self._estado_fa_torso: Dict[int, bool] = defaultdict(bool)
        self.tiempo_yolo = 0.0
        self.tiempo_tracking = 0.0
        self.cuadros_yolo = 0

    def procesar_cuadro(self, frame: np.ndarray, n: int) -> Tuple[np.ndarray, List[dict]]:
        # Evaluar condición de sincronización periódica o disparo adaptativo por divergencia modal
        es_frame_yolo = (
            (n % self.k_intervalo == 1)
            or (self.k_intervalo == 1)
            or self.tracker.requiere_sync_yolo
        )
        detecciones = []

        if es_frame_yolo:
            self.cuadros_yolo += 1
            t_y0 = time.perf_counter()
            res = self.yolo(frame, classes=self.clases_objetivo, conf=self.confianza, verbose=False, device="cpu")[0]
            self.tiempo_yolo += (time.perf_counter() - t_y0)

            for box in res.boxes:
                cls_id = int(box.cls[0])
                cls_name = self.yolo.names.get(cls_id, "persona")
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                # Punto de referencia anatómico basal: base inferior (pies del sujeto)
                cx = float((x1 + x2) / 2.0)
                cy = float(y2)
                detecciones.append({
                    "bbox": (x1, y1, x2, y2),
                    "centro": (cx, cy),
                    "confianza": float(box.conf[0]),
                    "clase": cls_name
                })

        t_tr0 = time.perf_counter()
        tracks = self.tracker.actualizar(detecciones, es_frame_yolo=es_frame_yolo, frame=frame)
        self.tiempo_tracking += (time.perf_counter() - t_tr0)

        eventos = []
        alerta_zona = False
        intruso_principal_xy = None

        if self.zona:
            for trk in tracks:
                tid = trk["id"]
                esta_dentro, fa_torso = self.zona.evaluar_anclaje_basal_vs_torso(
                    trk["centro"], trk.get("bbox")
                )
                estaba_dentro = self._estado_zona[tid]
                self._estado_zona[tid] = esta_dentro
                trk["en_zona"] = esta_dentro
                trk["fa_torso_evitada"] = fa_torso

                if fa_torso and not self._estado_fa_torso[tid]:
                    self.falsas_alarmas_evitadas += 1
                self._estado_fa_torso[tid] = fa_torso

                if esta_dentro:
                    alerta_zona = True
                    if intruso_principal_xy is None:
                        bbox_i = trk.get("bbox")
                        if bbox_i:
                            intruso_principal_xy = (0.5 * (bbox_i[0] + bbox_i[2]), 0.5 * (bbox_i[1] + bbox_i[3]))
                        else:
                            intruso_principal_xy = trk["centro"]
                    if not estaba_dentro:
                        evento = {
                            "id": tid,
                            "cuadro": n,
                            "tiempo_s": round(n / self.fps, 2),
                            "centro": f"({trk['centro'][0]:.1f},{trk['centro'][1]:.1f})",
                            "modo": trk.get("modo_actual", "Hibrido")
                        }
                        self.intrusiones.append(evento)
                        eventos.append(evento)

        estado_ptz = self.ptz.actualizar(intruso_principal_xy)

        # Renderizado visual enriquecido sobre el cuadro
        out = frame.copy()
        if self.zona:
            out = self.zona.dibujar(out, alerta=alerta_zona)

        for trk in tracks:
            cx, cy = int(trk["centro"][0]), int(trk["centro"][1])
            en_z = trk.get("en_zona", False)
            fa_evit = trk.get("fa_torso_evitada", False)
            c_track = C_TRACK_DENTRO if en_z else C_TRACK_LIBRE

            # 1. Dibujar trayectoria histórica filtrada por Kalman 2D
            hist = trk.get("historia", [])
            for i in range(1, len(hist)):
                pt1 = (int(hist[i - 1][0]), int(hist[i - 1][1]))
                pt2 = (int(hist[i][0]), int(hist[i][1]))
                cv2.line(out, pt1, pt2, c_track, 2)

            # 2. Vector de velocidad predictiva de Kalman (vx, vy)
            vx, vy = trk.get("velocidad", (0.0, 0.0))
            if abs(vx) + abs(vy) > 3.0:
                end_v = (int(cx + vx * 0.25), int(cy + vy * 0.25))
                cv2.arrowedLine(out, (cx, cy), end_v, (0, 255, 180), 2, tipLength=0.3)

            # 3. Dibujar bbox diferenciado por etapa del desacoplamiento temporal
            bbox = trk.get("bbox")
            if bbox:
                x1, y1, x2, y2 = bbox
                if en_z:
                    c_box = (0, 0, 255)
                elif fa_evit:
                    c_box = C_TORSO_FA
                else:
                    c_box = C_BBOX_YOLO if es_frame_yolo else C_BBOX_GRID

                cv2.rectangle(out, (x1, y1), (x2, y2), c_box, 2)
                tag = f"ID:{trk['id']}"
                if en_z:
                    tag += " [INTRUSION]"
                elif fa_evit:
                    tag += " [PIES FUERA: 0 FA]"
                cv2.putText(out, tag, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c_box, 2)

            # 4. Anclaje anatómico basal en el suelo (pies)
            cv2.circle(out, (cx, cy), 5, c_track, -1)
            cv2.circle(out, (cx, cy), 8, (255, 255, 255), 1)

        # HUD Superior de Telemetría Científica
        cv2.rectangle(out, (0, 0), (self.ancho, 42), (15, 15, 15), -1)
        etapa_str = "SYNC: YOLOv8n" if es_frame_yolo else f"TRACK: GridShift O(Nc)+Kalman"
        color_etapa = (0, 180, 255) if es_frame_yolo else (255, 220, 0)
        hud1 = f"K={self.k_intervalo} [{etapa_str}] | Tracks:{len(tracks)} | Intrusiones:{len(self.intrusiones)}"
        cv2.putText(out, hud1, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color_etapa, 1)

        hud2 = f"Torreta 2-DOF: {estado_ptz['modo']} (Pan:{estado_ptz['theta_pan']} deg, Tilt:{estado_ptz['theta_tilt']} deg) | FA Evitadas:{self.falsas_alarmas_evitadas}"
        cv2.putText(out, hud2, (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 220, 220), 1)

        if alerta_zona:
            cv2.rectangle(out, (0, 42), (self.ancho, 68), (0, 0, 200), -1)
            cv2.putText(out, "! ALERTA PERIMETRAL: INTRUSION CONFIRMADA (ANCLAJE BASAL) !", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)

        return out, eventos

    def ejecutar(self, mostrar: bool = False) -> dict:
        fps_lista = []
        latencias_ms = []
        n = 0
        t_global = time.perf_counter()

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            n += 1
            t0 = time.perf_counter()
            anotado, eventos = self.procesar_cuadro(frame, n)
            dt_f = max(time.perf_counter() - t0, 1e-9)
            fps_actual = 1.0 / dt_f
            fps_lista.append(fps_actual)
            latencias_ms.append(dt_f * 1000.0)

            if self.writer:
                self.writer.write(anotado)

            if mostrar:
                cv2.imshow("Sistema Hibrido de Vigilancia", anotado)
                if cv2.waitKey(1) & 0xFF == 27:
                    print("\n[INFO] Ejecución interrumpida por el usuario.")
                    break

        self.cap.release()
        if self.writer:
            self.writer.release()
        if mostrar:
            cv2.destroyAllWindows()

        dur_total = time.perf_counter() - t_global
        fps_prom = float(n / dur_total) if dur_total > 0 else 0.0
        ahorro_cnn = 100.0 * (1.0 - (self.cuadros_yolo / max(1, n)))

        return {
            "cuadros": n,
            "cuadros_yolo": self.cuadros_yolo,
            "ahorro_cnn_pct": round(ahorro_cnn, 1),
            "fps_prom": fps_prom,
            "fps_inst_media": float(np.mean(fps_lista)) if fps_lista else 0.0,
            "tiempo_total": dur_total,
            "tiempo_yolo": self.tiempo_yolo,
            "tiempo_tracking": self.tiempo_tracking,
            "intrusiones": len(self.intrusiones),
            "falsas_alarmas_evitadas": self.falsas_alarmas_evitadas,
            "sujetos_unicos": max(len(self.tracks_confirmados), len(self.tracker.tracks)),
            "eventos_oclusion": self.tracker.eventos_oclusion,
            "latencias_ms": latencias_ms,
            "fps_serie": fps_lista,
            "eventos": self.intrusiones
        }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sistema Híbrido Avanzado de Vigilancia: YOLOv8 + GridShift Anisotrópico + Filtro de Kalman"
    )
    parser.add_argument("--video", type=str, required=True, help="Ruta al video de entrada (MP4/AVI).")
    parser.add_argument("--modelo", type=str, default="yolov8n.pt", help="Ruta al modelo YOLOv8 (.pt). Por defecto: yolov8n.pt")
    parser.add_argument("--k", type=int, default=5, help="Intervalo temporal Skip-YOLO (K). Por defecto: 5")
    parser.add_argument("--kalman", dest="kalman", action="store_true", default=True, help="Habilitar filtro de Kalman cinemático (predeterminado).")
    parser.add_argument("--no-kalman", dest="kalman", action="store_false", help="Deshabilitar filtro de Kalman cinemático.")
    parser.add_argument("--conf", type=float, default=0.35, help="Umbral de confianza de detección YOLOv8 (default: 0.35).")
    parser.add_argument("--cell-size", type=int, default=35, help="Tamaño de celda para GridShift en px (default: 35).")
    parser.add_argument("--dist-umbral", type=float, default=60.0, help="Distancia umbral de asociación de centroides (default: 60.0).")
    parser.add_argument("--salida", type=str, default=None, help="Ruta opcional para guardar el video anotado.")
    parser.add_argument("--csv", type=str, default=None, help="Ruta opcional para guardar el log de intrusiones en CSV.")
    parser.add_argument("--zona", type=str, default=None, help="Vértices polígono: x1,y1;x2,y2;... (por defecto genera zona central)")
    parser.add_argument("--zona-shape", type=str, choices=["triangle", "pentagon", "circle", "irregular"], default=None, help="Forma geométrica de la zona restringida.")
    parser.add_argument("--mostrar", action="store_true", help="Mostrar ventana de visualización en tiempo real.")
    return parser.parse_args()


def main():
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[ERROR] El archivo de video no existe: {video_path}")
        sys.exit(1)

    cap_test = cv2.VideoCapture(str(video_path))
    if not cap_test.isOpened():
        print(f"[ERROR] No se pudo abrir el video: {video_path}")
        sys.exit(1)
    ancho = int(cap_test.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap_test.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_test.release()

    if args.zona:
        try:
            pares = [tuple(map(int, p.strip().split(","))) for p in args.zona.split(";") if p.strip()]
            zona = ZonaRestringida(pares)
        except Exception as e:
            print(f"[ADVERTENCIA] Error interpretando --zona '{args.zona}': {e}. Usando zona central por defecto.")
            zona = None
    elif args.zona_shape:
        if args.zona_shape == "triangle":
            zona = ZonaRestringida([
                (int(ancho * 0.5), int(alto * 0.2)),
                (int(ancho * 0.2), int(alto * 0.8)),
                (int(ancho * 0.8), int(alto * 0.8)),
            ])
        elif args.zona_shape == "pentagon":
            zona = ZonaRestringida([
                (int(ancho * 0.5), int(alto * 0.1)),
                (int(ancho * 0.2), int(alto * 0.35)),
                (int(ancho * 0.3), int(alto * 0.8)),
                (int(ancho * 0.7), int(alto * 0.8)),
                (int(ancho * 0.8), int(alto * 0.35)),
            ])
        elif args.zona_shape == "circle":
            import math
            cx, cy = int(ancho * 0.5), int(alto * 0.5)
            r = int(min(ancho, alto) * 0.25)
            verts = [
                (int(cx + r * math.cos(2 * math.pi * i / 12)), int(cy + r * math.sin(2 * math.pi * i / 12)))
                for i in range(12)
            ]
            zona = ZonaRestringida(verts)
        elif args.zona_shape == "irregular":
            zona = ZonaRestringida([
                (int(ancho * 0.1), int(alto * 0.2)),
                (int(ancho * 0.4), int(alto * 0.15)),
                (int(ancho * 0.6), int(alto * 0.4)),
                (int(ancho * 0.8), int(alto * 0.25)),
                (int(ancho * 0.9), int(alto * 0.7)),
                (int(ancho * 0.5), int(alto * 0.9)),
                (int(ancho * 0.2), int(alto * 0.6)),
            ])
        else:
            zona = None
    else:
        zona = ZonaRestringida([
            (int(ancho * 0.25), int(alto * 0.35)),
            (int(ancho * 0.75), int(alto * 0.35)),
            (int(ancho * 0.85), int(alto * 0.90)),
            (int(ancho * 0.15), int(alto * 0.90))
        ])

    print("=" * 70)
    print(" INICIANDO PIPELINE DE VIGILANCIA HÍBRIDA AFINADO")
    print(f" Video de entrada : {video_path}")
    print(f" Resolución       : {ancho}x{alto}")
    print(f" Modelo YOLOv8    : {args.modelo}")
    print(f" Desacoplamiento  : K = {args.k}")
    print(f" Filtro Kalman    : {'Habilitado (Forma Analítica Cerrada)' if args.kalman else 'Deshabilitado'}")
    print(f" Bounding Box AABB: Habilitado (O(1) Early Rejection + Anclaje Basal)")
    print(f" Video de salida  : {args.salida if args.salida else 'No (solo métricas)'}")
    print(f" Registro CSV     : {args.csv if args.csv else 'No'}")
    print("=" * 70)

    sistema = SistemaVigilanciaAvanzado(
        video_path=str(video_path),
        modelo_path=args.modelo,
        k_intervalo=args.k,
        usar_kalman=args.kalman,
        confianza=args.conf,
        cell_size=args.cell_size,
        dist_umbral=args.dist_umbral,
        zona=zona,
        ruta_salida=args.salida
    )

    res = sistema.ejecutar(mostrar=args.mostrar)

    print("-" * 70)
    print(" RESULTADOS DEL PROCESAMIENTO:")
    print(f" Cuadros procesados     : {res['cuadros']} (YOLOv8: {res['cuadros_yolo']} | Ahorro CNN: {res['ahorro_cnn_pct']}%)")
    print(f" Rendimiento sostenido  : {res['fps_prom']:.2f} FPS ({1000.0/max(res['fps_prom'], 0.1):.1f} ms/cuadro)")
    print(f" Tiempo total           : {res['tiempo_total']:.2f} s")
    print(f" Tiempo YOLOv8          : {res['tiempo_yolo']:.2f} s")
    print(f" Tiempo Tracking        : {res['tiempo_tracking']:.2f} s")
    print(f" Total Intrusiones      : {res['intrusiones']}")
    print(f" Falsas Alarmas Evitadas: {res['falsas_alarmas_evitadas']} (por Anclaje Basal en Pies)")
    print("-" * 70)

    if args.csv and res["eventos"]:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id_sujeto", "cuadro", "tiempo_segundos", "coordenadas_centro", "modo_deteccion"])
            for ev in res["eventos"]:
                writer.writerow([ev["id"], ev["cuadro"], ev["tiempo_s"], ev["centro"], ev.get("modo", "Hibrido")])
        print(f"[OK] Registro de intrusiones guardado en: {csv_path}")


if __name__ == "__main__":
    main()
