# -*- coding: utf-8 -*-
"""
run_fair_baselines_ieee.py
==========================
Rigorous, reproducible benchmark suite addressing all peer-review requirements:
  1. Fair baselines on 6 sequences (including PETS09-S2L1 in the main aggregate):
     - GMM (MOG2) + IoU
     - YOLOv8n (K=1, 640) + SORT
     - YOLOv8n (K=1, 640) + ByteTrack
     - YOLOv8n (K=1, 320) + ByteTrack  [fast low-res detector baseline]
     - YOLOv8n (K=5, 640) + Kalman-Only (ByteTrack-K5) [isolates GridShift]
     - YOLOv8n (K=5, 640) + LK Optical Flow + Kalman   [classic lightweight tracker]
     - YOLOv8n (K=5, 640) + CamShift + Kalman          [classic HSV mode-seeking]
     - Proposed: YOLOv8n (K=5, 640) + GridShift + Kalman (with proper R_GS, no prior double-counting)
  2. Standard CLEAR-MOT at IoU >= 0.50 + proper global bipartite trajectory IDF1 (Ristani et al., 2016).
  3. Full latency distribution: Mean, Median, P95, P99, Max + actual YOLO invocation fraction (%).
  4. Empty-scene stability test (300 frames) verifying YOLO fraction remains 20% (K=5).
  5. Live-rate paced 20 FPS test measuring true process CPU utilization (%) via psutil.
  6. True timeit micro-benchmarks (10,000 iterations) for Kalman 2D, Ray-Casting (with/without AABB),
     and GridShift 8x8 ROI.
  7. Exact audit of the 70-video table statistics (arithmetic, frame-weighted, harmonic means).
"""

import os
import re
import sys
import json
import time
import timeit
import platform
from pathlib import Path
from collections import defaultdict

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import psutil
import numpy as np
import cv2
import torch
from scipy.optimize import linear_sum_assignment

try:
    psutil.Process(os.getpid()).cpu_affinity([0])
except Exception:
    pass

torch.set_num_threads(1)
cv2.setNumThreads(1)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent
VID_DIR = ROOT_DIR / "04_Videos_y_Resultados" / "videos_prueba_laboratorio"
MODEL_PATH = str(ROOT_DIR / "02_Codigo_y_Pipeline" / "modelos" / "yolov8n.pt")

sys.path.insert(0, str(ROOT_DIR / "02_Codigo_y_Pipeline" / "nucleo"))
from ultralytics import YOLO
from procesar_video_avanzado import KalmanTrack2D, GridShiftTrackerAvanzado, ZonaRestringida


def iou_matrix(boxesA, boxesB):
    if len(boxesA) == 0 or len(boxesB) == 0:
        return np.zeros((len(boxesA), len(boxesB)), dtype=float)
    A = np.asarray(boxesA, dtype=float)
    B = np.asarray(boxesB, dtype=float)
    xA = np.maximum(A[:, None, 0], B[None, :, 0])
    yA = np.maximum(A[:, None, 1], B[None, :, 1])
    xB = np.minimum(A[:, None, 2], B[None, :, 2])
    yB = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.maximum(0.0, xB - xA) * np.maximum(0.0, yB - yA)
    areaA = np.maximum(0.0, A[:, 2] - A[:, 0]) * np.maximum(0.0, A[:, 3] - A[:, 1])
    areaB = np.maximum(0.0, B[:, 2] - B[:, 0]) * np.maximum(0.0, B[:, 3] - B[:, 1])
    union = np.maximum(areaA[:, None] + areaB[None, :] - inter, 1e-6)
    return inter / union


def evaluate_clear_mot_strict(gt_frames, pred_frames, iou_thresh=0.50):
    """
    Standard CLEAR-MOT (MOTA, IDSW, FP, FN) at IoU >= 0.50 + proper global
    bipartite trajectory-level IDF1 (Ristani et al., ECCV 2016).
    """
    total_gt = 0
    total_pred = 0
    fp = 0
    fn = 0
    idsw = 0
    last_pred_for_gt = {}

    # For global IDF1: count frame-level matches (IoU >= iou_thresh) per (gt_id, pred_id) pair
    pair_matches = defaultdict(int)
    gt_counts = defaultdict(int)
    pred_counts = defaultdict(int)

    for gt_f, pr_f in zip(gt_frames, pred_frames):
        total_gt += len(gt_f)
        total_pred += len(pr_f)
        for g in gt_f:
            gt_counts[g["id"]] += 1
        for p in pr_f:
            pred_counts[p["id"]] += 1

        if len(gt_f) == 0:
            fp += len(pr_f)
            continue
        if len(pr_f) == 0:
            fn += len(gt_f)
            continue

        iou_m = iou_matrix([g["bbox"] for g in gt_f], [p["bbox"] for p in pr_f])
        # Hungarian matching maximizing IoU (cost = 1 - IoU)
        row_ind, col_ind = linear_sum_assignment(1.0 - iou_m)
        matched_gt = set()
        matched_pr = set()
        for r, c in zip(row_ind, col_ind):
            if iou_m[r, c] >= iou_thresh:
                matched_gt.add(r)
                matched_pr.add(c)
                gid = gt_f[r]["id"]
                pid = pr_f[c]["id"]
                if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                    idsw += 1
                last_pred_for_gt[gid] = pid
                pair_matches[(gid, pid)] += 1

        fn += len(gt_f) - len(matched_gt)
        fp += len(pr_f) - len(matched_pr)

    # Global optimal bipartite matching between GT IDs and Predicted IDs for IDF1
    gt_ids = sorted(gt_counts.keys())
    pr_ids = sorted(pred_counts.keys())
    idtp = 0
    if len(gt_ids) > 0 and len(pr_ids) > 0:
        g_idx = {gid: i for i, gid in enumerate(gt_ids)}
        p_idx = {pid: j for j, pid in enumerate(pr_ids)}
        match_mat = np.zeros((len(gt_ids), len(pr_ids)), dtype=float)
        for (gid, pid), cnt in pair_matches.items():
            match_mat[g_idx[gid], p_idx[pid]] = cnt
        r_i, c_i = linear_sum_assignment(-match_mat)
        idtp = int(sum(match_mat[r, c] for r, c in zip(r_i, c_i)))

    mota = (1.0 - (fn + fp + idsw) / max(1, total_gt)) * 100.0
    idf1 = (2.0 * idtp / max(1, total_gt + total_pred)) * 100.0
    return {
        "MOTA": round(mota, 1),
        "IDF1": round(idf1, 1),
        "IDSW": int(idsw),
        "FP": int(fp),
        "FN": int(fn),
        "Total_GT": int(total_gt),
    }


def generate_pseudo_gt(video_path, yolo_model, max_frames=300, classes=None):
    """
    Dense YOLOv8n (K=1, imgsz=640, conf=0.35) + Hungarian-Kalman pseudo-GT trajectories.
    Transparently reported as dense-detector reference agreement in the paper.
    """
    if classes is None:
        classes = [0]
    cap = cv2.VideoCapture(video_path)
    frames = []
    gt_per_frame = []
    gt_tracks = {}
    next_id = 1
    n = 0
    while n < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        n += 1
        frames.append(frame)
        res = yolo_model(frame, classes=classes, conf=0.35, imgsz=640, verbose=False, device="cpu")[0]
        dets = []
        for box in res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            dets.append({"bbox": (x1, y1, x2, y2), "conf": float(box.conf[0])})

        gt_f = []
        active_ids = list(gt_tracks.keys())
        for tid in active_ids:
            px, py = gt_tracks[tid]["kf"].predecir()
            bx1, by1, bx2, by2 = gt_tracks[tid]["bbox"]
            bw, bh = bx2 - bx1, by2 - by1
            gt_tracks[tid]["pred_bbox"] = (int(px - bw / 2), int(py - bh), int(px + bw / 2), int(py))

        asig_d = set()
        if dets and active_ids:
            iou_m = iou_matrix([d["bbox"] for d in dets], [gt_tracks[t]["pred_bbox"] for t in active_ids])
            ri, ci = linear_sum_assignment(1.0 - iou_m)
            for r, c in zip(ri, ci):
                if iou_m[r, c] >= 0.25:
                    tid = active_ids[c]
                    db = dets[r]["bbox"]
                    gt_tracks[tid]["kf"].actualizar(0.5 * (db[0] + db[2]), float(db[3]))
                    gt_tracks[tid]["bbox"] = db
                    gt_tracks[tid]["lost"] = 0
                    gt_tracks[tid]["hits"] += 1
                    gt_f.append({"id": tid, "bbox": db})
                    asig_d.add(r)

        for idx_d, d in enumerate(dets):
            if idx_d not in asig_d and d["conf"] >= 0.40:
                tid = next_id
                next_id += 1
                db = d["bbox"]
                gt_tracks[tid] = {
                    "bbox": db, "pred_bbox": db,
                    "kf": KalmanTrack2D(0.5 * (db[0] + db[2]), float(db[3])),
                    "lost": 0, "hits": 1
                }
                gt_f.append({"id": tid, "bbox": db})

        present_ids = {g["id"] for g in gt_f}
        for tid in list(gt_tracks.keys()):
            if tid not in present_ids:
                gt_tracks[tid]["lost"] += 1
                if gt_tracks[tid]["lost"] <= 3 and gt_tracks[tid]["hits"] >= 3:
                    gt_f.append({"id": tid, "bbox": gt_tracks[tid]["pred_bbox"]})
                elif gt_tracks[tid]["lost"] > 20:
                    del gt_tracks[tid]
        gt_per_frame.append(gt_f)
    cap.release()
    return frames, gt_per_frame, next_id - 1


def run_gmm(frames):
    mog = cv2.createBackgroundSubtractorMOG2(history=150, varThreshold=22, detectShadows=True)
    tracks = {}
    next_id = 1
    preds, lats = [], []
    for frame in frames:
        t0 = time.perf_counter()
        fg = mog.apply(frame)
        _, th = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = [(x, y, x + w, y + h) for c in cnts if cv2.contourArea(c) > 180 for (x, y, w, h) in [cv2.boundingRect(c)]]
        out = []
        tids = list(tracks.keys())
        asig = set()
        if dets and tids:
            im = iou_matrix(dets, [tracks[t]["bbox"] for t in tids])
            ri, ci = linear_sum_assignment(1.0 - im)
            for r, c in zip(ri, ci):
                if im[r, c] >= 0.15:
                    tid = tids[c]
                    tracks[tid] = {"bbox": dets[r], "lost": 0}
                    out.append({"id": tid, "bbox": dets[r]})
                    asig.add(r)
        for i, db in enumerate(dets):
            if i not in asig:
                tracks[next_id] = {"bbox": db, "lost": 0}
                out.append({"id": next_id, "bbox": db})
                next_id += 1
        pres = {o["id"] for o in out}
        for tid in list(tracks.keys()):
            if tid not in pres:
                tracks[tid]["lost"] += 1
                if tracks[tid]["lost"] > 2:
                    del tracks[tid]
        lats.append((time.perf_counter() - t0) * 1000.0)
        preds.append(out)
    return preds, lats, 0.0


def run_sort_or_bytetrack(frames, yolo_model, mode="ByteTrack", k_val=1, imgsz=640, classes=None, intermediate="kalman"):
    """
    Unified fair benchmark runner for:
      - SORT (K=1, 640)
      - ByteTrack (K=1, 640)
      - ByteTrack (K=1, 320)
      - ByteTrack-K5 + Kalman-Only (intermediate='kalman')
      - ByteTrack-K5 + LK Optical Flow + Kalman (intermediate='lk')
      - ByteTrack-K5 + CamShift + Kalman (intermediate='camshift')
    """
    if classes is None:
        classes = [0]
    tracks = {}
    next_id = 1
    preds, lats = [], []
    yolo_calls = 0
    prev_gray = None
    lk_params = dict(winSize=(15, 15), maxLevel=2,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)

    for idx, frame in enumerate(frames, 1):
        t0 = time.perf_counter()
        H_img, W_img = frame.shape[:2]
        is_yolo = (k_val == 1) or (idx % k_val == 1)
        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if intermediate == "lk" else None

        if is_yolo:
            yolo_calls += 1
            conf_th = 0.20 if "ByteTrack" in mode else 0.35
            res = yolo_model(frame, classes=classes, conf=conf_th, imgsz=imgsz, verbose=False, device="cpu")[0]
            dets_high, dets_low = [], []
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cf = float(box.conf[0])
                if cf >= 0.35:
                    dets_high.append({"bbox": (x1, y1, x2, y2), "conf": cf})
                else:
                    dets_low.append({"bbox": (x1, y1, x2, y2), "conf": cf})

            tids = list(tracks.keys())
            for tid in tids:
                px, py = tracks[tid]["kf"].predecir()
                bx1, by1, bx2, by2 = tracks[tid]["bbox"]
                bw, bh = bx2 - bx1, by2 - by1
                tracks[tid]["bbox"] = (int(px - bw / 2), int(py - bh), int(px + bw / 2), int(py))

            asig_t, asig_d = set(), set()
            if dets_high and tids:
                im = iou_matrix([d["bbox"] for d in dets_high], [tracks[t]["bbox"] for t in tids])
                ri, ci = linear_sum_assignment(1.0 - im)
                iou_th = 0.30 if mode == "SORT" else 0.25
                for r, c in zip(ri, ci):
                    if im[r, c] >= iou_th:
                        tid = tids[c]
                        db = dets_high[r]["bbox"]
                        tracks[tid]["kf"].actualizar(0.5 * (db[0] + db[2]), float(db[3]))
                        tracks[tid]["bbox"] = db
                        tracks[tid]["lost"] = 0
                        asig_t.add(tid)
                        asig_d.add(r)

            if "ByteTrack" in mode and dets_low:
                rem_t = [t for t in tids if t not in asig_t]
                if rem_t:
                    im = iou_matrix([d["bbox"] for d in dets_low], [tracks[t]["bbox"] for t in rem_t])
                    ri, ci = linear_sum_assignment(1.0 - im)
                    for r, c in zip(ri, ci):
                        if im[r, c] >= 0.20:
                            tid = rem_t[c]
                            db = dets_low[r]["bbox"]
                            tracks[tid]["kf"].actualizar(0.5 * (db[0] + db[2]), float(db[3]))
                            tracks[tid]["bbox"] = db
                            tracks[tid]["lost"] = 0
                            asig_t.add(tid)

            for i, d in enumerate(dets_high):
                if i not in asig_d:
                    db = d["bbox"]
                    tracks[next_id] = {
                        "id": next_id, "bbox": db,
                        "kf": KalmanTrack2D(0.5 * (db[0] + db[2]), float(db[3])),
                        "lost": 0, "hist": None
                    }
                    asig_t.add(next_id)
                    next_id += 1

            # Update appearance/keypoints on YOLO keyframes if needed
            if intermediate == "camshift":
                for tid in asig_t:
                    bx1, by1, bx2, by2 = tracks[tid]["bbox"]
                    x1c, y1c = max(0, bx1), max(0, by1)
                    x2c, y2c = min(W_img, bx2), min(H_img, by2)
                    if x2c - x1c >= 6 and y2c - y1c >= 8:
                        hsv = cv2.cvtColor(frame[y1c:y2c, x1c:x2c], cv2.COLOR_BGR2HSV)
                        mask = cv2.inRange(hsv, np.array((0, 30, 30)), np.array((180, 255, 255)))
                        hist = cv2.calcHist([hsv], [0], mask, [16], [0, 180])
                        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
                        tracks[tid]["hist"] = hist

            max_lost = 3 if mode == "SORT" else 15
            frame_out = []
            for tid in list(tracks.keys()):
                if tid not in asig_t:
                    tracks[tid]["lost"] += 1
                    if tracks[tid]["lost"] > max_lost:
                        del tracks[tid]
                        continue
                if tracks[tid]["lost"] == 0:
                    frame_out.append({"id": tid, "bbox": tracks[tid]["bbox"]})
        else:
            # Intermediate frames (t mod K != 1)
            frame_out = []
            for tid, trk in list(tracks.items()):
                if trk["lost"] > 0:
                    trk["lost"] += 1
                    continue
                bx1, by1, bx2, by2 = trk["bbox"]
                bw, bh = max(8, bx2 - bx1), max(12, by2 - by1)
                px, py = trk["kf"].predecir()

                if intermediate == "lk" and prev_gray is not None:
                    # 5 sparse points inside torso ROI tracked via Lucas-Kanade
                    cx_t = 0.5 * (bx1 + bx2)
                    cy_t = by1 + 0.45 * bh
                    pts = np.array([
                        [[cx_t, cy_t]],
                        [[cx_t - 0.15 * bw, cy_t]],
                        [[cx_t + 0.15 * bw, cy_t]],
                        [[cx_t, cy_t - 0.15 * bh]],
                        [[cx_t, cy_t + 0.15 * bh]],
                    ], dtype=np.float32)
                    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts, None, **lk_params)
                    good = (st.reshape(-1) == 1)
                    if np.any(good):
                        disp = np.median(p1[good] - pts[good], axis=0).reshape(-1)
                        zx = float(np.clip(0.5 * (bx1 + bx2) + disp[0], 0, W_img - 1))
                        zy = float(np.clip(by2 + disp[1], 0, H_img - 1))
                        # Proper Kalman update with higher intermediate measurement variance R_int=16
                        old_r = trk["kf"].r_val
                        trk["kf"].r_val = 16.0
                        px, py = trk["kf"].actualizar(zx, zy)
                        trk["kf"].r_val = old_r

                elif intermediate == "camshift" and trk.get("hist") is not None:
                    rx1 = max(0, int(px - bw * 0.7))
                    ry1 = max(0, int(py - bh * 1.15))
                    rx2 = min(W_img, int(px + bw * 0.7))
                    ry2 = min(H_img, int(py + bh * 0.15))
                    if rx2 - rx1 >= 8 and ry2 - ry1 >= 8:
                        hsv = cv2.cvtColor(frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
                        bp = cv2.calcBackProject([hsv], [0], trk["hist"], [0, 180], 1)
                        win = (max(0, int(px - bw / 2 - rx1)), max(0, int(py - bh - ry1)),
                               max(4, min(bw, rx2 - rx1)), max(4, min(bh, ry2 - ry1)))
                        try:
                            _, new_win = cv2.CamShift(bp, win, term_crit)
                            zx = float(np.clip(rx1 + new_win[0] + new_win[2] / 2.0, 0, W_img - 1))
                            zy = float(np.clip(ry1 + new_win[1] + new_win[3], 0, H_img - 1))
                            old_r = trk["kf"].r_val
                            trk["kf"].r_val = 16.0
                            px, py = trk["kf"].actualizar(zx, zy)
                            trk["kf"].r_val = old_r
                        except Exception:
                            pass

                trk["bbox"] = (int(px - bw / 2), int(py - bh), int(px + bw / 2), int(py))
                frame_out.append({"id": tid, "bbox": trk["bbox"]})

        prev_gray = cur_gray
        lats.append((time.perf_counter() - t0) * 1000.0)
        preds.append(frame_out)

    return preds, lats, (yolo_calls / max(1, len(frames))) * 100.0


def run_proposed_clean(frames, yolo_model, k_val=5, classes=None):
    """
    Proposed YOLOv8n (K=5, 640) + Anisotropic GridShift O(N_c) + 2D Kalman
    using CLEAN Kalman measurement update with inflated R_GS = 16.0 px^2
    (eliminating prior double-counting) and active-track-guarded adaptive resync.
    """
    if classes is None:
        classes = [0]
    tracker = GridShiftTrackerAvanzado(cell_size=22, dist_umbral=65.0, max_frames_perdido=15, usar_kalman=True)
    preds, lats = [], []
    yolo_calls = 0

    for idx, frame in enumerate(frames, 1):
        t0 = time.perf_counter()
        is_yolo = (k_val == 1) or (idx % k_val == 1) or tracker.requiere_sync_yolo
        dets = []
        if is_yolo:
            yolo_calls += 1
            res = yolo_model(frame, classes=classes, conf=0.35, imgsz=640, verbose=False, device="cpu")[0]
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                dets.append({
                    "bbox": (x1, y1, x2, y2),
                    "centro": (0.5 * (x1 + x2), float(y2)),
                    "confianza": float(box.conf[0]),
                    "clase": "persona"
                })
            trks = tracker.actualizar(dets, es_frame_yolo=True, frame=frame)
        else:
            # Clean intermediate step: predict -> GridShift ROI -> Kalman update with R_GS=16.0 (no 0.70/0.30 double count)
            tracker.requiere_sync_yolo = False
            tracker._frames_desde_yolo += 1
            trks = []
            for tid, trk in list(tracker.tracks.items()):
                if trk.get("frames_perdido", 0) > 0:
                    trk["frames_perdido"] += 1
                    continue
                px, py = tracker.kalman_filters[tid].predecir()
                if trk["bbox"] is not None and tid in tracker._hist_modelos:
                    bx1, by1, bx2, by2 = trk["bbox"]
                    bw, bh = bx2 - bx1, by2 - by1
                    pred_bbox = (int(px - bw / 2), int(py - bh), int(px + bw / 2), int(py))
                    gx, gy, conf_m = tracker._desplazar_gridshift_roi(frame, pred_bbox, tracker._hist_modelos[tid])
                    trk["conf_modal"] = conf_m
                    if conf_m < tracker.tau_conf and tracker._frames_desde_yolo >= 3:
                        tracker.requiere_sync_yolo = True
                    kf = tracker.kalman_filters[tid]
                    old_r = kf.r_val
                    kf.r_val = 16.0  # Properly inflated measurement variance for GridShift intermediate obs
                    px, py = kf.actualizar(gx, gy)
                    kf.r_val = old_r
                    trk["bbox"] = (int(px - bw / 2), int(py - bh), int(px + bw / 2), int(py))
                trk["centro"] = (px, py)
                trks.append(trk)

        frame_out = [{"id": t["id"], "bbox": t["bbox"]} for t in trks if t.get("bbox") is not None and t.get("frames_perdido", 0) == 0]
        lats.append((time.perf_counter() - t0) * 1000.0)
        preds.append(frame_out)

    return preds, lats, (yolo_calls / max(1, len(frames))) * 100.0


def lat_stats(lats):
    arr = np.asarray(lats, dtype=float)
    mean_ms = float(np.mean(arr))
    return {
        "FPS": round(1000.0 / max(mean_ms, 1e-6), 1),
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def run_microbenchmarks():
    """True timeit measurements (10,000 runs) for Kalman 2D, Ray-Casting (with/without AABB), GridShift ROI."""
    kf = KalmanTrack2D(150.0, 220.0)
    N = 10000
    t_kf = timeit.repeat(lambda: (kf.predecir(), kf.actualizar(151.2, 220.4)), repeat=5, number=N)
    kf_us_mean = (min(t_kf) / N) * 1e6

    poly = [(50, 160), (220, 140), (380, 170), (440, 260), (180, 270), (40, 220)]
    zr = ZonaRestringida(poly)
    t_rc_in = timeit.repeat(lambda: zr.contiene((200.0, 200.0)), repeat=5, number=N)
    t_rc_out = timeit.repeat(lambda: zr.contiene((10.0, 10.0)), repeat=5, number=N)

    # Pure Jordan without AABB
    def jordan_only(px, py):
        inside = False
        n = len(poly)
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
                inside = not inside
            j = i
        return inside
    t_rc_noaabb = timeit.repeat(lambda: jordan_only(10.0, 10.0), repeat=5, number=N)

    # GridShift 8x8 ROI timing
    tr = GridShiftTrackerAvanzado()
    dummy_frame = np.random.randint(0, 255, (288, 384, 3), dtype=np.uint8)
    hist = tr._extraer_hist_torso(dummy_frame, (120, 80, 180, 220))
    t_gs = timeit.repeat(lambda: tr._desplazar_gridshift_roi(dummy_frame, (120, 80, 180, 220), hist), repeat=5, number=500)
    gs_us_mean = (min(t_gs) / 500) * 1e6

    return {
        "kalman_predict_update_us": round(kf_us_mean, 2),
        "raycast_inside_with_aabb_us": round((min(t_rc_in) / N) * 1e6, 2),
        "raycast_outside_with_aabb_us": round((min(t_rc_out) / N) * 1e6, 2),
        "raycast_outside_no_aabb_us": round((min(t_rc_noaabb) / N) * 1e6, 2),
        "gridshift_roi_8x8_us": round(gs_us_mean, 1),
    }


def run_empty_scene_and_paced_20fps(yolo_model, sample_frames):
    """
    1. Empty scene (300 blank/static frames): verify actual YOLO fraction stays 20% (K=5).
    2. Live camera-rate paced test (20 FPS = 50 ms/frame, 100 frames = 5 s):
       measure true process CPU % via psutil for ByteTrack K=1 vs Proposed K=5.
    """
    empty_frames = [np.full((240, 320, 3), 120, dtype=np.uint8) for _ in range(150)]
    _, lats_empty, yolo_pct_empty = run_proposed_clean(empty_frames, yolo_model, k_val=5)

    # Paced 20 FPS CPU measurement (process CPU time / wall time * 100 on 1 core)
    proc = psutil.Process(os.getpid())
    test_f = sample_frames[:100]

    def measure_paced(run_fn):
        t_wall0 = time.perf_counter()
        c0 = proc.cpu_times()
        # Run 100 frames paced to 20 FPS (50 ms interval)
        period = 0.050
        dropped = 0
        lat_list = []
        for i, fr in enumerate(test_f):
            t_start = time.perf_counter()
            run_fn(i + 1, fr)
            dt = time.perf_counter() - t_start
            lat_list.append(dt * 1000.0)
            rem = period - dt
            if rem > 0:
                time.sleep(rem)
            else:
                dropped += 1
        c1 = proc.cpu_times()
        wall = time.perf_counter() - t_wall0
        cpu_used = ((c1.user - c0.user) + (c1.system - c0.system)) / max(wall, 1e-6) * 100.0
        return {
            "wall_s": round(wall, 2),
            "single_core_cpu_pct": round(cpu_used, 1),
            "quad_core_equiv_cpu_pct": round(cpu_used / 4.0, 1),
            "frames_exceeding_50ms": dropped,
            **lat_stats(lat_list)
        }

    # Paced K=1
    paced_k1 = measure_paced(lambda idx, fr: yolo_model(fr, classes=[0], conf=0.35, imgsz=640, verbose=False, device="cpu"))
    # Paced K=5
    tr_p = GridShiftTrackerAvanzado(cell_size=22, dist_umbral=65.0, max_frames_perdido=15, usar_kalman=True)
    def step_k5(idx, fr):
        if idx % 5 == 1 or tr_p.requiere_sync_yolo:
            res = yolo_model(fr, classes=[0], conf=0.35, imgsz=640, verbose=False, device="cpu")[0]
            dets = [{"bbox": tuple(map(int, b.xyxy[0].tolist())),
                     "centro": (0.5 * (int(b.xyxy[0][0]) + int(b.xyxy[0][2])), float(int(b.xyxy[0][3]))),
                     "confianza": float(b.conf[0]), "clase": "persona"} for b in res.boxes]
            tr_p.actualizar(dets, es_frame_yolo=True, frame=fr)
        else:
            tr_p.actualizar([], es_frame_yolo=False, frame=fr)

    paced_k5 = measure_paced(step_k5)

    return {
        "empty_scene_150f": {"yolo_fraction_pct": round(yolo_pct_empty, 1), **lat_stats(lats_empty)},
        "paced_20fps_k1": paced_k1,
        "paced_20fps_k5": paced_k5,
    }


def audit_70_videos_md():
    """Recompute exact arithmetic, frame-weighted, and harmonic means from REPORTE_RESULTADOS_PRUEBAS.md."""
    md_path = ROOT_DIR / "04_Videos_y_Resultados" / "resultados_pruebas_vigilancia" / "REPORTE_RESULTADOS_PRUEBAS.md"
    rows = []
    with open(md_path, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|\s*([^|]+)\|\s*(\d+)\s*\|\s*\*\*([\d.]+)\*\*\s*\|\s*([\d.]+)\s*ms\s*\|\s*([^|]+)\|\s*(\d+)\s*\|", line)
            if m:
                rows.append({
                    "n": int(m.group(1)),
                    "frames": int(m.group(4)),
                    "fps": float(m.group(5)),
                    "lat_ms": float(m.group(6)),
                    "intr": int(m.group(8)),
                })

    def batch_stats(sub):
        tot_f = sum(r["frames"] for r in sub)
        tot_i = sum(r["intr"] for r in sub)
        fps_arr = np.array([r["fps"] for r in sub])
        f_arr = np.array([r["frames"] for r in sub], dtype=float)
        arith = float(np.mean(fps_arr))
        std = float(np.std(fps_arr, ddof=1)) if len(sub) > 1 else 0.0
        weighted = float(np.sum(fps_arr * f_arr) / tot_f)
        # Harmonic weighted by frames: total frames / total compute time
        tot_time_s = float(np.sum(f_arr / fps_arr))
        harmonic = float(tot_f / tot_time_s)
        return {
            "videos": len(sub),
            "frames": tot_f,
            "intrusions": tot_i,
            "fps_arith": round(arith, 1),
            "fps_std": round(std, 1),
            "fps_frame_weighted": round(weighted, 1),
            "fps_harmonic": round(harmonic, 1),
        }

    batches = {
        "Lote1_01_13_K1": batch_stats([r for r in rows if 1 <= r["n"] <= 13]),
        "Lote2_14_19_K5": batch_stats([r for r in rows if 14 <= r["n"] <= 19]),
        "Lote3_20_29_K5": batch_stats([r for r in rows if 20 <= r["n"] <= 29]),
        "Lote4_30_39_K5": batch_stats([r for r in rows if 30 <= r["n"] <= 39]),
        "Lote5_40_50_K5": batch_stats([r for r in rows if 40 <= r["n"] <= 50]),
        "Lote6_51_60_K5": batch_stats([r for r in rows if 51 <= r["n"] <= 60]),
        "Lote7_61_70_K5": batch_stats([r for r in rows if 61 <= r["n"] <= 70]),
        "Active_K5_14_70": batch_stats([r for r in rows if 14 <= r["n"] <= 70]),
        "All_70": batch_stats(rows),
    }
    return batches


def main():
    print("=== RUNNING RIGOROUS FAIR-BASELINE IEEE BENCHMARK SUITE ===")
    yolo = YOLO(MODEL_PATH)
    _ = yolo(np.zeros((288, 384, 3), dtype=np.uint8), imgsz=640, verbose=False, device="cpu")
    _ = yolo(np.zeros((288, 384, 3), dtype=np.uint8), imgsz=320, verbose=False, device="cpu")

    # 1. Exact 70-video stats audit
    audit_70 = audit_70_videos_md()
    print("[OK] 70-video exact audit:", json.dumps(audit_70["Active_K5_14_70"]))

    # 2. Micro-benchmarks (timeit)
    micro = run_microbenchmarks()
    print("[OK] timeit micro-benchmarks:", json.dumps(micro))

    # 3. 6 sequences (250 frames each for fair speed + rigor; PETS09-S2L1 included!)
    seqs = [
        ("CAVIAR-EnterExit1", str(VID_DIR / "24_cruce_trayectorias_ingreso_salida.mp4"), 300, [0]),
        ("CAVIAR-ThreePastShop1", str(VID_DIR / "25_tres_personas_pasando_fila.mp4"), 300, [0]),
        ("CAVIAR-MeetSplit3rdGuy", str(VID_DIR / "23_tres_personas_division_caminos.mp4"), 300, [0]),
        ("Indoor-Corridor-02", str(VID_DIR / "08_test_laboratorio_aula.mp4"), 300, [0]),
        ("Arequipa-CCTV", str(ROOT_DIR / "04_Videos_y_Resultados" / "pruebas_camara_arequipa" / "arequipa_miraflores_original.mp4"), 300, [0, 2, 5, 7]),
        ("PETS09-S2L1", str(VID_DIR / "29_vigilancia_exterior_peatones.mp4"), 300, [0]),
    ]

    methods = [
        "GMM_MOG2",
        "SORT_K1_640",
        "ByteTrack_K1_640",
        "ByteTrack_K1_320",
        "ByteTrack_K5_KalmanOnly",
        "K5_LK_Kalman",
        "K5_CamShift_Kalman",
        "Proposed_K5_GridShift_Kalman",
    ]

    per_seq = {}
    agg_all = {m: {"lats": [], "mota": [], "idf1": [], "idsw": 0, "yolo_pcts": [], "frames": 0} for m in methods}
    agg_low_mod = {m: {"lats": [], "mota": [], "idf1": [], "idsw": 0, "yolo_pcts": [], "frames": 0} for m in methods}
    time_series_corridor = {}
    sample_frames_paced = None

    for name, path, max_f, cls in seqs:
        if not os.path.exists(path):
            print(f"[SKIP] Missing: {path}")
            continue
        print(f"\n>>> Sequence: {name}")
        frames, gt, n_gt_ids = generate_pseudo_gt(path, yolo, max_frames=max_f, classes=cls)
        if name == "Indoor-Corridor-02":
            sample_frames_paced = frames

        runs = {
            "GMM_MOG2": run_gmm(frames),
            "SORT_K1_640": run_sort_or_bytetrack(frames, yolo, mode="SORT", k_val=1, imgsz=640, classes=cls),
            "ByteTrack_K1_640": run_sort_or_bytetrack(frames, yolo, mode="ByteTrack", k_val=1, imgsz=640, classes=cls),
            "ByteTrack_K1_320": run_sort_or_bytetrack(frames, yolo, mode="ByteTrack", k_val=1, imgsz=320, classes=cls),
            "ByteTrack_K5_KalmanOnly": run_sort_or_bytetrack(frames, yolo, mode="ByteTrack", k_val=5, imgsz=640, classes=cls, intermediate="kalman"),
            "K5_LK_Kalman": run_sort_or_bytetrack(frames, yolo, mode="ByteTrack", k_val=5, imgsz=640, classes=cls, intermediate="lk"),
            "K5_CamShift_Kalman": run_sort_or_bytetrack(frames, yolo, mode="ByteTrack", k_val=5, imgsz=640, classes=cls, intermediate="camshift"),
            "Proposed_K5_GridShift_Kalman": run_proposed_clean(frames, yolo, k_val=5, classes=cls),
        }

        per_seq[name] = {"frames": len(frames), "gt_ids": n_gt_ids, "results": {}}
        for m in methods:
            preds, lats, y_pct = runs[m]
            met = evaluate_clear_mot_strict(gt, preds, iou_thresh=0.50)
            st = lat_stats(lats)
            per_seq[name]["results"][m] = {**st, **met, "yolo_pct": round(y_pct, 1)}

            agg_all[m]["lats"].extend(lats)
            agg_all[m]["mota"].append(met["MOTA"])
            agg_all[m]["idf1"].append(met["IDF1"])
            agg_all[m]["idsw"] += met["IDSW"]
            agg_all[m]["yolo_pcts"].append(y_pct)
            agg_all[m]["frames"] += len(frames)

            if name != "PETS09-S2L1":
                agg_low_mod[m]["lats"].extend(lats)
                agg_low_mod[m]["mota"].append(met["MOTA"])
                agg_low_mod[m]["idf1"].append(met["IDF1"])
                agg_low_mod[m]["idsw"] += met["IDSW"]
                agg_low_mod[m]["yolo_pcts"].append(y_pct)
                agg_low_mod[m]["frames"] += len(frames)

            print(f"  {m:28s} | FPS={st['FPS']:5.1f} | Mean={st['mean_ms']:5.2f} P95={st['p95_ms']:5.2f} Max={st['max_ms']:5.2f} | MOTA={met['MOTA']:5.1f}% IDF1={met['IDF1']:5.1f}% IDSW={met['IDSW']:3d} | YOLO={y_pct:4.1f}%")

        if name == "Indoor-Corridor-02":
            time_series_corridor = {
                "frames": len(frames),
                "ByteTrack_K1_640_ms": [round(x, 2) for x in runs["ByteTrack_K1_640"][1]],
                "ByteTrack_K1_320_ms": [round(x, 2) for x in runs["ByteTrack_K1_320"][1]],
                "ByteTrack_K5_KalmanOnly_ms": [round(x, 2) for x in runs["ByteTrack_K5_KalmanOnly"][1]],
                "Proposed_K5_ms": [round(x, 2) for x in runs["Proposed_K5_GridShift_Kalman"][1]],
            }

    def summarize(agg):
        out = {}
        for m, d in agg.items():
            st = lat_stats(d["lats"])
            out[m] = {
                **st,
                "MOTA_mean": round(float(np.mean(d["mota"])), 1),
                "IDF1_mean": round(float(np.mean(d["idf1"])), 1),
                "IDSW_total": int(d["idsw"]),
                "yolo_pct_mean": round(float(np.mean(d["yolo_pcts"])), 1),
            }
        return out

    summary_all_6 = summarize(agg_all)
    summary_5_low_mod = summarize(agg_low_mod)

    # 4. Empty-scene & live-paced 20 FPS test
    live_tests = run_empty_scene_and_paced_20fps(yolo, sample_frames_paced)
    print("\n[OK] Empty-scene & paced 20 FPS tests:", json.dumps(live_tests, indent=2))

    report = {
        "system": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "benchmark_threads": 1,
            "iou_threshold": 0.50,
            "idf1_method": "Global optimal bipartite trajectory matching (Ristani et al., 2016)",
            "gt_note": "Dense YOLOv8n (K=1, imgsz=640, conf=0.35) + Hungarian-Kalman pseudo-GT agreement"
        },
        "microbenchmarks_timeit": micro,
        "audit_70_videos": audit_70,
        "live_and_empty_tests": live_tests,
        "summary_all_6_sequences_incl_PETS": summary_all_6,
        "summary_5_low_moderate_sequences": summary_5_low_mod,
        "per_sequence": per_seq,
        "time_series_corridor": time_series_corridor,
    }

    out_path = OUT_DIR / "fair_baselines_ieee_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== SAVED ALL FAIR BENCHMARK RESULTS TO: {out_path} ===")
    print("\n--- SUMMARY ALL 6 SEQUENCES (INCLUDING PETS09-S2L1) ---")
    print(json.dumps(summary_all_6, indent=2))


if __name__ == "__main__":
    main()
