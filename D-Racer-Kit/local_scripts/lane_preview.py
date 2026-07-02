#!/usr/bin/env python3
"""Offline lane-detection preview / comparison over recorded clips.

LOCAL-ONLY experimentation tool (git-ignored). It runs a *config-driven*
pipeline so each axis is composable and "modes" are just presets:

    segmentation (A) -> ROI (B) -> extraction (C) -> state (D)
                                                 -> temporal (E) -> failsafe (F, annotated)

Output: a side-by-side panel MP4  [ original+ROI | mask | detection+stats ].

Run in the local venv (cv2/numpy):
    ../../.venv/bin/python lane_preview.py \
        "../bagfile/test track 주행예시 클립(1).mp4" --mode M1
    # compare modes by rendering several:
    for m in M1 M2 M3; do ../../.venv/bin/python lane_preview.py CLIP.mp4 --mode $m; done

Presets: M1 Basic (HSV), M2 Brightness (HSV|LAB), M3 Strict ((HSV|LAB)&edge).
BEV is intentionally NOT here (kept optional / low priority).
"""
import argparse
import os
from dataclasses import dataclass, field, replace

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Config (one dataclass; presets are just overrides)
# --------------------------------------------------------------------------
@dataclass
class Cfg:
    name: str = 'M1'
    # --- A: segmentation ---
    use_hsv: bool = True
    use_lab: bool = False
    fuse: str = 'or'                 # 'or' when both hsv+lab on
    edge_validate: bool = False      # cascade: keep white near Canny edges
    hsv_s_max: int = 80              # white = low saturation
    hsv_v_min: int = 160             # white = high value
    lab_l_min: int = 170             # white = high L (brightness)
    canny_lo: int = 50
    canny_hi: int = 150
    edge_dilate: int = 2             # dilate edges before AND (avoid over-thinning)
    morph_kernel: int = 3            # closing to fill dashed gaps
    # --- B: ROI (bottom fraction + trapezoid) ---
    roi_top_frac: float = 0.55       # ignore top 55% (background/walls)
    trap_top_w: float = 0.55         # trapezoid top width (fraction of W)
    trap_bot_w: float = 1.0          # trapezoid bottom width
    # --- C: extraction ---
    min_contour_area: int = 15
    lane_width_default: float = 0.6  # as fraction of W, for single-line fallback
    do_polyfit: bool = False
    # --- E: temporal ---
    ema_alpha: float = 0.4
    outlier_jump: float = 0.5        # reject |Δcenter_error| bigger than this
    # --- F: failsafe thresholds (annotated only, offline) ---
    conf_low: float = 0.25
    lost_stop_frames: int = 8


PRESETS = {
    'M1': Cfg(name='M1 Basic',      use_hsv=True,  use_lab=False, edge_validate=False),
    'M2': Cfg(name='M2 Brightness', use_hsv=True,  use_lab=True,  edge_validate=False),
    'M3': Cfg(name='M3 Strict',     use_hsv=True,  use_lab=True,  edge_validate=True),
}


# --------------------------------------------------------------------------
# A: segmentation
# --------------------------------------------------------------------------
def seg_hsv_white(bgr, c):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    return ((s <= c.hsv_s_max) & (v >= c.hsv_v_min)).astype(np.uint8) * 255


def seg_lab_l(bgr, c):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    return (L >= c.lab_l_min).astype(np.uint8) * 255


def seg_edges(bgr, c):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(gray, c.canny_lo, c.canny_hi)


def segmentation(bgr, c):
    masks = []
    if c.use_hsv:
        masks.append(seg_hsv_white(bgr, c))
    if c.use_lab:
        masks.append(seg_lab_l(bgr, c))
    if not masks:
        masks.append(seg_hsv_white(bgr, c))

    mask = masks[0]
    for m in masks[1:]:
        mask = cv2.bitwise_or(mask, m) if c.fuse == 'or' else cv2.bitwise_and(mask, m)

    if c.edge_validate:
        # Cascade, not a raw pixel-AND: dilate edges so the white mask keeps
        # pixels that lie ON or NEAR a real edge (kills flat bright walls/floor).
        edges = seg_edges(bgr, c)
        k = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, k, iterations=max(1, c.edge_dilate))
        mask = cv2.bitwise_and(mask, edges)

    if c.morph_kernel > 0:
        k = np.ones((c.morph_kernel, c.morph_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


# --------------------------------------------------------------------------
# B: ROI (bottom fraction + trapezoid)
# --------------------------------------------------------------------------
def roi_mask(h, w, c):
    m = np.zeros((h, w), np.uint8)
    y0 = int(h * c.roi_top_frac)
    tw, bw = c.trap_top_w * w, c.trap_bot_w * w
    cx = w / 2
    pts = np.array([[cx - bw / 2, h - 1], [cx - tw / 2, y0],
                    [cx + tw / 2, y0], [cx + bw / 2, h - 1]], np.int32)
    cv2.fillPoly(m, [pts], 255)
    return m, y0, pts


# --------------------------------------------------------------------------
# C: extraction  (contour filter -> per-row left/right -> lane center)
# --------------------------------------------------------------------------
def filter_contours(mask, c):
    out = np.zeros_like(mask)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        if cv2.contourArea(cnt) >= c.min_contour_area:
            cv2.drawContours(out, [cnt], -1, 255, -1)
    return out


def extract_centers(mask, c, y0, prev_width):
    h, w = mask.shape
    cx = w / 2
    lane_w = prev_width if prev_width else c.lane_width_default * w
    rows, centers = [], []
    for y in range(y0, h, 2):
        xs = np.where(mask[y] > 0)[0]
        if xs.size == 0:
            continue
        left = xs[xs < cx]
        right = xs[xs >= cx]
        if left.size and right.size:
            lx, rx = left.max(), right.min()
            center = (lx + rx) / 2.0
            lane_w = float(rx - lx)
        elif left.size:
            center = left.max() + lane_w / 2.0
        elif right.size:
            center = right.min() - lane_w / 2.0
        else:
            continue
        rows.append(y)
        centers.append(center)
    return np.array(rows), np.array(centers), lane_w


# --------------------------------------------------------------------------
# D: state  (center_error, heading_error, confidence)
# --------------------------------------------------------------------------
def compute_state(rows, centers, h, w, y0):
    total = max(1, len(range(y0, h, 2)))
    conf = len(rows) / total
    if len(rows) < 3:
        return None, None, conf, None
    cx = w / 2
    # center_error at the nearest (bottom) rows, normalized to [-1, 1]
    near = centers[np.argsort(rows)[-max(3, len(rows) // 3):]]
    center_error = float((near.mean() - cx) / (w / 2))
    # heading from linear fit x = a*y + b  (a<0 => lane drifts left going up)
    a = np.polyfit(rows, centers, 1)[0]
    heading_error = float(np.degrees(np.arctan2(a * (h - y0), (h - y0))))
    poly = np.polyfit(rows, centers, 2) if len(rows) >= 6 else None
    return center_error, heading_error, conf, poly


# --------------------------------------------------------------------------
# E/F: temporal smoothing + failsafe state machine
# --------------------------------------------------------------------------
class Stabilizer:
    def __init__(self, c):
        self.c = c
        self.ema = None
        self.lost = 0

    def update(self, center_error, conf):
        c = self.c
        if center_error is None or conf < c.conf_low:
            self.lost += 1
            state = 'LOST(stop)' if self.lost >= c.lost_stop_frames else 'HOLD(prev)'
            return self.ema, state
        if self.ema is not None and abs(center_error - self.ema) > c.outlier_jump:
            self.lost += 1
            return self.ema, 'OUTLIER(reject)'
        self.lost = 0
        self.ema = center_error if self.ema is None else \
            c.ema_alpha * center_error + (1 - c.ema_alpha) * self.ema
        state = 'LOW_CONF(slow)' if conf < c.conf_low * 1.6 else 'OK'
        return self.ema, state


# --------------------------------------------------------------------------
# Visualization: side-by-side panels
# --------------------------------------------------------------------------
def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return img


def make_panels(bgr, mask_roi, rows, centers, poly, state_tuple, cfg, y0, trap_pts):
    h, w = bgr.shape[:2]
    center_error, heading_error, conf, ema, fstate = state_tuple

    p1 = bgr.copy()
    cv2.polylines(p1, [trap_pts], True, (0, 200, 255), 1)
    cv2.line(p1, (w // 2, y0), (w // 2, h - 1), (120, 120, 120), 1)
    label(p1, f'{cfg.name} | original+ROI')

    p2 = cv2.cvtColor(mask_roi, cv2.COLOR_GRAY2BGR)
    label(p2, 'mask (segmentation & ROI)')

    p3 = bgr.copy()
    for y, xc in zip(rows, centers):
        cv2.circle(p3, (int(xc), int(y)), 1, (0, 255, 0), -1)
    if poly is not None:
        ys = np.arange(y0, h)
        xs = np.polyval(poly, ys)
        pts = np.array([[int(x), int(y)] for x, y in zip(xs, ys)
                        if 0 <= x < w], np.int32)
        if len(pts) > 1:
            cv2.polylines(p3, [pts], False, (255, 0, 255), 1)
    if ema is not None:
        ex = int(w / 2 + ema * (w / 2))
        cv2.line(p3, (ex, y0), (ex, h - 1), (0, 0, 255), 2)
    label(p3, 'detection')

    def fmt(v, s):
        return f'{v:+.2f}{s}' if v is not None else 'n/a'
    lines = [
        f'center_err: {fmt(center_error, "")}',
        f'ema:        {fmt(ema, "")}',
        f'heading:    {fmt(heading_error, "d")}',
        f'confidence: {conf:.2f}',
        f'state:      {fstate}',
    ]
    for i, t in enumerate(lines):
        color = (0, 255, 0) if 'OK' in fstate else (0, 200, 255)
        cv2.putText(p3, t, (4, 34 + i * 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, color, 1)

    scale = 3
    panels = [cv2.resize(p, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
              for p in (p1, p2, p3)]
    return np.hstack(panels)


# --------------------------------------------------------------------------
def run(path, cfg, out_path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f'cannot open {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        raise SystemExit('empty video')
    h, w = frame.shape[:2]
    rmask, y0, trap_pts = roi_mask(h, w, cfg)

    writer = None
    stab = Stabilizer(cfg)
    prev_width = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        seg = segmentation(frame, cfg)
        seg = cv2.bitwise_and(seg, rmask)
        seg = filter_contours(seg, cfg)
        rows, centers, prev_width = extract_centers(seg, cfg, y0, prev_width)
        ce, he, conf, poly = compute_state(rows, centers, h, w, y0)
        ema, fstate = stab.update(ce, conf)
        panel = make_panels(frame, seg, rows, centers,
                            poly if cfg.do_polyfit else None,
                            (ce, he, conf, ema, fstate), cfg, y0, trap_pts)
        if writer is None:
            wh = (panel.shape[1], panel.shape[0])
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, wh)
        writer.write(panel)
        n += 1
    if writer:
        writer.release()
    cap.release()
    print(f'{cfg.name}: {n} frames -> {out_path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('--mode', default='M1', choices=list(PRESETS))
    ap.add_argument('--roi-top', type=float, default=None, help='override roi_top_frac')
    ap.add_argument('--polyfit', action='store_true', help='overlay 2nd-order fit')
    ap.add_argument('--output', default=None)
    args = ap.parse_args()

    cfg = PRESETS[args.mode]
    if args.roi_top is not None:
        cfg = replace(cfg, roi_top_frac=args.roi_top)
    if args.polyfit:
        cfg = replace(cfg, do_polyfit=True)

    base = os.path.splitext(os.path.basename(args.input))[0]
    out = args.output or f'{base}__{args.mode}.mp4'
    run(args.input, cfg, out)


if __name__ == '__main__':
    main()
