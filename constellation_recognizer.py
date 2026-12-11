import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "Constellations_test_images"
TEMPLATES_FILE = BASE_DIR / "templates.json"


def load_image(source):
    if isinstance(source, np.ndarray):
        arr = source
        if arr.dtype != np.uint8:
            arr_f = arr.astype(np.float64)
            if arr_f.size > 0 and 0.0 <= arr_f.min() and arr_f.max() <= 1.0:
                arr_f *= 255.0
            arr = np.clip(np.round(arr_f), 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR), arr
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        return arr, cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read image: {path}")
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def threshold_image(gray, threshold=80):
    return np.where(gray >= threshold, 255, 0).astype(np.uint8)


def detect_stars(gray, threshold=80):
    mask = (gray >= threshold).astype(np.uint8)
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    stars = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        cx, cy = centroids[i]
        stars.append((float(cx), float(cy), area))
    stars.sort(key=lambda s: (-s[2], s[1], s[0]))
    return stars


def compute_triangle_angles(p1, p2, p3):
    pts = [np.array(p1[:2], dtype=float), np.array(p2[:2], dtype=float), np.array(p3[:2], dtype=float)]
    angles = []
    for i in range(3):
        a = pts[(i + 1) % 3] - pts[i]
        b = pts[(i + 2) % 3] - pts[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            return None
        cos_t = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
        angles.append(float(np.degrees(np.arccos(cos_t))))
    angles.sort()
    return angles


def build_templates(images_dir=IMAGES_DIR, threshold=80, max_stars=10, output_path=None):
    templates = {}
    for p in sorted(Path(images_dir).iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        _, gray = load_image(p)
        stars = detect_stars(gray, threshold)
        if len(stars) < 3:
            continue
        z = np.array([complex(s[0], s[1]) for s in stars[:max_stars]])
        z_norm = (z - z[0]) / (z[1] - z[0])
        templates[p.stem] = {
            "points": [[round(float(pt.real), 6), round(float(pt.imag), 6)] for pt in z_norm],
            "angles": [round(a, 4) for a in compute_triangle_angles(stars[0], stars[1], stars[2])],
        }
    if output_path is not None:
        Path(output_path).write_text(json.dumps(templates, indent=2), encoding="utf-8")
    return templates


def load_templates(path=TEMPLATES_FILE):
    path = Path(path)
    if not path.exists():
        return build_templates(IMAGES_DIR, output_path=path)
    return json.loads(path.read_text(encoding="utf-8"))


def match_triangle(stars, templates):
    tri = compute_triangle_angles(stars[0], stars[1], stars[2]) if len(stars) >= 3 else None
    if tri is None:
        return {
            "predicted": "Unknown",
            "best_candidate": "Unknown",
            "method": "triangle",
            "confidence": 0.0,
            "matched_count": 0,
            "total_stars": 3,
            "mean_error": float("inf"),
            "triangle_angles": None,
            "matched_points": [],
            "scores": {},
            "num_stars": len(stars),
            "message": "Need at least 3 distinct stars to form a triangle.",
        }

    scores = {}
    best_name, best_err = "Unknown", float("inf")
    for name, tpl in templates.items():
        err = sum(abs(tri[i] - tpl["angles"][i]) for i in range(3)) / 3.0
        scores[name] = {"mean_angle_error_deg": round(err, 3), "template_angles": tpl["angles"]}
        if err < best_err:
            best_err, best_name = err, name

    predicted = best_name if best_err <= 15.0 else "Unknown"
    conf = max(0.0, min(1.0, 1.0 - best_err / 30.0))
    return {
        "predicted": predicted,
        "best_candidate": best_name,
        "method": "triangle",
        "confidence": round(conf, 3),
        "matched_count": 3 if predicted != "Unknown" else 0,
        "total_stars": 3,
        "mean_error": round(best_err, 4),
        "triangle_angles": tri,
        "matched_points": [(s[0], s[1]) for s in stars[:3]],
        "scores": scores,
        "num_stars": len(stars),
        "message": "Matched using top-3 interior angles." if predicted != "Unknown" else "Angle error too high.",
    }


def match_multistar(stars, templates, image_shape, top_n=18, tol_frac=0.035, min_ratio=0.6):
    tri = compute_triangle_angles(stars[0], stars[1], stars[2]) if len(stars) >= 3 else None
    if len(stars) < 3:
        return {
            "predicted": "Unknown",
            "best_candidate": "Unknown",
            "method": "multistar",
            "confidence": 0.0,
            "matched_count": 0,
            "total_stars": 0,
            "mean_error": float("inf"),
            "triangle_angles": tri,
            "matched_points": [],
            "scores": {},
            "num_stars": len(stars),
            "message": "Fewer than 3 stars detected; lower the threshold.",
        }

    h, w = image_shape[:2]
    min_span, max_span = max(15.0, min(h, w) * 0.03), max(h, w) * 3.0

    z_anchors = np.array([complex(s[0], s[1]) for s in stars[:top_n]])
    z_verify = np.array([complex(s[0], s[1]) for s in stars[:min(len(stars), 50)]])
    qi, qj = np.where(~np.eye(len(z_anchors), dtype=bool))
    dq = z_anchors[qj] - z_anchors[qi]
    valid = np.abs(dq) >= 15.0
    q0_all, dq_all = z_anchors[qi[valid]], dq[valid]

    if len(dq_all) == 0:
        return {
            "predicted": "Unknown",
            "best_candidate": "Unknown",
            "method": "multistar",
            "confidence": 0.0,
            "matched_count": 0,
            "total_stars": 0,
            "mean_error": float("inf"),
            "triangle_angles": tri,
            "matched_points": [],
            "scores": {},
            "num_stars": len(stars),
            "message": "Stars are too close together for geometric matching.",
        }

    scores = {}
    best_name, best_cnt, best_err, best_total, best_pts = "Unknown", 0, float("inf"), 0, []

    for name, tpl in templates.items():
        t = np.array([complex(x, y) for x, y in tpl["points"]])
        m = len(t)
        tpl_cnt, tpl_err, tpl_pts = -1, float("inf"), []
        k = min(4, m)

        for ti in range(k):
            for tj in range(k):
                if ti == tj:
                    continue
                dt = t[tj] - t[ti]
                if abs(dt) < 1e-6:
                    continue

                scales = np.abs(dq_all) / abs(dt)
                keep = (scales >= min_span) & (scales <= max_span)
                if not np.any(keep):
                    continue

                q0, dq_k, sc_k = q0_all[keep], dq_all[keep], scales[keep]
                t_trans = q0[:, None] + (dq_k / dt)[:, None] * (t - t[ti])[None, :]
                dists = np.abs(t_trans[:, :, None] - z_verify[None, None, :])
                min_d = dists.min(axis=2)
                nearest = dists.argmin(axis=2)
                matched = min_d <= (tol_frac * sc_k)[:, None]

                for p_idx in np.where(matched.sum(axis=1) >= max(1, tpl_cnt))[0]:
                    used = {}
                    for tidx in np.where(matched[p_idx])[0]:
                        iidx = int(nearest[p_idx, tidx])
                        dval = float(min_d[p_idx, tidx])
                        if iidx not in used or dval < used[iidx]:
                            used[iidx] = dval
                    cnt = len(used)
                    err = float(np.mean(list(used.values())) / sc_k[p_idx])
                    if cnt > tpl_cnt or (cnt == tpl_cnt and err < tpl_err):
                        tpl_cnt, tpl_err = cnt, err
                        tpl_pts = [(float(z_verify[idx].real), float(z_verify[idx].imag)) for idx in used]

        scores[name] = {
            "matched_stars": max(0, tpl_cnt),
            "total_stars": m,
            "mean_norm_error": round(tpl_err, 5) if math.isfinite(tpl_err) else None,
        }
        if tpl_cnt > best_cnt or (tpl_cnt == best_cnt and tpl_err < best_err):
            best_name, best_cnt, best_err, best_total, best_pts = name, max(0, tpl_cnt), tpl_err, m, tpl_pts

    required = max(4, math.ceil(min_ratio * best_total)) if best_total else 4
    ok = best_cnt >= required and best_err <= tol_frac
    predicted = best_name if ok else "Unknown"
    conf = (best_cnt / best_total) * max(0.0, 1.0 - best_err / (2.0 * tol_frac)) if best_total and math.isfinite(best_err) else 0.0

    return {
        "predicted": predicted,
        "best_candidate": best_name,
        "method": "multistar",
        "confidence": round(float(np.clip(conf, 0.0, 1.0)), 3),
        "matched_count": best_cnt,
        "total_stars": best_total,
        "mean_error": round(best_err, 5) if math.isfinite(best_err) else float("inf"),
        "triangle_angles": tri,
        "matched_points": best_pts,
        "scores": scores,
        "num_stars": len(stars),
        "message": f"Matched {best_cnt}/{best_total} stars (error {best_err:.4f})." if ok else f"Low confidence ({best_cnt}/{best_total} stars matched).",
    }


def draw_overlay(bgr, result, stars):
    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    thick = max(1, min(h, w) // 250)
    rad = max(4, min(h, w) // 80)
    clamp = lambda x, y: (int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1)))

    for s in stars[:3]:
        cv2.circle(canvas, clamp(s[0], s[1]), rad + 2, (255, 200, 80), thick)

    pts = [clamp(x, y) for x, y in result["matched_points"]]
    if result["method"] == "triangle" and len(pts) == 3:
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            cv2.line(canvas, pts[i], pts[j], (0, 220, 255), thick, cv2.LINE_AA)
    elif len(pts) >= 2:
        visited = {0}
        while len(visited) < len(pts):
            u, v = min(
                ((a, b) for a in visited for b in range(len(pts)) if b not in visited),
                key=lambda e: (pts[e[0]][0] - pts[e[1]][0]) ** 2 + (pts[e[0]][1] - pts[e[1]][1]) ** 2,
            )
            cv2.line(canvas, pts[u], pts[v], (0, 255, 160), thick, cv2.LINE_AA)
            visited.add(v)

    for i, pt in enumerate(pts):
        cv2.circle(canvas, pt, rad, (0, 255, 160) if i > 1 else (0, 215, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, pt, rad + 3, (255, 255, 255), 1, cv2.LINE_AA)

    label = (
        f"{result['predicted']} ({result['matched_count']}/{result['total_stars']}, conf={result['confidence']:.2f})"
        if result["predicted"] != "Unknown"
        else f"Unknown (best: {result['best_candidate']}, {result['matched_count']}/{result['total_stars']})"
    )
    scale = max(0.45, min(h, w) / 700.0)
    y_pos = max(24, int(30 * scale))
    cv2.putText(canvas, label, (12, y_pos), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(canvas, label, (12, y_pos), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 200), thick, cv2.LINE_AA)
    return canvas


def recognize_constellation(source, method="multistar", threshold=80, top_n=18, tol_frac=0.035, templates=None):
    bgr, gray = load_image(source)
    mask = threshold_image(gray, threshold)
    stars = detect_stars(gray, threshold)
    tpls = templates if templates is not None else load_templates()

    if method == "triangle":
        result = match_triangle(stars, tpls)
    elif method == "multistar":
        result = match_multistar(stars, tpls, gray.shape, top_n=top_n, tol_frac=tol_frac)
    else:
        raise ValueError(f"Unknown method: {method}")

    return result, draw_overlay(bgr, result, stars), mask, stars


def main():
    parser = argparse.ArgumentParser(description="Constellation Recognizer")
    parser.add_argument("--image", help="Path to input image")
    parser.add_argument("--all-tests", action="store_true", help="Run on all images in Constellations_test_images/")
    parser.add_argument("--method", choices=["multistar", "triangle"], default="multistar")
    parser.add_argument("--threshold", type=int, default=80)
    parser.add_argument("--build-templates", action="store_true")
    parser.add_argument("--save-overlay", help="Path to save annotated output image")
    args = parser.parse_args()

    if args.build_templates:
        tpls = build_templates(IMAGES_DIR, threshold=args.threshold, output_path=TEMPLATES_FILE)
        print(f"Built {len(tpls)} templates at {TEMPLATES_FILE}")

    templates = load_templates()
    if args.all_tests or not args.image:
        for p in sorted(IMAGES_DIR.glob("*.jpg")):
            res, _, _, _ = recognize_constellation(p, method=args.method, threshold=args.threshold, templates=templates)
            print(f"{p.stem:12s} -> {res['predicted']:12s} ({res['matched_count']}/{res['total_stars']}, err={res['mean_error']}, conf={res['confidence']:.3f})")
        return

    res, overlay, _, _ = recognize_constellation(args.image, method=args.method, threshold=args.threshold, templates=templates)
    print(f"Predicted: {res['predicted']} (best={res['best_candidate']}, conf={res['confidence']:.3f})")
    print(res["message"])
    if res["triangle_angles"] is not None:
        print("Top-3 interior angles:", [round(a, 2) for a in res["triangle_angles"]])
    if args.save_overlay:
        cv2.imwrite(args.save_overlay, overlay)
        print(f"Saved overlay to {args.save_overlay}")


if __name__ == "__main__":
    main()
