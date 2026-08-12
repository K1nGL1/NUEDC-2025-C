import cv2
import numpy as np

# 赛题中用于测量的基准尺寸：A4 四周 2cm 黑边框线的“内白框”尺寸
# 210 - 20*2 = 170 mm, 297 - 20*2 = 257 mm
A4_WIDTH_MM = 170
A4_HEIGHT_MM = 257

# 外边框尺寸，仅用于约束“外黑框 + 内白框”这对嵌套矩形的几何关系
A4_OUTER_WIDTH_MM = 210
A4_OUTER_HEIGHT_MM = 297
INNER_TO_OUTER_WIDTH_RATIO = A4_WIDTH_MM / A4_OUTER_WIDTH_MM
INNER_TO_OUTER_HEIGHT_RATIO = A4_HEIGHT_MM / A4_OUTER_HEIGHT_MM

# 默认焦距，可由主程序中的“摄像头校准”功能覆盖
DEFAULT_FOCAL_HEIGHT_PX = 1500.0
DEFAULT_FOCAL_WIDTH_PX = 1500.0
FOCAL_HEIGHT_PX = DEFAULT_FOCAL_HEIGHT_PX
FOCAL_WIDTH_PX = DEFAULT_FOCAL_WIDTH_PX

EXPECTED_A4_RATIO = A4_WIDTH_MM / A4_HEIGHT_MM
TRIANGLE_COMPENSATION_MM = 3.7
RECTANGLE_COMPENSATION_MM = 4.0
CIRCLE_COMPENSATION_MM = 0.0


def order_points(pts):
    """对四个角点按 左上、右上、右下、左下 排序。"""
    pts = np.asarray(pts, dtype=np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _safe_polygon_from_contour(cnt):
    """优先用多边形逼近得到四边形，失败时退化为最小外接矩形。"""
    peri = cv2.arcLength(cnt, True)
    if peri <= 0:
        return None

    for eps_ratio in (0.012, 0.015, 0.02, 0.03, 0.04):
        approx = cv2.approxPolyDP(cnt, eps_ratio * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx.reshape(4, 2))

    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    box = order_points(box)

    box_area = cv2.contourArea(box.astype(np.float32))
    cnt_area = cv2.contourArea(cnt)
    if box_area <= 1e-6:
        return None

    fill_ratio = cnt_area / box_area
    if 0.60 <= fill_ratio <= 1.18:
        return box
    return None


def _candidate_masks(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    otsu_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    adaptive_inv = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        8,
    )
    edges = cv2.Canny(blur, 50, 150)

    kernel3 = np.ones((3, 3), np.uint8)
    kernel5 = np.ones((5, 5), np.uint8)

    otsu_inv = cv2.morphologyEx(otsu_inv, cv2.MORPH_CLOSE, kernel5, iterations=2)
    adaptive_inv = cv2.morphologyEx(adaptive_inv, cv2.MORPH_CLOSE, kernel5, iterations=2)
    edges = cv2.dilate(edges, kernel3, iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel5, iterations=1)

    return [otsu_inv, adaptive_inv, edges]


def _compute_quad_geometry(quad):
    quad = order_points(quad)
    width_top = np.linalg.norm(quad[1] - quad[0])
    width_bottom = np.linalg.norm(quad[2] - quad[3])
    height_left = np.linalg.norm(quad[3] - quad[0])
    height_right = np.linalg.norm(quad[2] - quad[1])
    width = max((width_top + width_bottom) / 2.0, 1.0)
    height = max((height_left + height_right) / 2.0, 1.0)
    aspect_ratio = width / height
    center = (float(np.mean(quad[:, 0])), float(np.mean(quad[:, 1])))
    return width, height, aspect_ratio, center


def get_topdown_view(image, pts):
    """透视变换，将 A4 内白框变为正视图，输出像素尺寸保持与检测结果匹配。"""
    pts = order_points(pts)
    width_top = np.linalg.norm(pts[1] - pts[0])
    width_bottom = np.linalg.norm(pts[2] - pts[3])
    height_left = np.linalg.norm(pts[3] - pts[0])
    height_right = np.linalg.norm(pts[2] - pts[1])

    max_height = int(max((height_left + height_right) / 2.0, 1))
    max_width = int(max(max_height * EXPECTED_A4_RATIO, 1))

    dst = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(pts.astype(np.float32), dst)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
    return warped


def _expand_quad(quad, margin_x=0.12, margin_y=0.10):
    """沿四边方向把四边形外扩，用于分析内白框外侧是否确实是黑边框。"""
    tl, tr, br, bl = order_points(quad)
    top = tr - tl
    bottom = br - bl
    left = bl - tl
    right = br - tr

    expanded = np.array(
        [
            tl - margin_x * top - margin_y * left,
            tr + margin_x * top - margin_y * right,
            br + margin_x * bottom + margin_y * right,
            bl - margin_x * bottom + margin_y * left,
        ],
        dtype=np.float32,
    )
    return order_points(expanded)


class _QuadFeature:
    def __init__(self, idx, quad, area, width, height, aspect, center, parent, child):
        self.idx = idx
        self.quad = quad.astype(np.float32)
        self.area = float(area)
        self.width = float(width)
        self.height = float(height)
        self.aspect = float(aspect)
        self.center = (float(center[0]), float(center[1]))
        self.parent = int(parent)
        self.child = int(child)


def _extract_quad_features(contours, hierarchy, frame_area):
    features = {}
    if hierarchy is None:
        return features

    min_area = max(3000.0, frame_area * 0.006)

    for idx, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        quad = _safe_polygon_from_contour(cnt)
        if quad is None:
            continue

        width, height, aspect, center = _compute_quad_geometry(quad)
        if width < 50 or height < 70:
            continue
        if not (0.46 <= aspect <= 0.84):
            continue

        rect_area = width * height
        if rect_area <= 1e-6:
            continue
        rectangularity = area / rect_area
        if not (0.55 <= rectangularity <= 1.18):
            continue

        parent = hierarchy[0][idx][3]
        child = hierarchy[0][idx][2]
        features[idx] = _QuadFeature(idx, quad, area, width, height, aspect, center, parent, child)

    return features


def _iter_child_indices(hierarchy, parent_idx):
    if hierarchy is None or parent_idx < 0:
        return
    child = hierarchy[0][parent_idx][2]
    while child != -1:
        yield child
        child = hierarchy[0][child][0]


def _clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def _score_close(value, target, tolerance):
    if tolerance <= 1e-6:
        return 0.0
    return _clip01(1.0 - abs(value - target) / tolerance)


def _dark_score(mean_value, threshold=150.0, span=110.0):
    return _clip01((threshold - float(mean_value)) / span)


def _bright_score(mean_value, threshold=145.0, span=95.0):
    return _clip01((float(mean_value) - threshold) / span)


def _evaluate_inner_frame_pattern(image, inner_quad):
    """
    评价某四边形是否更像“A4 黑边框的内白框”。

    思路：
    1. 候选四边形内部靠边应该偏亮（白纸）；
    2. 候选四边形外侧紧邻区域应该偏暗（2cm 黑边框）；
    3. 里外亮暗反差要明显。
    """
    if image is None or image.size == 0:
        return 0.0

    inner_quad = order_points(inner_quad)
    width, height, _, _ = _compute_quad_geometry(inner_quad)
    if width < 50 or height < 70:
        return 0.0

    margin_x = 0.18
    margin_y = 0.12
    outer_quad = _expand_quad(inner_quad, margin_x=margin_x, margin_y=margin_y)

    out_w = int(max(width * (1.0 + 2.0 * margin_x), 80))
    out_h = int(max(height * (1.0 + 2.0 * margin_y), 120))
    if out_w <= 0 or out_h <= 0:
        return 0.0

    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(outer_quad.astype(np.float32), dst)
    warped = cv2.warpPerspective(image, M, (out_w, out_h))
    if warped is None or warped.size == 0:
        return 0.0

    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    x1 = int(out_w * margin_x)
    x2 = int(out_w * (1.0 - margin_x))
    y1 = int(out_h * margin_y)
    y2 = int(out_h * (1.0 - margin_y))
    x1 = max(2, min(x1, out_w - 3))
    x2 = max(x1 + 1, min(x2, out_w - 2))
    y1 = max(2, min(y1, out_h - 3))
    y2 = max(y1 + 1, min(y2, out_h - 2))

    # 内白框内部，靠近边缘的位置应该是亮的；避免用中心区，防止被黑色几何图形干扰。
    inner_strip_x = max(4, int((x2 - x1) * 0.08))
    inner_strip_y = max(4, int((y2 - y1) * 0.08))

    inner_top = gray[y1:y1 + inner_strip_y, x1:x2]
    inner_bottom = gray[y2 - inner_strip_y:y2, x1:x2]
    inner_left = gray[y1:y2, x1:x1 + inner_strip_x]
    inner_right = gray[y1:y2, x2 - inner_strip_x:x2]

    # 内白框外面紧贴的一圈应该是黑边框。
    outer_top = gray[max(0, y1 - inner_strip_y):y1, x1:x2]
    outer_bottom = gray[y2:min(out_h, y2 + inner_strip_y), x1:x2]
    outer_left = gray[y1:y2, max(0, x1 - inner_strip_x):x1]
    outer_right = gray[y1:y2, x2:min(out_w, x2 + inner_strip_x)]

    inside_parts = [p for p in (inner_top, inner_bottom, inner_left, inner_right) if p.size > 0]
    outside_parts = [p for p in (outer_top, outer_bottom, outer_left, outer_right) if p.size > 0]
    if len(inside_parts) < 4 or len(outside_parts) < 4:
        return 0.0

    inside_means = [float(np.mean(p)) for p in inside_parts]
    outside_means = [float(np.mean(p)) for p in outside_parts]

    inside_bright = np.mean([_bright_score(v, threshold=150.0, span=80.0) for v in inside_means])
    outside_dark = np.mean([_dark_score(v, threshold=135.0, span=95.0) for v in outside_means])
    contrast_score = _clip01((np.mean(inside_means) - np.mean(outside_means) - 28.0) / 85.0)

    # 四个边都要基本成立，避免只靠单边阴影得高分。
    consistency = min(
        min(_bright_score(v, threshold=132.0, span=105.0) for v in inside_means),
        min(_dark_score(v, threshold=155.0, span=125.0) for v in outside_means),
    )

    # 外圈黑边中，暗像素占比也应该比较高。
    dark_ratios = [float(np.mean(p < 110)) for p in outside_parts]
    dark_ratio_score = np.mean([_clip01((r - 0.30) / 0.45) for r in dark_ratios])

    return float(
        0.30 * inside_bright
        + 0.28 * outside_dark
        + 0.22 * contrast_score
        + 0.12 * consistency
        + 0.08 * dark_ratio_score
    )


def _score_nested_pair(image, outer_feature, inner_feature, frame_area, frame_w):
    """优先识别“外黑框 + 内白框”这对嵌套矩形，并将内白框作为测量参考。"""
    width_ratio = inner_feature.width / max(outer_feature.width, 1e-6)
    height_ratio = inner_feature.height / max(outer_feature.height, 1e-6)

    # 比例太离谱，直接否掉。
    if not (0.68 <= width_ratio <= 0.94 and 0.76 <= height_ratio <= 0.97):
        return None

    center_dist = np.hypot(
        inner_feature.center[0] - outer_feature.center[0],
        inner_feature.center[1] - outer_feature.center[1],
    )
    center_norm = center_dist / max(outer_feature.width, outer_feature.height, 1.0)
    if center_norm > 0.13:
        return None

    # 内白框的四个角必须在外框内。
    enclosed = 0
    outer_cnt = outer_feature.quad.astype(np.float32)
    for pt in inner_feature.quad:
        if cv2.pointPolygonTest(outer_cnt, (float(pt[0]), float(pt[1])), False) >= 0:
            enclosed += 1
    if enclosed < 4:
        return None

    ratio_score = 0.5 * _score_close(width_ratio, INNER_TO_OUTER_WIDTH_RATIO, 0.16) + 0.5 * _score_close(
        height_ratio, INNER_TO_OUTER_HEIGHT_RATIO, 0.14
    )
    aspect_score = _score_close(inner_feature.aspect, EXPECTED_A4_RATIO, 0.12)
    center_score = _clip01(1.0 - center_norm / 0.13)
    area_score = _clip01(inner_feature.area / max(frame_area * 0.12, 1.0))
    pattern_score = _evaluate_inner_frame_pattern(image, inner_feature.quad)
    axis_score = _clip01(1.0 - abs(inner_feature.center[0] - frame_w / 2.0) / max(frame_w * 0.42, 1.0))

    final_score = (
        0.26 * pattern_score
        + 0.24 * ratio_score
        + 0.16 * aspect_score
        + 0.12 * center_score
        + 0.10 * area_score
        + 0.12 * axis_score
    )

    if final_score < 0.42:
        return None

    warped = get_topdown_view(image, inner_feature.quad)
    dst_points = np.array(
        [[0, 0], [warped.shape[1] - 1, 0], [warped.shape[1] - 1, warped.shape[0] - 1], [0, warped.shape[0] - 1]],
        dtype=np.float32,
    )

    return {
        "warped": warped,
        "contour": inner_feature.quad.astype(np.float32),
        "src_points": inner_feature.quad.astype(np.float32),
        "dst_points": dst_points,
        "score": float(final_score),
        "width_px": float(inner_feature.width),
        "height_px": float(inner_feature.height),
        "center": inner_feature.center,
        "reference": "inner_white_frame",
    }


def _score_single_inner_frame(image, feature, frame_area, frame_w):
    """当树状层级不稳定时，退化为单独判断某个四边形是否像 A4 的内白框。"""
    pattern_score = _evaluate_inner_frame_pattern(image, feature.quad)
    aspect_score = _score_close(feature.aspect, EXPECTED_A4_RATIO, 0.12)
    area_score = _clip01(feature.area / max(frame_area * 0.12, 1.0))
    axis_score = _clip01(1.0 - abs(feature.center[0] - frame_w / 2.0) / max(frame_w * 0.42, 1.0))

    hierarchy_bonus = 0.0
    if feature.parent != -1:
        hierarchy_bonus += 0.10
    if feature.child != -1:
        hierarchy_bonus += 0.06

    final_score = 0.42 * pattern_score + 0.16 * aspect_score + 0.12 * area_score + 0.10 * hierarchy_bonus + 0.20 * axis_score
    if final_score < 0.45:
        return None

    warped = get_topdown_view(image, feature.quad)
    dst_points = np.array(
        [[0, 0], [warped.shape[1] - 1, 0], [warped.shape[1] - 1, warped.shape[0] - 1], [0, warped.shape[0] - 1]],
        dtype=np.float32,
    )

    return {
        "warped": warped,
        "contour": feature.quad.astype(np.float32),
        "src_points": feature.quad.astype(np.float32),
        "dst_points": dst_points,
        "score": float(final_score),
        "width_px": float(feature.width),
        "height_px": float(feature.height),
        "center": feature.center,
        "reference": "inner_white_frame_fallback",
    }


def _is_duplicate(candidate, existing_candidates):
    cx, cy = candidate["center"]
    w = candidate["width_px"]
    h = candidate["height_px"]
    for item in existing_candidates:
        ex, ey = item["center"]
        ew = item["width_px"]
        eh = item["height_px"]
        if abs(cx - ex) < 20 and abs(cy - ey) < 20 and abs(w - ew) < 20 and abs(h - eh) < 20:
            return True
    return False


def detect_a4_paper(image):
    """
    在整幅图像中搜索 A4 目标纸的“内白框”。

    返回值:
        None 或 dict，包含 warped / contour / src_points / dst_points / score 等。
    """
    if image is None or image.size == 0:
        return None

    frame_h, frame_w = image.shape[:2]
    frame_area = frame_h * frame_w
    if frame_area <= 0:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    masks = _candidate_masks(gray)

    pair_candidates = []
    single_candidates = []

    for mask in masks:
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        features = _extract_quad_features(contours, hierarchy, frame_area)
        if not features:
            continue

        # 优先找“外黑框 + 内白框”的父子矩形对。
        for outer_idx, outer_feature in features.items():
            for child_idx in _iter_child_indices(hierarchy, outer_idx):
                inner_feature = features.get(child_idx)
                if inner_feature is None:
                    continue
                candidate = _score_nested_pair(image, outer_feature, inner_feature, frame_area, frame_w)
                if candidate is None:
                    continue
                if not _is_duplicate(candidate, pair_candidates):
                    pair_candidates.append(candidate)

        # 再做单框回退，避免某些帧层级关系提取不稳定时完全丢检。
        for _, feature in features.items():
            candidate = _score_single_inner_frame(image, feature, frame_area, frame_w)
            if candidate is None:
                continue
            if not _is_duplicate(candidate, single_candidates):
                single_candidates.append(candidate)

    if pair_candidates:
        pair_candidates.sort(key=lambda item: item["score"], reverse=True)
        return pair_candidates[0]

    if single_candidates:
        single_candidates.sort(key=lambda item: item["score"], reverse=True)
        best = single_candidates[0]
        if best["score"] >= 0.50:
            return best

    return None


def find_a4_contour(image):
    """兼容旧接口：返回透视矫正后的 A4 内白框图像。"""
    detection = detect_a4_paper(image)
    if detection is None:
        return None
    return detection["warped"]


def draw_a4_debug_overlay(image, detection, line_color=(0, 255, 0), text_color=(0, 255, 0)):
    """在原图上绘制检测到的 A4 内白框轮廓和提示文字。"""
    if image is None:
        return image

    output = image.copy()
    if detection is None:
        cv2.putText(
            output,
            "Searching A4 inner frame in full frame",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
        return output

    contour = detection["contour"].astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(output, [contour], True, line_color, 2)

    x, y, w, h = cv2.boundingRect(contour)
    label_y = max(25, y - 10)
    cv2.putText(
        output,
        f"A4 inner frame  score={detection['score']:.2f}",
        (x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        text_color,
        2,
    )
    return output


def estimate_distance(focal_length_px, real_height_mm, image_height_px):
    """针孔模型测距公式。"""
    if image_height_px <= 0:
        return 0.0
    return (real_height_mm * focal_length_px) / image_height_px


def _pixel_step_to_mm(dx_px, dy_px, distance_x, distance_y, fx, fy):
    dx_mm = (dx_px * distance_x) / max(fx, 1e-6)
    dy_mm = (dy_px * distance_y) / max(fy, 1e-6)
    return float(np.hypot(dx_mm, dy_mm))


def _shape_contours_from_warped(warped):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    bin_img = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    kernel3 = np.ones((3, 3), np.uint8)
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, kernel3, iterations=1)
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel3, iterations=1)

    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours, bin_img


def find_shape(warped, distance_x, distance_y, fx, fy):
    """在透视矫正后的图像中寻找目标图形，并估算边长 / 直径。"""
    if warped is None or warped.size == 0:
        return 0, 0

    contours, _ = _shape_contours_from_warped(warped)
    if not contours:
        return 0, 0

    img_h, img_w = warped.shape[:2]
    page_area = img_h * img_w
    detected_shapes = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < max(300.0, page_area * 0.01):
            continue
        if area > page_area * 0.75:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        # 排除碰到边缘的大轮廓，降低将边框残影当作目标图形的概率
        if x <= 2 or y <= 2 or (x + w) >= img_w - 2 or (y + h) >= img_h - 2:
            continue

        epsilon = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 3:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)

        cv2.drawContours(warped, [cnt], -1, (0, 255, 0), 2)

        if len(approx) == 3:
            pts = approx.reshape(3, 2)
            sides_mm = []
            for i in range(3):
                p1 = pts[i]
                p2 = pts[(i + 1) % 3]
                sides_mm.append(_pixel_step_to_mm(p2[0] - p1[0], p2[1] - p1[1], distance_x, distance_y, fx, fy))

            side_px = float(np.mean([
                np.linalg.norm(pts[0] - pts[1]),
                np.linalg.norm(pts[1] - pts[2]),
                np.linalg.norm(pts[2] - pts[0]),
            ]))
            side_mm = float(np.mean(sides_mm) + TRIANGLE_COMPENSATION_MM)
            detected_shapes.append({"type": "Triangle", "size": side_px, "area": area, "side_mm": side_mm})

        elif len(approx) == 4 and circularity < 0.88:
            pts = order_points(approx.reshape(4, 2))
            sides_mm = []
            side_px_list = []
            for i in range(4):
                p1 = pts[i]
                p2 = pts[(i + 1) % 4]
                sides_mm.append(_pixel_step_to_mm(p2[0] - p1[0], p2[1] - p1[1], distance_x, distance_y, fx, fy))
                side_px_list.append(float(np.linalg.norm(p2 - p1)))

            side_px = float(np.mean(side_px_list))
            side_mm = float(np.mean(sides_mm) + RECTANGLE_COMPENSATION_MM)
            detected_shapes.append({"type": "Rectangle", "size": side_px, "area": area, "side_mm": side_mm})

        else:
            (_, _), radius = cv2.minEnclosingCircle(cnt)
            diameter_px = 2.0 * radius
            dx_mm = (diameter_px * distance_x) / max(fx, 1e-6)
            dy_mm = (diameter_px * distance_y) / max(fy, 1e-6)
            diameter_mm = float((dx_mm + dy_mm) / 2.0 + CIRCLE_COMPENSATION_MM)
            detected_shapes.append({"type": "Circle", "size": diameter_px, "area": area, "side_mm": diameter_mm})

    if not detected_shapes:
        return 0, 0

    smallest_shape = min(detected_shapes, key=lambda item: item["area"])
    return smallest_shape["size"], smallest_shape["side_mm"]
