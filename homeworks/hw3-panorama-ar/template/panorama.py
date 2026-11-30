import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f'Cannot encode image: {path}')
    encoded.tofile(path)


def normalize_points(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError('Expected an array of 2D points')
    if not np.isfinite(points).all():
        raise ValueError('Points must be finite')
    center = points.mean(axis=0)
    centered = points - center
    mean_distance = np.linalg.norm(centered, axis=1).mean()
    if mean_distance == 0 or not np.isfinite(mean_distance):
        raise ValueError('Points cannot be normalized')
    scale = np.sqrt(2) / mean_distance
    transform = np.array([[scale, 0, -scale * center[0]],
                          [0, scale, -scale * center[1]],
                          [0, 0, 1]])
    return centered * scale, transform


def dlt(src, dst):
    src, src_transform = normalize_points(src)
    dst, dst_transform = normalize_points(dst)
    if src.shape != dst.shape or len(src) < 4:
        raise ValueError('At least four corresponding pairs are required')
    x, y = src.T
    u, v = dst.T
    ones, zeros = np.ones(len(src)), np.zeros(len(src))
    system = np.empty((2 * len(src), 9))
    system[0::2] = np.column_stack([-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u])
    system[1::2] = np.column_stack([zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v])

    _, values, vectors = np.linalg.svd(system, full_matrices=len(src) == 4)
    tolerance = values[0] * max(system.shape) * np.finfo(float).eps
    if values[7] <= tolerance:
        raise ValueError('Degenerate point configuration')
    normalized = vectors[-1].reshape(3, 3)
    if np.linalg.matrix_rank(normalized) < 3:
        raise ValueError('Singular homography')
    H = np.linalg.inv(dst_transform) @ normalized @ src_transform
    if abs(H[2, 2]) <= np.finfo(float).eps * np.max(np.abs(H[2])):
        raise ValueError('Homography cannot be normalized')
    return H / H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 2 or src.shape != dst.shape or len(src) < 4:
        raise ValueError('At least four corresponding pairs are required')
    if threshold <= 0 or iterations < 1:
        raise ValueError('RANSAC needs a positive threshold and iteration count')
    rng = np.random.default_rng(seed)
    best_model, best_mask = None, None
    best_count, best_error = 0, np.inf
    limit = iterations
    for step in range(iterations):
        if step >= limit:
            break
        subset = rng.choice(len(src), size=4, replace=False)
        try:
            H = dlt(src[subset], dst[subset])
        except ValueError:
            continue
        errors = np.linalg.norm(project(src, H) - dst, axis=1)
        mask = errors <= threshold
        count = int(mask.sum())
        if count < 4:
            continue
        error = errors[mask].mean()
        if count > best_count or (count == best_count and error < best_error):
            best_model, best_mask = H, mask
            best_count, best_error = count, error
            if count == len(src):
                break
            probability = (count / len(src)) ** 4
            estimate = math.ceil(math.log(0.001) / math.log1p(-probability))
            limit = min(limit, max(20, estimate))

    if best_model is None:
        raise ValueError('RANSAC did not find a homography')
    for _ in range(2):
        try:
            H = dlt(src[best_mask], dst[best_mask])
        except ValueError:
            break
        mask = np.linalg.norm(project(src, H) - dst, axis=1) <= threshold
        if mask.sum() < 4:
            break
        unchanged = np.array_equal(mask, best_mask)
        best_model, best_mask = H, mask
        if unchanged:
            break
    return best_model, best_mask


def feature_tools(detector):
    if detector == 'sift':
        return cv2.SIFT_create(nfeatures=2500), cv2.BFMatcher(cv2.NORM_L2)
    if detector == 'orb':
        return cv2.ORB_create(nfeatures=2500), cv2.BFMatcher(cv2.NORM_HAMMING)
    raise ValueError(f'Unknown detector: {detector}')


def describe(image, detector):
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return detector.detectAndCompute(gray, None)


def match_descriptors(first, second, matcher, ratio):
    keys1, desc1 = first
    keys2, desc2 = second
    if desc1 is None or desc2 is None or len(desc2) < 2:
        raise ValueError('Not enough image features')
    src, dst = [], []
    for neighbors in matcher.knnMatch(desc1, desc2, k=2):
        if len(neighbors) == 2:
            best, next_best = neighbors
            if best.distance < ratio * next_best.distance:
                src.append(keys1[best.queryIdx].pt)
                dst.append(keys2[best.trainIdx].pt)
    if len(src) < 4:
        raise ValueError('Not enough feature matches')
    return np.float64(src), np.float64(dst)


def match_points(image1, image2, detector='sift', ratio=0.75):
    finder, matcher = feature_tools(detector)
    return match_descriptors(describe(image1, finder), describe(image2, finder), matcher, ratio)


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def project_corners(corners, H):
    denominator = corners @ H[2, :2] + H[2, 2]
    if denominator.min() <= 0 <= denominator.max():
        raise ValueError('Image crosses the projective horizon')
    projected = project(corners, H)
    if not np.isfinite(projected).all():
        raise ValueError('Invalid projected corners')
    return projected


def feather_blend(images, transforms):
    if len(images) == 0 or len(images) != len(transforms):
        raise ValueError('Each image needs a transform')
    transforms = [np.asarray(H, dtype=np.float64) for H in transforms]
    corners = np.vstack([project_corners(image_corners(image), H)
                         for image, H in zip(images, transforms)])
    rounded = np.round(corners)
    corners = np.where(np.abs(corners - rounded) < 1e-8, rounded, corners)
    left, top = np.floor(corners.min(axis=0))
    right, bottom = np.ceil(corners.max(axis=0))
    width, height = right - left + 1, bottom - top + 1
    if not 1 <= width <= 32766 or not 1 <= height <= 32766 or width * height > 50_000_000:
        raise ValueError('Panorama canvas is too large')
    width, height = int(width), int(height)

    shift = np.array([[1., 0., -left], [0., 1., -top], [0., 0., 1.]])
    pixels = np.zeros((height, width) + images[0].shape[2:], dtype=np.float32)
    totals = np.zeros((height, width), dtype=np.float32)
    for image, H in zip(images, transforms):
        warp = shift @ H
        warped = cv2.warpPerspective(image, warp, (width, height), borderMode=cv2.BORDER_REPLICATE)
        coverage = cv2.warpPerspective(np.ones(image.shape[:2], dtype=np.uint8),
                                       warp, (width, height), flags=cv2.INTER_NEAREST)
        distance = cv2.distanceTransform(np.pad(coverage, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        totals += distance
        pixels += warped * (distance[..., None] if pixels.ndim == 3 else distance)
    totals[totals == 0] = 1
    pixels /= totals[..., None] if pixels.ndim == 3 else totals
    dtype = images[0].dtype
    if np.issubdtype(dtype, np.integer):
        np.rint(pixels, out=pixels)
    return pixels.astype(dtype), shift


def smooth_homography(previous, current, corners, alpha=0.4):
    if not 0 <= alpha <= 1:
        raise ValueError('Alpha must be between 0 and 1')
    if previous is None or alpha == 1:
        return current
    new = project(corners, current)
    old = project(corners, previous)
    return dlt(corners, alpha * new + (1 - alpha) * old)


def overlay(frame, texture, H, opacity=0.8):
    if not 0 <= opacity <= 1:
        raise ValueError('Opacity must be between 0 and 1')
    size = (frame.shape[1], frame.shape[0])
    warped = cv2.warpPerspective(texture, H, size, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpPerspective(np.ones(texture.shape[:2], dtype=np.uint8),
                               H, size, flags=cv2.INTER_NEAREST)
    combined = cv2.addWeighted(frame, 1 - opacity, warped, opacity, 0)
    result = frame.copy()
    result[mask != 0] = combined[mask != 0]
    return result


def resize_limit(image, max_side):
    height, width = image.shape[:2]
    if max(height, width) <= max_side:
        return image
    scale = max_side / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def stitch(images, detector='sift', ratio=0.75, seed=0):
    if len(images) == 0:
        raise ValueError('At least one image is required')
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    anchor = np.linalg.inv(transforms[len(images) // 2])
    panorama, _ = feather_blend(images, [anchor @ H for H in transforms])
    return panorama, reports


def tracking_corners(corners, H, frame):
    polygon = project_corners(corners, H).astype(np.float32)
    area = cv2.contourArea(polygon)
    if not cv2.isContourConvex(polygon) or area < 25:
        raise ValueError('Invalid target outline')
    visible, _ = cv2.intersectConvexConvex(polygon, image_corners(frame).astype(np.float32))
    if visible < 0.1 * area:
        raise ValueError('Target is outside the frame')
    return polygon


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4, display=False,
             jitter_window=None):
    if not 0 <= alpha <= 1:
        raise ValueError('Alpha must be between 0 and 1')
    if jitter_window is not None and not 0 <= jitter_window[0] < jitter_window[1]:
        raise ValueError('The jitter window needs increasing, nonnegative times')
    finder, matcher = feature_tools(detector)
    reference_features = describe(reference, finder)
    corners = image_corners(reference)
    tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Cannot open video or camera')
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 15.0
    writer, previous, count, tracked = None, None, 0, 0
    last_tracked, last_corners = None, None
    squared_motion, motion_count = 0.0, 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = count / source_fps
            count += 1
            try:
                small = resize_limit(frame, 720)
                a, b = match_descriptors(reference_features, describe(small, finder), matcher, 0.75)
                H, mask = ransac_homography(a, b, iterations=150)
                if mask.sum() < 8 or mask.mean() < 0.3:
                    raise ValueError('Too few consistent target matches')
                scale = np.diag([frame.shape[1] / small.shape[1], frame.shape[0] / small.shape[0], 1])
                H = scale @ H
                tracking_corners(corners, H, frame)
                previous = smooth_homography(previous, H, corners, alpha)
                polygon = tracking_corners(corners, previous, frame)
                frame = overlay(frame, tex, previous)
                tracked += 1
                last_tracked = count - 1
                if jitter_window is not None and jitter_window[0] <= timestamp < jitter_window[1]:
                    if last_corners is not None:
                        squared_motion += float(np.sum((polygon - last_corners) ** 2))
                        motion_count += len(corners)
                    last_corners = polygon
            except ValueError:
                previous, last_corners = None, None
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             source_fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Cannot open output video')
                writer.write(frame)
            if display:
                cv2.imshow('AR (Esc to exit)', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Video contains no frames')
    result = dict(frames=count, tracked=tracked, fps=count / elapsed, source_fps=source_fps,
                  last_tracked_frame=last_tracked)
    if jitter_window is not None:
        result['rms_px'] = math.sqrt(squared_motion / motion_count) if motion_count else None
        result['rms_frame_pairs'] = motion_count // len(corners)
    return result


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    parser = argparse.ArgumentParser(description='HW3: panorama and AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--ratio', type=float, default=0.75)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-side', type=int, default=1400)
    p = sub.add_parser('stitcher-check', help='Run OpenCV Stitcher for comparison')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--max-side', type=int, default=1400)
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON with exact src and dst pairs')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--jitter-window', type=float, nargs=2, metavar=('START', 'END'))
    p.add_argument('--display', action='store_true')
    args = parser.parse_args()
    if args.command in ('panorama', 'stitcher-check'):
        if args.max_side < 2:
            parser.error('--max-side must be at least 2')
        images = [resize_limit(read_image(p), args.max_side) for p in args.images]
        if args.command == 'panorama':
            image, report = stitch(images, args.detector, args.ratio, args.seed)
            write_image(args.output, image)
            result = dict(shape=list(image.shape), pairs=report)
        else:
            status, image = cv2.Stitcher_create().stitch(images)
            result = dict(status=status)
            if status == cv2.Stitcher_OK:
                write_image(args.output, image)
                result['shape'] = list(image.shape)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, detector=args.detector, alpha=args.alpha,
                          display=args.display, jitter_window=args.jitter_window)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
