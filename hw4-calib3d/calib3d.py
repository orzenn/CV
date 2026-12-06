import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Could not read ' + str(path))
    return image


def board_points(columns, rows, square_m):
    if columns < 1 or rows < 1 or not np.isfinite(square_m) or square_m <= 0:
        raise ValueError('Board dimensions and square size must be positive')
    y, x = np.indices((rows, columns))
    points = np.zeros((rows * columns, 3), dtype=np.float32)
    points[:, 0] = x.ravel() * square_m
    points[:, 1] = y.ravel() * square_m
    return points


def reprojection_errors(objects, images, K, distortion, rvecs, tvecs):
    errors = []
    for points, corners, rvec, tvec in zip(objects, images, rvecs, tvecs, strict=True):
        projected, _ = cv2.projectPoints(points, rvec, tvec, K, distortion)
        delta = projected.reshape(-1, 2) - corners.reshape(-1, 2)
        errors.append(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
    return np.array(errors)


def calibrate(objects, images, image_size):
    if len(objects) != len(images) or len(objects) < 3:
        raise ValueError('Calibration needs at least three matching views')
    size = tuple(map(int, image_size))
    if len(size) != 2 or min(size) <= 0:
        raise ValueError('Image size must be (width, height)')

    objects = [np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3) for points in objects]
    images = [np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 2) for points in images]
    for points, corners in zip(objects, images):
        if len(points) < 4 or len(points) != len(corners):
            raise ValueError('Each view needs at least four matching points')
        if not (np.isfinite(points).all() and np.isfinite(corners).all()):
            raise ValueError('Calibration points must be finite')

    rms, K, distortion, rvecs, tvecs = cv2.calibrateCamera(objects, images, size, None, None)
    errors = reprojection_errors(objects, images, K, distortion, rvecs, tvecs)
    return rms, K, distortion, rvecs, tvecs, errors


def plane_measure(pixels, K, distortion, rvec, tvec):
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
    normalized = cv2.undistortPoints(pixels, K, distortion).reshape(-1, 2)
    rays = np.column_stack((normalized, np.ones(len(normalized))))
    rotation, _ = cv2.Rodrigues(rvec)
    center = -rotation.T @ np.asarray(tvec).reshape(3)
    rays = rays @ rotation

    if np.any(np.abs(rays[:, 2]) < 1e-12):
        raise ValueError('A ray is parallel to the board')
    scale = -center[2] / rays[:, 2]
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError('A ray does not reach the board in front of the camera')
    points = center + scale[:, None] * rays
    points[:, 2] = 0
    return points


def disparity_metrics(prediction, truth, valid):
    prediction = np.asarray(prediction, dtype=float)
    truth = np.asarray(truth, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if prediction.shape != truth.shape or valid.shape != truth.shape:
        raise ValueError('Disparity and mask sizes must match')
    count = int(np.count_nonzero(valid))
    if count == 0:
        raise ValueError('Ground truth mask is empty')

    prediction, truth = prediction[valid], truth[valid]
    if not np.isfinite(truth).all():
        raise ValueError('Ground truth must be finite inside its mask')
    covered = np.isfinite(prediction) & (prediction > 0)
    errors = np.abs(prediction[covered] - truth[covered])
    missing = count - int(np.count_nonzero(covered))
    return dict(bad2_pct=100 * (missing + int(np.count_nonzero(errors > 2))) / count,
                rmse_px=float(np.sqrt(np.mean(errors ** 2))) if missing == 0 else None,
                coverage_pct=100 * (count - missing) / count,
                valid_pixels=count)


def stereo_depth(disparity, focal_px, baseline_m, doffs=0.0):
    if not np.isfinite([focal_px, baseline_m, doffs]).all() or focal_px <= 0 or baseline_m <= 0:
        raise ValueError('Focal length and baseline must be positive and all parameters finite')
    disparity = np.asarray(disparity, dtype=float)
    denominator = disparity + doffs
    valid = np.isfinite(disparity) & (disparity > 0) & (denominator > 0)
    depth = np.full(disparity.shape, np.nan)
    depth[valid] = focal_px * baseline_m / denominator[valid]
    return depth


def sgbm(left, right, num_disparities=32, block_size=5):
    if num_disparities <= 0 or num_disparities % 16 != 0:
        raise ValueError('num_disparities must be a positive multiple of 16')
    if block_size <= 0 or block_size % 2 == 0:
        raise ValueError('block_size must be positive and odd')
    if left.ndim == 3:
        left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    if right.ndim == 3:
        right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError('Stereo images must have the same dimensions')
    if left.shape[1] <= num_disparities + block_size // 2:
        raise ValueError('Disparity range is too large for the image width')

    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disparities,
                                   blockSize=block_size, P1=8 * block_size ** 2,
                                   P2=32 * block_size ** 2, uniquenessRatio=10,
                                   disp12MaxDiff=1)
    disparity = matcher.compute(left, right).astype(np.float32) / 16
    disparity[disparity <= 0] = np.nan
    return disparity


def point_cloud(depth, K):
    z = np.asarray(depth, dtype=float).copy()
    z[~np.isfinite(z) | (z <= 0)] = np.nan
    v, u = np.indices(z.shape)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack((x, y, z), axis=-1)


def write_ply(path, xyz, colors):
    valid = np.isfinite(xyz).all(axis=-1)
    points, rgb = xyz[valid], colors[valid][:, ::-1]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex %d\n' % len(points))
        f.write('property float x\nproperty float y\nproperty float z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p, c in zip(points, rgb):
            f.write('%.6f %.6f %.6f %d %d %d\n' % (*p, *c))


def detect_board(folder, columns, rows, square_m):
    objects, images, names, size = [], [], [], None
    for p in sorted(Path(folder).glob('*')):
        if p.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            continue
        gray = cv2.cvtColor(read_image(p), cv2.COLOR_BGR2GRAY)
        current = (gray.shape[1], gray.shape[0])
        if size is not None and current != size:
            raise ValueError('Calibration images must have the same dimensions')
        size = current
        ok, corners = cv2.findChessboardCornersSB(gray, (columns, rows))
        if ok:
            objects.append(board_points(columns, rows, square_m))
            images.append(corners)
            names.append(p.name)
    return objects, images, size, names


def calibration_report(objects, images, size, max_error=None):
    before = calibrate(objects, images, size)
    keep = np.ones(len(objects), bool) if max_error is None else before[-1] <= max_error
    if keep.sum() < 3:
        raise ValueError('Fewer than three views remain after filtering')
    selected = before
    if not keep.all():
        selected = calibrate([o for o, k in zip(objects, keep) if k],
                             [p for p, k in zip(images, keep) if k], size)
    rms, K, distortion, rotations, translations, errors = selected
    return dict(rms_before=float(before[0]), rms_after=float(rms), K=K.tolist(),
                K_before=before[1].tolist(), distortion_before=before[2].ravel().tolist(),
                image_size=list(map(int, size)),
                distortion=distortion.ravel().tolist(), per_image_before_px=before[-1].tolist(),
                per_image_after_px=errors.tolist(), kept_indices=np.flatnonzero(keep).tolist(),
                rvecs=[r.ravel().tolist() for r in rotations],
                tvecs_m=[t.ravel().tolist() for t in translations])


def board_pose(image, K, distortion, columns, rows, square_m):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, (columns, rows))
    if not found:
        raise ValueError('Board was not found in the measurement image')
    objects = board_points(columns, rows, square_m)
    ok, rvec, tvec = cv2.solvePnP(objects, corners, K, distortion)
    if not ok:
        raise ValueError('solvePnP could not find the board pose')
    error = reprojection_errors([objects], [corners], K, distortion, [rvec], [tvec])[0]
    return rvec, tvec, corners, error


def main():
    parser = argparse.ArgumentParser(description='HW4: calibration and 3D measurement')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('calibrate')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--observations', help='NPZ: object_points, image_points, image_size')
    source.add_argument('--images', help='Folder with chessboard images')
    p.add_argument('--columns', type=int, default=7)
    p.add_argument('--rows', type=int, default=5)
    p.add_argument('--square-m', type=float, default=0.03)
    p.add_argument('--max-error', type=float)
    p.add_argument('-o', '--output', required=True)
    p = sub.add_parser('stereo')
    p.add_argument('sample', help='Folder with left.png, right.png and gt.npz')
    p.add_argument('--num-disparities', type=int, default=32)
    p.add_argument('--block-size', type=int, default=5)
    p.add_argument('-o', '--output', required=True, help='Output folder')
    p = sub.add_parser('measure')
    p.add_argument('spec', help='JSON: K, distortion, rvec, tvec_m, pixels, truth_length_m')
    p = sub.add_parser('pose')
    p.add_argument('image')
    p.add_argument('--calibration', required=True, help='JSON from the calibrate command')
    p.add_argument('--columns', type=int, default=7)
    p.add_argument('--rows', type=int, default=5)
    p.add_argument('--square-m', type=float, default=0.03)
    p.add_argument('-o', '--output', required=True)
    args = parser.parse_args()
    cv2.setRNGSeed(0)
    if args.command == 'calibrate':
        names = None
        if args.observations:
            with np.load(args.observations, allow_pickle=False) as data:
                objects, images, size = data['object_points'], data['image_points'], data['image_size']
        else:
            objects, images, size, names = detect_board(args.images, args.columns, args.rows, args.square_m)
        result = calibration_report(objects, images, size, args.max_error)
        if names is not None:
            result['image_names'] = names
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    elif args.command == 'stereo':
        folder = Path(args.sample)
        left, right = read_image(folder/'left.png'), read_image(folder/'right.png')
        with np.load(folder/'gt.npz', allow_pickle=False) as data:
            truth, valid, K = data['disparity'], data['valid'], data['K']
            baseline, doffs = float(data['baseline_m']), float(data['doffs'])
        disparity = sgbm(left, right, args.num_disparities, args.block_size)
        result = disparity_metrics(disparity, truth, valid)
        depth = stereo_depth(disparity, K[0,0], baseline, doffs)
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out/'result.npz', disparity=disparity, depth_m=depth)
        write_ply(out/'cloud.ply', point_cloud(depth, K), left)
        (out/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    elif args.command == 'pose':
        data = json.loads(Path(args.calibration).read_text(encoding='utf-8'))
        K, distortion = np.float64(data['K']), np.float64(data['distortion'])
        image = read_image(args.image)
        if 'image_size' in data and tuple(data['image_size']) != image.shape[:2][::-1]:
            raise ValueError('Measure at the same image size used for calibration')
        rvec, tvec, _, error = board_pose(image, K, distortion, args.columns, args.rows, args.square_m)
        result = dict(K=K.tolist(), distortion=distortion.tolist(), rvec=rvec.ravel().tolist(),
                      tvec_m=tvec.ravel().tolist(), board_origin_distance_m=float(np.linalg.norm(tvec)),
                      reprojection_rms_px=float(error))
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    else:
        data = json.loads(Path(args.spec).read_text(encoding='utf-8'))
        xyz = plane_measure(data['pixels'], np.float64(data['K']), np.float64(data['distortion']),
                            np.float64(data['rvec']), np.float64(data['tvec_m']))
        length = float(np.linalg.norm(xyz[1] - xyz[0]))
        result = dict(points_m=xyz.tolist(), length_m=length,
                      relative_error_pct=100*abs(length-data['truth_length_m'])/data['truth_length_m'],
                      board_origin_distance_m=float(np.linalg.norm(data['tvec_m'])))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
