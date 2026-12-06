import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from calib3d import board_points, calibration_report, plane_measure, reprojection_errors
from experiments import caption, save_image, save_json


def corners_in_warp(blue, transform, offsets, use_thresholds):
    variants = [blue]
    if use_thresholds:
        variants += [cv2.createCLAHE(3, (8, 8)).apply(blue),
                     cv2.adaptiveThreshold(blue, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 119, 1)]
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
    for variant in variants:
        for offset in offsets:
            crop = variant[offset:-offset, offset:-offset]
            padded = cv2.copyMakeBorder(crop, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=230)
            found, corners = cv2.findChessboardCornersSB(padded, (7, 7), flags)
            if found:
                return cv2.perspectiveTransform(corners + offset - 80, np.linalg.inv(transform))
    return None


def tablet_corners(image):
    height, width = image.shape[:2]
    target = np.float32([[0, 0], [699, 0], [699, 699], [0, 699]])
    for scale in (4, 2):
        small = cv2.resize(image, (width // scale, height // scale), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (2, 48, 45), (45, 255, 255))
        kernel = np.ones((13, 13), np.uint8) if scale == 4 else np.ones((23, 23), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        length = cv2.arcLength(hull, True)
        for tolerance in (0.01, 0.02, 0.035):
            outline = cv2.approxPolyDP(hull, tolerance * length, True)
            if len(outline) == 4:
                break
        if len(outline) != 4:
            continue
        transform = cv2.getPerspectiveTransform(outline.reshape(4, 2).astype(np.float32), target)
        blue = cv2.warpPerspective(cv2.extractChannel(small, 0), transform, (700, 700))
        blue = cv2.GaussianBlur(blue, (5, 5), 1.2)
        offsets = (60, 70, 40, 80) if scale == 4 else (55, 70, 83, 40)
        corners = corners_in_warp(blue, transform, offsets, use_thresholds=scale == 2)
        if corners is not None:
            full = (corners + 0.5) * scale - 0.5
            blue_full = cv2.GaussianBlur(cv2.extractChannel(image, 0), (3, 3), 0.8)
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
            return cv2.cornerSubPix(blue_full, full, (9, 9), (-1, -1), criteria)
    return None


def resize_intrinsics(K, calibration_size, image_size):
    sx, sy = np.array(image_size) / calibration_size
    if abs(sx / sy - 1) > 0.01:
        raise ValueError('Measurement image must keep the calibration aspect ratio')
    transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return transform @ K


def red_points(image, corners):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    low = cv2.inRange(hsv, (0, 155, 150), (10, 255, 255))
    high = cv2.inRange(hsv, (170, 155, 150), (179, 255, 255))
    board_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    grid = board_points(7, 7, 1)[:, :2]
    transform, _ = cv2.findHomography(grid, corners)
    outer = np.float32([[-1, -1], [7, -1], [7, 7], [-1, 7]])[:, None, :]
    outline = cv2.perspectiveTransform(outer, transform)
    cv2.fillConvexPoly(board_mask, np.rint(outline).astype(np.int32), 255)
    _, _, stats, centers = cv2.connectedComponentsWithStats((low | high) & board_mask)
    centers = centers[1:][stats[1:, cv2.CC_STAT_AREA] >= 20]
    if len(centers) != 2:
        raise ValueError('Expected two red markers inside the chessboard')
    return centers[np.argsort(centers[:, 0])]


def measurement(image, corners, board, calibration, truth_m, truth_source, out, markers):
    image_size = image.shape[:2][::-1]
    K = resize_intrinsics(calibration['K'], calibration['image_size'], image_size)
    dist = np.array(calibration['distortion'])
    fit = np.ones(49, dtype=bool)
    if markers:
        pixels = red_points(image, corners)
    else:
        grid = corners.reshape(49, 2)
        ends = [21, 27]
        delta = grid[ends[1]] - grid[ends[0]]
        if abs(delta[1]) > abs(delta[0]):
            ends = [3, 45]
        ends.sort(key=lambda i: grid[i, 0])
        fit[ends] = False
        pixels = grid[ends]
    found, rvec, tvec = cv2.solvePnP(board[fit], corners[fit], K, dist)
    if not found:
        raise ValueError('Could not find the measurement pose')
    points = plane_measure(pixels, K, dist, rvec, tvec)
    length = float(np.linalg.norm(points[1] - points[0]))
    error = reprojection_errors([board[fit]], [corners[fit]], K, dist, [rvec], [tvec])[0]
    data = dict(K=K.tolist(), distortion=dist.tolist(), rvec=rvec.ravel().tolist(),
                tvec_m=tvec.ravel().tolist(), pixels=pixels.tolist(), truth_length_m=truth_m,
                truth_source=truth_source, length_m=length,
                image_size=image_size, relative_error_pct=100 * abs(length - truth_m) / truth_m,
                board_origin_distance_m=float(np.linalg.norm(tvec)), reprojection_rms_px=float(error))
    save_json(out / 'measure.json', data)

    scale = min(1.0, 1280 / image_size[0])
    preview = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    start, end = [tuple(point) for point in np.rint((pixels + 0.5) * scale - 0.5).astype(int)]
    cv2.line(preview, start, end, (20, 70, 235), 2, cv2.LINE_AA)
    for location in (start, end):
        cv2.circle(preview, location, 5, (0, 255, 255), -1, cv2.LINE_AA)
    save_image(out / 'measurement.png', preview)


def photo_order(name):
    stem = Path(name).stem
    return (0, int(stem)) if stem.isdecimal() else (1, name)


def read_photos(source):
    extensions = ('.jpg', '.jpeg')
    if source.is_dir():
        names = [file.name for file in source.iterdir() if file.is_file() and file.suffix.lower() in extensions]
        for name in sorted(names, key=photo_order):
            yield name, (source / name).read_bytes()
    else:
        with ZipFile(source) as archive:
            names = [name for name in archive.namelist() if Path(name).suffix.lower() in extensions]
            for name in sorted(names, key=photo_order):
                yield Path(name).name, archive.read(name)


def run(args):
    board = board_points(7, 7, args.square_mm / 1000)
    names, images, rejected, portrait = [], [], [], []
    measurement_image, measurement_corners, size = None, None, None
    for name, photo in read_photos(args.photos):
        image = cv2.imdecode(np.frombuffer(photo, np.uint8),
                             cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError('Could not read ' + name)
        h, w = image.shape[:2]
        if h > w:
            portrait.append(name)
            continue
        if size is not None and size != (w, h):
            raise ValueError('Landscape photos must have the same resolution')
        size = (w, h)
        corners = tablet_corners(image)
        if corners is None:
            rejected.append(name)
        elif name == args.measurement:
            measurement_image, measurement_corners = image, corners
        else:
            names.append(name)
            images.append(corners)
        print(name, 'found' if corners is not None else 'not found', flush=True)
    measurement_name = args.measurement
    if args.markers is not None:
        measurement_image = cv2.imdecode(np.fromfile(args.markers, np.uint8),
                                        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if measurement_image is None:
            raise ValueError('Could not read ' + str(args.markers))
        measurement_corners = tablet_corners(measurement_image)
        measurement_name = args.markers.name
    if measurement_corners is None:
        raise ValueError('No usable corners in the measurement photo')

    objects = [board] * len(images)
    report = calibration_report(objects, images, size, args.max_error)
    report.update(image_names=names, detection_failed=rejected, portrait_photos=portrait,
                  measurement_photo=measurement_name, square_m=args.square_mm / 1000)
    save_json(args.out / 'calibration.json', report)
    np.savez_compressed(args.out / 'observations.npz', object_points=objects,
                        image_points=images, image_size=size)

    subset = np.linspace(0, len(images) - 1, min(12, len(images)), dtype=int)
    reduced = calibration_report([board] * len(subset), [images[i] for i in subset], size)
    reduced['image_names'] = [names[i] for i in subset]
    save_json(args.out / 'calibration-12.json', reduced)

    image_size = measurement_image.shape[:2][::-1]
    K_before = resize_intrinsics(report['K_before'], size, image_size)
    K_after = resize_intrinsics(report['K'], size, image_size)
    before = cv2.undistort(measurement_image, K_before, np.array(report['distortion_before']))
    after = cv2.undistort(measurement_image, K_after, np.array(report['distortion']))
    scale = min(1.0, 920 / image_size[0])
    panels = [caption(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), title)
              for image, title in [(measurement_image, 'Original'), (before, 'All views'), (after, 'Filtered views')]]
    save_image(args.out / 'undistort.png', np.hstack(panels))

    truth_mm = args.length_mm if args.length_mm is not None else 6 * args.square_mm
    truth_source = 'ruler' if args.length_mm is not None else 'six measured cells'
    measurement(measurement_image, measurement_corners, board, report,
                truth_mm / 1000, truth_source, args.out, markers=args.markers is not None)


def main():
    parser = argparse.ArgumentParser(description='Calibrate from the tablet photos')
    parser.add_argument('photos', type=Path, help='Folder with calibration JPEGs or a ZIP archive')
    parser.add_argument('--square-mm', type=float, required=True)
    measurement_source = parser.add_mutually_exclusive_group(required=True)
    measurement_source.add_argument('--measurement', help='Use six squares in one of the calibration photos')
    measurement_source.add_argument('--markers', type=Path, help='Separate image with two red dots')
    parser.add_argument('--length-mm', type=float)
    parser.add_argument('--max-error', type=float)
    parser.add_argument('--out', type=Path, default=Path('out/photos'))
    args = parser.parse_args()
    if args.markers is not None and args.length_mm is None:
        parser.error('--markers requires --length-mm')
    if args.length_mm is not None and args.length_mm <= 0:
        parser.error('--length-mm must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(0)
    run(args)


if __name__ == '__main__':
    main()
