import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from calib3d import (
    board_pose, calibration_report, detect_board, disparity_metrics, plane_measure,
    point_cloud, read_image, sgbm, stereo_depth, write_ply,
)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_image(path, image):
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Could not encode ' + str(path))
    encoded.tofile(path)


def caption(image, text):
    panel = cv2.copyMakeBorder(image, 25, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    cv2.putText(panel, text, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def color_map(values, maximum):
    valid = np.isfinite(values)
    levels = 255 * np.clip(np.where(valid, values, 0) / maximum, 0, 1)
    image = cv2.applyColorMap(levels.astype(np.uint8), cv2.COLORMAP_TURBO)
    image[~valid] = 0
    return image


def stereo_experiment(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    left, right = [read_image(folder / f'{side}.png') for side in ('left', 'right')]
    gray_left, gray_right = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) for img in (left, right)]
    shift, _ = cv2.phaseCorrelate(gray_left, gray_right)
    with np.load(folder / 'gt.npz', allow_pickle=False) as data:
        truth, mask, K = data['disparity'], data['valid'].astype(bool), data['K']
        focal, baseline, doffs = float(K[0, 0]), float(data['baseline_m']), float(data['doffs'])

    chosen = (32, 5)
    trials = []
    for count, block in [(16, 5), (32, 3), chosen, (32, 9), (64, 5)]:
        current = sgbm(left, right, count, block)
        metrics = disparity_metrics(current, truth, mask)
        trials.append(dict(num_disparities=count, block_size=block, **metrics))
        if (count, block) == chosen:
            disparity = current
            chosen_metrics = metrics

    depth = stereo_depth(disparity, focal, baseline, doffs)
    truth = np.where(mask, truth, np.nan)
    gt_depth = stereo_depth(truth, focal, baseline, doffs)
    roi = np.s_[32:64, 96:160]
    roi_truth, roi_depth = gt_depth[roi], depth[roi]
    roi_valid = np.isfinite(roi_truth)
    roi_covered = roi_valid & np.isfinite(roi_depth)
    depth_stats = dict(truth_mean_m=float(roi_truth[roi_covered].mean()),
                       prediction_mean_m=float(roi_depth[roi_covered].mean()),
                       mae_m=float(np.abs(roi_truth[roi_covered] - roi_depth[roi_covered]).mean()),
                       coverage_pct=100 * float(roi_covered.sum() / roi_valid.sum()))
    np.savez_compressed(out / 'result.npz', disparity=disparity, depth_m=depth)
    write_ply(out / 'cloud.ply', point_cloud(depth, K), left)
    save_json(out / 'metrics.json', chosen_metrics)

    top = np.hstack((caption(left, 'Left image'),
                     caption(color_map(disparity, 16), 'Disparity 0-16 px'),
                     caption(color_map(depth, 10), 'Depth 0-10 m')))
    bottom = np.hstack((caption(right, 'Right image'),
                        caption(color_map(truth, 16), 'GT disparity 0-16 px'),
                        caption(color_map(gt_depth, 10), 'GT depth 0-10 m')))
    save_image(out / 'maps.png', np.vstack((top, bottom)))
    save_image(out / 'prediction_mask.png', np.isfinite(disparity).astype(np.uint8) * 255)
    save_image(out / 'gt_mask.png', mask.astype(np.uint8) * 255)
    return dict(shift_px=shift, trials=trials, depth_roi=depth_stats)


def calibration_experiment(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    columns, rows, square_m = 7, 5, 0.03
    objects, images, size, names = detect_board(folder / 'boards', columns, rows, square_m)
    report = calibration_report(objects, images, size, max_error=0.30)
    report['image_names'] = names
    save_json(out / 'calibration.json', report)
    subset = np.linspace(0, len(objects) - 1, 12, dtype=int)
    reduced = calibration_report([objects[i] for i in subset], [images[i] for i in subset], size)
    reduced['image_names'] = [names[i] for i in subset]
    save_json(out / 'calibration-12.json', reduced)

    K, dist = np.array(report['K']), np.array(report['distortion'])
    image = read_image(folder / 'boards' / names[0])
    before = cv2.undistort(image, np.array(report['K_before']), np.array(report['distortion_before']))
    after = cv2.undistort(image, K, dist)
    save_image(out / 'undistort.png', np.hstack((caption(image, 'Original'),
                                               caption(before, 'All views'), caption(after, 'Filtered views'))))

    rvec, tvec, corners, error = board_pose(image, K, dist, columns, rows, square_m)
    pixels = corners[[1, 5]].reshape(-1, 2)
    points = plane_measure(pixels, K, dist, rvec, tvec)
    length = float(np.linalg.norm(points[1] - points[0]))
    truth = 4 * square_m
    result = dict(K=K.tolist(), distortion=dist.tolist(), rvec=rvec.ravel().tolist(),
                  tvec_m=tvec.ravel().tolist(), pixels=pixels.tolist(), truth_length_m=truth,
                  length_m=length, relative_error_pct=100 * abs(length - truth) / truth,
                  board_origin_distance_m=float(np.linalg.norm(tvec)), reprojection_rms_px=float(error))
    save_json(out / 'measure.json', result)

    start, end = [tuple(point) for point in np.rint(pixels).astype(int)]
    cv2.line(image, start, end, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.circle(image, start, 4, (0, 255, 255), -1)
    cv2.circle(image, end, 4, (0, 255, 255), -1)
    save_image(out / 'measurement.png', image)


def main():
    parser = argparse.ArgumentParser(description='Reproduce the HW4 sample experiments')
    default_samples = Path('sample_data') if Path('sample_data').is_dir() else Path('../sample_data')
    parser.add_argument('--samples', type=Path, default=default_samples)
    parser.add_argument('--out', type=Path, default=Path('out'))
    args = parser.parse_args()

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(0)
    calibration_experiment(args.samples / 'case1', args.out / 'sample-calibration')
    summary = {}
    for name in ('case1', 'case2', 'case3'):
        summary[name] = stereo_experiment(args.samples / name, args.out / 'stereo' / name)
    save_json(args.out / 'stereo' / 'comparison.json', summary)


if __name__ == '__main__':
    main()
