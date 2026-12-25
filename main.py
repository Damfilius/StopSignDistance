import os
import argparse
import cv2 as cv
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from monovideoodometery import MonoVideoOdometery
from detector.process_image import StopSignDetector


def calculate_closest_points(src1, dir1, src2, dir2, baseline):
    """
    Calculating closest points on the 2 rays
    """

    coeff1 = -(dir1 @ dir2) * (dir2 @ baseline) + (dir1 @ baseline) * (dir2 @ dir2)
    coeff2 = (dir1 @ dir2) * (dir1 @ baseline) - (dir2 @ baseline) * (dir1 @ dir1)
    denom = (dir1 @ dir1) * (dir2 @ dir2) - (dir1 @ dir2) * (dir1 @ dir2)
    coeff1, coeff2 = coeff1 / denom, coeff2 / denom
    return src1 + coeff1 * dir1, src2 + coeff2 * dir2


def invert_homogeneous_K(K_hom):
    """
    Inverts a camera intrinsic matrix
    """

    fx, s, cx = K_hom[0, 0], K_hom[0, 1], K_hom[0, 2]
    fy, cy = K_hom[1, 1], K_hom[1, 2]

    K_inv = np.eye(4, dtype=K_hom.dtype)
    K_inv[0, 0] = 1.0 / fx
    K_inv[0, 1] = -s / (fx * fy)
    K_inv[0, 2] = (s * cy - cx * fy) / (fx * fy)
    K_inv[1, 1] = 1.0 / fy
    K_inv[1, 2] = -cy / fy

    return K_inv


def calculate_ss_coord(pose1, pose2, coord1, coord2, intrinsics):
    """
    Calculate depth of a 3D point based on ray internsection
    """

    # calculating the intrinsic inverse
    intrinsics = np.vstack((intrinsics, np.array([0, 0, 0])))
    intrinsics = np.column_stack((intrinsics, np.array([0, 0, 0, 1])))
    inv_intrinsics = cv.invert(intrinsics)
    inv_intrinsics = np.delete(inv_intrinsics[1], -1, axis=1)

    # getting the ray directions
    coord1, coord2 = np.array([coord1[0], coord1[1], 1]), np.array(
        [coord2[0], coord2[1], 1]
    )
    ray1, ray2 = inv_intrinsics @ coord1, inv_intrinsics @ coord2
    ray1, ray2 = np.delete(ray1, -1, axis=0), np.delete(ray2, -1, axis=0)

    # calculating the baeline
    baseline = np.subtract(pose2, pose1)

    # calculating the closest point
    closest1, closest2 = calculate_closest_points(pose1, ray1, pose2, ray2, baseline)
    return (closest1 + closest2) / 2


def choose_camera_poses(stop_sign: list[tuple]):
    """
    Choose 2 camera poses from the list of camera poses from which we can determine the depth
    """

    # get indices of confident enough predictions
    mean_confidences = np.array([np.mean(confs) for (_, _, confs) in stop_sign])
    CONF_THRESHOLD = 0.2
    max_confidence = mean_confidences.max()
    conf_inds = np.argwhere(
        mean_confidences >= (max_confidence - CONF_THRESHOLD)
    ).flatten()
    conf_stop_sign = []
    for i in conf_inds:
        conf_stop_sign.append(stop_sign[i])

    # now choose the pose pair with the largest baseline distance
    return conf_stop_sign[0], conf_stop_sign[-1]

    """
    We are assuming that the poses are already sorted (in most cases they are) thus
    we can just select the first and the last baseline
    Alternatively we can just create a convex hull and use the rotating calipers method

    coords = np.array([pose[0],pose[2] for (pose, _, _) in stop_sign])
    hull = cv.convexHull(coords)
    coords_indices = rotating_calipers(hull)
    """


def get_bbox_centre(xyxy_bbox):
    [x1, y1, x2, y2] = xyxy_bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def calculate_ss_locations(stop_signs: list[list[tuple]], intrinsics: np.ndarray):
    """
    Calculate stop sign locations
    """

    locations_cache = {}
    for i in range(len(stop_signs) - 1):

        stop_sign_a = stop_signs[i]
        if i in locations_cache:
            ss1 = locations_cache[i]
        else:
            # choose "representative" camera poses for stop sign
            (pose_a_1, bbox_a_1, _), (pose_a_2, bbox_a_2, _) = choose_camera_poses(
                stop_sign_a
            )
            centre_a_1 = get_bbox_centre(bbox_a_1[0])
            centre_a_2 = get_bbox_centre(bbox_a_2[0])
            ss1 = calculate_ss_coord(
                pose_a_1, pose_a_2, centre_a_1, centre_a_2, intrinsics
            )
            locations_cache[i] = (ss1, (pose_a_1, bbox_a_1), (pose_a_2, bbox_a_2))

        # calculate for the second stop sign
        stop_sign_b = stop_signs[i + 1]
        (pose_b_1, bbox_b_1, _), (pose_b_2, bbox_b_2, _) = choose_camera_poses(
            stop_sign_b
        )
        centre_b_1 = get_bbox_centre(bbox_b_1[0])
        centre_b_2 = get_bbox_centre(bbox_b_2[0])
        ss2 = calculate_ss_coord(pose_b_1, pose_b_2, centre_b_1, centre_b_2, intrinsics)
        locations_cache[i + 1] = (ss2, (pose_b_1, bbox_b_1), (pose_b_2, bbox_b_2))

    # get your poses from the cache
    assert len(locations_cache) == len(stop_signs)
    return list(locations_cache.values())


def calculate_ss_distances(locations: list[tuple]):
    """
    Calculate the stop sign distance
    locations - array containing 3-tuples: stop sign location, camera pose 1, camera pose 2

    Returns:
        1) stop sign locations
        2) distances between consecutive stop signs
        3) camera poses selected for each stop sign
    """

    if len(locations) <= 1:
        print(f"Only {len(locations)} stop signs found.")
        return 0

    # calculate pairwise distances
    distances = []
    for i in range(len(locations) - 1):
        ss1, ss2 = locations[i][0], locations[i + 1][0]
        ss_distance = np.linalg.norm(ss2 - ss1)
        distances.append(ss_distance)

    return distances


def display_bboxes(img, bboxes):
    """
    Display stop sign bounding boxes

    bounding boxes and their confidence scores
    """

    for bbox in bboxes:
        [x1, y1, x2, y2] = bbox
        img = cv.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)

    return img


def get_bboxes(detections):
    """
    Get bounding boxes from YOLO prediction
    """

    bboxes, confs = [], []
    for detection in detections:
        box = detection.boxes.xyxy.cpu().squeeze().numpy() 
        conf = detection.boxes.conf.cpu().numpy()
        bboxes.append(box)
        confs.append(conf)

    return bboxes, confs


def get_leftmost_coord(box):
    [x1, y1, _, y2] = box
    return (x1, (y1 + y2) / 2)


def get_rightmost_coord(box):
    [_, y1, x2, y2] = box
    return (x2, (y1 + y2) / 2)


def get_translation_factor(locations, intrinsics):
    """
    Calculate the average width of the stop signs in the arbitrary 3D world
    """

    pixel_widths = np.array([])
    for location in locations:
        _, (pose1, box1), (pose2, box2) = location
        l1, l2 = get_leftmost_coord(box1[0]), get_leftmost_coord(box2[0])
        r1, r2 = get_rightmost_coord(box1[0]), get_rightmost_coord(box2[0])
        loc_left = calculate_ss_coord(pose1, pose2, l1, l2, intrinsics)
        loc_right = calculate_ss_coord(pose1, pose2, r1, r2, intrinsics)
        d = np.linalg.norm(np.subtract(loc_right, loc_left))
        pixel_widths = np.append(pixel_widths, d)

    return np.average(pixel_widths)


def get_metres(locations, distances, intrinsics):
    """
    Translate all distances to metres
    """

    width = get_translation_factor(locations, intrinsics)
    metres = []
    for d in distances:
        metres.append((d / width) * 0.8)

    return metres


def main(args):

    img_path = args.img_path

    focal = (args.fc[0], args.fc[1])
    pp = (args.pp[0], args.pp[1])
    camera_matrix = np.array([[focal[0], 0, pp[0]], [0, focal[1], pp[1]], [0, 0, 1]])
    R_total = np.zeros((3, 3))
    t_total = np.empty(shape=(3, 1))

    # Parameters for lucas kanade optical flow
    lk_params = dict(
        winSize=(21, 21),
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    # Create some random colors
    color = np.random.randint(0, 255, (5000, 3))

    vo = MonoVideoOdometery(img_path, focal, pp, lk_params)
    traj = np.zeros(shape=(600, 800, 3))

    flag = False

    # detector = StopSignDetector()
    detector = YOLO("yolo26s.pt")
    # detections = model.predict("images/preprocessed/0302.jpeg", classes=[11], conf=0.25)
    # test_img = cv.imread("images/preprocessed/0302.jpeg")
    # test_img = display_bboxes(test_img, detections)
    # cv.imshow("test img", test_img)
    # cv.waitKey(0)
    stop_sign_poses = []
    stop_sign_count = 0
    FRAME_THRESHOLD = 10  # number of undetected frames that need to pass to consider a detection as a new stop sign
    undetected = 0  # number of consecutive frames where 0 stop signs were detected

    # test last function
    # stop_sign_poses = [
    #     [
    #         ([39.419, -0.92827, 22.755], [[1855, 471.7, 1918.8, 550.51]]),
    #         ([40.105, -0.92687, 23.483], [[1813.5, 470.92, 1896.1, 548.89]]),
    #         ([39.479, -0.93832, 22.703], [[1776.6, 467.75, 1859.7, 547.37]]),
    #     ],
    #     [
    #         ([39.419, -0.92827, 22.755], [[1855, 471.7, 1918.8, 550.51]]),
    #         ([40.105, -0.92687, 23.483], [[1813.5, 470.92, 1896.1, 548.89]]),
    #         ([39.479, -0.93832, 22.703], [[1776.6, 467.75, 1859.7, 547.37]]),
    #     ],
    #     [
    #         ([39.419, -0.92827, 22.755], [[1855, 471.7, 1918.8, 550.51]]),
    #         ([40.105, -0.92687, 23.483], [[1813.5, 470.92, 1896.1, 548.89]]),
    #         ([39.479, -0.93832, 22.703], [[1776.6, 467.75, 1859.7, 547.37]]),
    #     ],
    # ]
    # ss_locations, distances = calculate_stop_sign_distance(
    #     stop_sign_poses, camera_matrix
    # )

    while vo.hasNextFrame():
        frame = vo.current_frame
        k = cv.waitKey(1)
        if k == 27:  # Escape key to stop
            break

        if k == 121:  # 'y' key to toggle flow lines
            flag = not flag
            toggle_out = lambda flag: "On" if flag else "Off"
            print("Flow lines turned ", toggle_out(flag))
            mask = np.zeros_like(vo.old_frame)
            mask = np.zeros_like(vo.current_frame)

        vo.process_frame()

        # get the camera pose
        mono_coord = vo.get_mono_coordinates()

        traj_color = [0, 255, 0]

        # if its the first detection or number of frames without detections exceed a threshold, count a new stop sign
        stop_signs = detector.predict(frame, classes=[11], conf=0.25)
        ss_bboxes, confs = get_bboxes(stop_signs)
        if len(stop_signs[0].boxes.xyxy) > 0:
            frame = display_bboxes(frame, ss_bboxes)
            if stop_sign_count == 0 or undetected > FRAME_THRESHOLD:
                stop_sign_count += 1
                undetected = 0
                stop_sign_poses.append([])
            stop_sign_poses[stop_sign_count - 1].append((mono_coord, ss_bboxes, confs))
            traj_color = [0, 0, 255]
        else:
            undetected += 1

        # display the image
        cv.imshow("frame", frame)

        # print(vo.get_mono_coordinates())
        print("x: {}, y: {}, z: {}".format(*[str(pt) for pt in mono_coord]))
        draw_x, draw_y, draw_z = [int(round(x)) for x in mono_coord]
        traj = cv.circle(traj, (draw_x + 400, draw_z + 100), 1, traj_color, 4)

        cv.imshow("trajectory", traj)
    else:
        print(f"FOUND TOTAL OF {stop_sign_count} STOP SIGNS")

        # calculate stop sign positions, their distances and the selected poses
        locations = calculate_ss_locations(stop_sign_poses, camera_matrix)
        distances = calculate_ss_distances(locations)
        print(f"LOCATIONS: {[location[0] for location in locations]}")
        print(f"DISTANCES: {distances}")

        # translate your distance to metres
        metres = get_metres(locations, distances, camera_matrix)
        print(f"DISTANCE IN METRES: {metres}")

        # plot your stop sign positions
        for ss in locations:
            [draw_x, _, draw_z] = ss[0]
            traj = cv.circle(
                traj, (int(draw_x) + 400, int(draw_z) + 100), 1, [255, 0, 0], 4
            )

        # display the final image
        cv.imshow("trajectory", traj)
        cv.waitKey(0)

    # window cleanup
    cv.imwrite("./images/trajectory.png", traj)
    cv.destroyAllWindows()


if __name__ == "__main__":
    # Argument parser
    parser = argparse.ArgumentParser(
        description="Process paths for image and pose data."
    )
    parser.add_argument(
        "--img-path",
        dest="img_path",
        type=str,
        default="./images",
        help="Path to the image directory",
    )
    parser.add_argument("--fc", type=float, nargs=2)
    parser.add_argument("--pp", type=float, nargs=2)
    parser.add_argument("--dt", type=float, nargs=4)
    args = parser.parse_args()

    # Warning message if the default paths are used
    if args.img_path == "./images":
        print(
            "Warning: Using default path './images'. Specify --img_path to use custom path."
        )

    # run odometry and calculate distances between stop signs
    main(args)
