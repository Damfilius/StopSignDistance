from inspect import currentframe
import numpy as np
import cv2
import os


class MonoVideoOdometery(object):
    def __init__(
        self,
        img_file_path,
        focal_length,
        pp,
        dt,
        lk_params=dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            minEigThreshold=1e-4,
        ),
    ):
        """
        Arguments:
            img_file_path {str} -- File path that leads to image sequences
            pose_file_path {str} -- File path that leads to true poses from image sequence

        Keyword Arguments:
            focal_length {float} -- Focal length of camera used in image sequence (default: {718.8560})
            pp {tuple} -- Principal point of camera in image sequence (default: {(607.1928, 185.2157)})
            lk_params {dict} -- Parameters for Lucas Kanade optical flow (default: {dict(winSize  = (21,21), criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))})
            detector {cv2.FeatureDetector} -- Most types of OpenCV feature detectors (default: {cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True)})

        Raises:
            ValueError -- Raised when file either file paths are not correct, or img_file_path is not configured correctly
        """

        self.file_path = img_file_path

        # self.detector = cv2.SIFT_create(contrastThreshold=0.08)
        # self.detector = cv2.FastFeatureDetector_create(
        #     threshold=15,
        #     nonmaxSuppression=True,
        #     type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16
        # )

        # shi-thomasi corners
        self.feature_params = dict(
            maxCorners=3000,
            qualityLevel=0.05,
            minDistance=7,
            blockSize=7,
            useHarrisDetector=False,
        )
        # self.feature_params = dict(
        #     maxCorners=3000,
        #     qualityLevel=0.005,
        #     minDistance=7,
        #     blockSize=7,
        #     useHarrisDetector=True,
        #     k=0.04
        # )

        self.lk_params = lk_params
        self.focal = focal_length
        self.pp = pp
        self.dt = np.array(dt)
        self.camera_matrix = np.array(
            [[self.focal[0], 0, pp[0]], [0, self.focal[1], pp[1]], [0, 0, 1]]
        )
        self.R = np.eye(3)
        self.t = np.zeros(shape=(3, 1))
        self.id = 0
        self.n_features = 0

        try:
            if not all(
                [(".png" in x or ".jpeg" in x) for x in os.listdir(img_file_path)]
            ):
                raise ValueError(
                    "img_file_path is not correct and does not exclusively png files"
                )
        except Exception as e:
            print(e)
            raise ValueError(
                "The designated img_file_path does not exist, please check the path and try again"
            )

        # try:
        #    with open(pose_file_path) as f:
        #        self.pose = f.readlines()
        # except Exception as e:
        #    print(e)
        #    raise ValueError("The pose_file_path is not valid or did not lead to a txt file")

        self.process_frame()

    def hasNextFrame(self):
        """Used to determine whether there are remaining frames
           in the folder to process

        Returns:
            bool -- Boolean value denoting whether there are still
            frames in the folder to process
        """

        return self.id < len(os.listdir(self.file_path))

    def detect(self, img):
        """Used to detect features and parse into useable format


        Arguments:
            img {np.ndarray} -- Image for which to detect keypoints on

        Returns:
            np.array -- A sequence of points in (x, y) coordinate format
            denoting location of detected keypoint
        """

        # p0 = self.detector.detect(img)
        p0 = cv2.goodFeaturesToTrack(img, mask=None, **self.feature_params)
        return p0

        # return np.array([x.pt for x in p0], dtype=np.float32).reshape(-1, 1, 2)

    def visual_odometery(self):
        """
        Used to perform visual odometery. If features fall out of frame
        such that there are less than 2000 features remaining, a new feature
        detection is triggered.
        """

        old_frame = cv2.cvtColor(self.old_frame, cv2.COLOR_BGR2GRAY)
        current_frame = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2GRAY)

        # if self.n_features < 1000:
        self.p0 = self.detect(old_frame)

        # Calculate optical flow between frames, st holds status
        # of points from frame to frame
        self.p1, st, err = cv2.calcOpticalFlowPyrLK(
            old_frame, current_frame, self.p0, None, **self.lk_params
        )

        # filter the correspondances
        self.good_old = self.p0[st.ravel() == 1]
        self.good_new = self.p1[st.ravel() == 1]
        self.good_old = self.good_old.reshape(-1, 2)
        self.good_new = self.good_new.reshape(-1, 2)

        # forward-backward optical-flow checking
        p0_back, st_back, err_back = cv2.calcOpticalFlowPyrLK(
            current_frame,
            old_frame,
            self.good_new.reshape(-1, 1, 2),
            None,
            **self.lk_params
        )
        fb_error = np.linalg.norm(self.good_old - p0_back.reshape(-1, 2), axis=1)
        valid = (st_back.ravel() == 1) & (fb_error < 1.0)

        # Save the good points from the optical flow
        self.good_old = self.good_old[valid]
        self.good_new = self.good_new[valid]

        if len(self.good_old) < 8:
            print("Not enough points to estimate essential matrix")
            return

        E, mask = cv2.findEssentialMat(
            points1=self.good_new,
            points2=self.good_old,
            cameraMatrix=self.camera_matrix,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0,
        )

        print("Tracked features:", len(self.good_old))
        # print("RANSAC inliers:", np.sum(mask))
        # print("Inlier ratio:", np.mean(mask))

        # checking the distribution of outliers
        output = np.zeros(shape=self.current_frame.shape)
        for p in self.good_new[mask.ravel() == 1]:
            x, y = p.ravel().astype(int)
            cv2.circle(output, (x, y), 3, (0, 255, 0), -1)

        _, R, t, _ = cv2.recoverPose(
            E=E,
            points1=self.good_old,
            points2=self.good_new,
            cameraMatrix=self.camera_matrix,
            mask=None,
        )

        # If the frame is one of first two, we need to initalize
        # our t and R vectors so behavior is different
        if self.id < 2:
            self.R = R
            self.t = t
        else:
            self.t -= self.R @ R.T @ t
            self.R = self.R @ R.T

        # printing translation and rotation
        angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
        angle = np.degrees(angle)
        print("Translation:", t.ravel())
        print("Rotation angle:", angle)

        # Save the total number of good features
        self.n_features = self.good_new.shape[0]

        # returning the mask
        return output

    def get_mono_coordinates(self):
        # We multiply by the diagonal matrix to fix our vector
        # onto same coordinate axis as true values
        diag = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
        adj_coord = np.matmul(diag, self.t)

        return adj_coord.flatten()

    def process_frame(self):
        """Processes images in sequence frame by frame"""

        mask = None
        if self.id < 2:
            oldname = str().zfill(4) + ".jpeg"
            currname = str(1).zfill(4) + ".jpeg"
            self.old_frame = cv2.imread(os.path.join(self.file_path, oldname))
            self.current_frame = cv2.imread(os.path.join(self.file_path, currname))
            self.old_frame = cv2.undistort(self.old_frame, self.camera_matrix, self.dt)
            self.current_frame = cv2.undistort(
                self.current_frame, self.camera_matrix, self.dt
            )
            mask = self.visual_odometery()
            self.id = 2
        else:
            self.old_frame = self.current_frame
            currname = str(self.id).zfill(4) + ".jpeg"
            self.current_frame = cv2.imread(os.path.join(self.file_path, currname))
            self.current_frame = cv2.undistort(
                self.current_frame, self.camera_matrix, self.dt
            )
            mask = self.visual_odometery()
            self.id += 1

        return mask
