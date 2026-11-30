#####TUWIEN - CV: Task2 - Image Stitching
#####Group number: 14
from typing import List, Tuple
from numpy.linalg import inv
import numpy as np
import mapping
import random
import cv2


def get_geometric_transform(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """
    Calculate a homography from the first set of points (p1) to the second (p2)

    Parameters
    ----------
    p1 : np.ndarray
        first set of points
    p2 : np.ndarray
        second set of points
    
    Returns
    ----------
    np.ndarray
        homography from p1 to p2
    """

    num_points = len(p1)
    A = np.zeros((2 * num_points, 9))
    for p in range(num_points):
        first = np.array([p1[p, 0], p1[p, 1], 1])
        A[2 * p] = np.concatenate(([0, 0, 0], -first, p2[p, 1] * first))
        A[2 * p + 1] = np.concatenate((first, [0, 0, 0], -p2[p, 0] * first))
    U, D, V = np.linalg.svd(A)
    H = V[8].reshape(3, 3)

    # homography from p1 to p2
    return (H / H[-1, -1]).astype(np.float32)


def get_transform(kp1: List[cv2.KeyPoint], kp2: List[cv2.KeyPoint], matches: List[cv2.DMatch]) -> Tuple[np.ndarray, List[int]]:
    """
    Estimate the homography between two set of keypoints by implementing the RANSAC algorithm
    HINT: random.sample(..), transforms.get_geometric_transform(..), cv2.perspectiveTransform(..)

    Parameters
    ----------
    kp1 : List[cv2.KeyPoint]
        keypoints left image ([number_of_keypoints] - KeyPoint)
    kp2 :  List[cv2.KeyPoint]
        keypoints right image ([number_of_keypoints] - KeyPoint)
    matches : List[cv2.DMatch]
        indices of matching keypoints ([number_of_matches] - DMatch)
    
    Returns
    ----------
    np.ndarray
        homographies from left (kp1) to right (kp2) image ([3 x 3] - float)
    List[int]
        inliers : list of indices, inliers in 'matches' ([number_of_inliers x 1] - int)
    """

    # student_code start
    p1_all = np.array([kp1[match.queryIdx].pt for match in matches])
    p2_all = np.array([kp2[match.trainIdx].pt for match in matches])
    max_inliers = 0
    best_inliers_mask = None
    
    for _ in range(1000):
        idx = random.sample(range(len(matches)), 4)
        p1 = p1_all[idx]
        p2 = p2_all[idx]
        trans = get_geometric_transform(p1, p2)
        pts1_transformed = cv2.perspectiveTransform(p1_all.reshape(-1, 1, 2), trans).reshape(-1, 2)

        distances = np.linalg.norm(pts1_transformed - p2_all, axis=1)
        inliers_mask = distances < 5
        num_inliers = np.sum(inliers_mask)

        if num_inliers > max_inliers:
            max_inliers = num_inliers
            best_inliers_mask = inliers_mask

    best_p1 = p1_all[best_inliers_mask]
    best_p2 = p2_all[best_inliers_mask]
    trans = get_geometric_transform(best_p1, best_p2)
    inliers = np.where(best_inliers_mask)[0].tolist()
    # student_code end

    return trans, inliers


def to_center(desc: List[np.ndarray], kp: List[cv2.KeyPoint]) -> List[np.ndarray]:
    """
    Prepare all homographies by calculating the transforms from all other images
    to the reference image of the panorama (center image)
    First use mapping.calculate_matches(..) and get_transform(..) to get homographies between
    two consecutive images from left to right, then calculate and return the homographies to the center image
    HINT: inv(..), pay attention to the matrix multiplication order!!
    
    Parameters
    ----------
    desc : List[np.ndarray]
        list of descriptors ([number_of_images x num_of_keypoints, 128] - float)
    kp : List[cv2.KeyPoint]
        list of keypoints ([number_of_images x number_of_keypoints] - KeyPoint)
    
    Returns
    ----------
    List[np.ndarray]
        (H_center) list of homographies to the center image ( [number_of_images x 3 x 3] - float)
    """

    # student_code start
    center = len(desc) // 2
    H_center = [np.eye(3) for _ in range(len(desc))]

    for i in range(center - 1, -1, -1):
        matches = mapping.calculate_matches(desc[i], desc[i + 1])
        trans, _ = get_transform(kp[i], kp[i + 1], matches)
        H_center[i] = H_center[i + 1].dot(trans)

    for i in range(center + 1, len(desc)):
        matches = mapping.calculate_matches(desc[i - 1], desc[i])
        trans, _ = get_transform(kp[i - 1], kp[i], matches)
        H_center[i] = inv(trans).dot(H_center[i - 1])
    # student_code end

    return H_center


def get_panorama_extents(images: List[np.ndarray], H: List[np.ndarray]) -> Tuple[np.ndarray, int, int]:
    """
    Calculate the extent of the panorama by transforming the corners of every image
    and geht the minimum and maxima in x and y direction, as you read in the assignment description.
    Together with the panorama dimensions, return a translation matrix 'T' which transfers the
    panorama in a positive coordinate system. Remember that the origin of opencv images is in the upper left corner
    HINT: cv2.perspectiveTransform(..)

    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])

    Returns
    ---------
    np.ndarray
        T : transformation matrix to translate the panorama to positive coordinates ([3 x 3])
    int
        width of panorama (in pixel)
    int
        height of panorama (in pixel)
    """

    # student_code start
    transformed_corners = []
    for image, homography in zip(images, H):
        height, width = image.shape[:2]
        corners = np.array([[0., 0.], [width, 0.], [width, height], [0., height]])[:, None, :]
        transformed = cv2.perspectiveTransform(corners, homography)
        transformed_corners.append(transformed.reshape(-1, 2))

    all_corners = np.vstack(transformed_corners)
    min_x = np.min(all_corners[:, 0])
    min_y = np.min(all_corners[:, 1])
    max_x = np.max(all_corners[:, 0])
    max_y = np.max(all_corners[:, 1])

    T = np.array([[1, 0, abs(min_x)], [0, 1, abs(min_y)], [0, 0, 1]])
    width = int(np.ceil(max_x - min_x))
    height = int(np.ceil(max_y - min_y))
    # student_code end

    return T, width, height

import dataset
import transforms
import panorama

data_path = 'TASK2/data/campus_rot'
images, keypoints, descriptors = dataset.get_panorama_data(data_path)
homographies_to_center = transforms.to_center(descriptors, keypoints)
T, width, height = transforms.get_panorama_extents(images, homographies_to_center)
blended_panorama_img = panorama.get_blended(images, width, height, homographies_to_center, T)

