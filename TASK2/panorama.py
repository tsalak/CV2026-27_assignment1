#####TUWIEN - CV: Task2 - Image Stitching
#####Group number: 14
from typing import List
from scipy import ndimage
import matplotlib.pyplot as plt
import numpy as np
import cv2


def get_simple(images: List[np.ndarray], width: int, height: int, H: List[np.ndarray], T: np.ndarray) -> np.ndarray:
    """
    Stitch the final panorama with the calculated panorama extents
    by transforming every image to the same coordinate system as the center image. Use the dot product
    of the translation matrix 'T' and the homography per image 'H' as transformation matrix.
    HINT: cv2.warpPerspective(..), cv2.addWeighted(..)
    
    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    width : int
        width of panorama (in pixel)
    height : int
        height of panorama (in pixel)
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])
    T : np.ndarray
        translation matrix for panorama ([3 x 3])

    Returns
    ---------
    np.ndarray
        (result) panorama image ([height x width x 3])
    """
    
    # student_code start
    result = np.zeros((height, width, 3), dtype=images[0].dtype)
    for image, homography in zip(images, H):
        transformed = cv2.warpPerspective(image, T.dot(homography), (width, height))
        result = cv2.addWeighted(result, 1.0, transformed, 1.0, 0.0)
    # student_code end
        
    return result


def get_blended(images: List[np.ndarray], width: int, height: int, H: List[np.ndarray], T: np.ndarray) -> np.ndarray:
    """
    Use the equation from the assignment description to overlay transformed
    images by blending the overlapping colors with the respective alpha values
    HINT: ndimage.distance_transform_edt(..)
    
    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    width : int
        width of panorama (in pixel)
    height : int
        height of panorama (in pixel)
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])
    T : np.ndarray
        translation matrix for panorama ([3 x 3])

    Returns
    ---------
    np.ndarray
        (result) blended panorama image ([height x width x 3])
    """
    
    # student_code start
    num_sum = np.zeros((height, width, 3))
    denom_sum = np.zeros((height, width))

    for image, homography in zip(images, H):
        img_height, img_width, _ = image.shape

        transform = T.dot(homography)
        transformed = cv2.warpPerspective(image, transform, (width, height))
        mask = cv2.warpPerspective(np.ones((img_height, img_width)), transform, (width, height))

        alpha = ndimage.distance_transform_edt(mask)
        num_sum += transformed * alpha[:, :, None]
        denom_sum += alpha

    result = np.where(denom_sum[:, :, None] > 0., num_sum / denom_sum[:, :, None], 0.).astype(np.uint8)
    # student_code end

    return result
