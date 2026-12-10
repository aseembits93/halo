"""Implement exact cv2 RETR_EXTERNAL / CHAIN_APPROX_NONE using custom CUDA kernels."""


def find_contours(mask):
    """CUDA uint8 [H,W] -> four CUDA int32 buffers.

    points: [point_capacity,2], all boundary (x,y) points in exact OpenCV order.
    offsets: [contour_capacity+1], packed point offsets, starting at zero.
    hierarchy: [contour_capacity,4], next/prev/child/parent; child and parent are -1.
    counts: [2], number of contours and number of used points.

    Only used prefixes are returned to CPU by the trusted transport. Capacity
    bounds: points <= 8*H*W, contours <= H*W. Inputs must not be mutated.
    """
    raise NotImplementedError("write custom CUDA C++/PTX kernels")
