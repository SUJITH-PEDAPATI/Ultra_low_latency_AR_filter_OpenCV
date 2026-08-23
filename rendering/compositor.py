## Importing the libraries
import cv2
import numpy as np

def alpha_composite(frame,overlay,x,y):
    """
    We Super Impose the Overlay image onto the frame with the help of the x,y coordinates provided
    """
    if overlay is None: 
        return

    overlay_height,overlay_width = overlay.shape[:2]
    image_height,image_width = frame.shape[:2]

    ## If the coordinates are completely outside the image coordinates
    if x >= image_width or y >= image_height :
        return

    if x + overlay_width <= 0 or y + overlay_height <= 0:
        return

    # Clip Overlay coordinates to frame
    x1 = max(x,0)
    y1 = max(y,0)

    x2 = min(x+overlay_width,image_width)
    y2 = min(y+overlay_height,image_height)

    overlay_x1 = x1 - x
    overlay_y1 = y1 - y
    overlay_x2 = overlay_x1 + (x2 - x1)
    overlay_y2 = overlay_y1 + (y2 - y1)

    overlay_crop = overlay[
        overlay_y1:overlay_y2,
        overlay_x1:overlay_x2
    ]

    ## Splitting RGBA
    overlay_rgb = overlay_crop[:,:,:3]
    alpha = overlay_crop[:,:,3:4]/255.0

    frame_crop = frame[y1:y2, x1:x2]

    ## Alpha Blending
    blended = (
        overlay_rgb*alpha + (frame_crop*(1.0-alpha))
    ).astype(np.uint8)

    frame[y1:y2, x1:x2] = blended

