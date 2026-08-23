import cv2
import numpy as np


INPUT_PATH = "assests/test/36164350-std-naruto-anbu-mask-wolf-115629903933jcnen4bes.png"
OUTPUT_PATH = "assests/test/overlay.png"


# -----------------------------------------
# Load image
# -----------------------------------------

img = cv2.imread(INPUT_PATH)

if img is None:
    print("ERROR: Could not load input image.")
    exit()

print("Original shape:", img.shape)

height, width = img.shape[:2]


# -----------------------------------------
# GrabCut mask
# -----------------------------------------

mask = np.zeros(
    (height, width),
    np.uint8
)

# Start by assuming everything is background
mask[:] = cv2.GC_BGD


# -----------------------------------------
# Define probable foreground
# -----------------------------------------

# Leave a border around the image as background.
border = int(min(width, height) * 0.05)

rect = (
    border,
    border,
    width - 2 * border,
    height - 2 * border
)


# -----------------------------------------
# GrabCut
# -----------------------------------------

background_model = np.zeros(
    (1, 65),
    np.float64
)

foreground_model = np.zeros(
    (1, 65),
    np.float64
)

cv2.grabCut(
    img,
    mask,
    rect,
    background_model,
    foreground_model,
    5,
    cv2.GC_INIT_WITH_RECT
)


# -----------------------------------------
# Convert GrabCut result to alpha
# -----------------------------------------

# Definite/probable foreground:
# GC_FGD = 1
# GC_PR_FGD = 3

foreground = np.where(
    (mask == cv2.GC_FGD) |
    (mask == cv2.GC_PR_FGD),
    255,
    0
).astype(np.uint8)


# -----------------------------------------
# Clean mask
# -----------------------------------------

kernel = np.ones(
    (3, 3),
    np.uint8
)

foreground = cv2.morphologyEx(
    foreground,
    cv2.MORPH_OPEN,
    kernel
)

foreground = cv2.morphologyEx(
    foreground,
    cv2.MORPH_CLOSE,
    kernel
)


# -----------------------------------------
# Create RGBA image
# -----------------------------------------

rgba = cv2.cvtColor(
    img,
    cv2.COLOR_BGR2BGRA
)

rgba[:, :, 3] = foreground


# -----------------------------------------
# Save
# -----------------------------------------

success = cv2.imwrite(
    OUTPUT_PATH,
    rgba
)

if success:
    print("SUCCESS!")
    print("Saved:", OUTPUT_PATH)
else:
    print("ERROR: Could not save output.")


# -----------------------------------------
# Verify alpha channel
# -----------------------------------------

alpha = rgba[:, :, 3]

print("Alpha min:", alpha.min())
print("Alpha max:", alpha.max())

transparent_pixels = np.sum(alpha == 0)
opaque_pixels = np.sum(alpha == 255)

print("Transparent pixels:", transparent_pixels)
print("Opaque pixels:", opaque_pixels)


# -----------------------------------------
# Preview
# -----------------------------------------

# OpenCV cannot directly show transparency,
# so create a checkerboard preview.

checkerboard = np.zeros_like(img)

square = 20

for y in range(0, height, square):
    for x in range(0, width, square):

        if ((x // square) + (y // square)) % 2 == 0:
            checkerboard[y:y+square, x:x+square] = 220
        else:
            checkerboard[y:y+square, x:x+square] = 180


alpha_float = alpha.astype(np.float32) / 255.0

foreground_rgb = img.astype(np.float32)

background_rgb = checkerboard.astype(np.float32)

preview = (
    foreground_rgb * alpha_float[:, :, None]
    +
    background_rgb * (1 - alpha_float[:, :, None])
).astype(np.uint8)


cv2.imshow(
    "Background Removed",
    preview
)

print("Press any key to close preview.")

cv2.waitKey(0)
cv2.destroyAllWindows()