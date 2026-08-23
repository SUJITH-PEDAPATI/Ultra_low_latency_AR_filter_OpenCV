## Importing the Required Libraries
import cv2
import mediapipe as mp
import time

## Necessary Imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import audio
from mediapipe.tasks.python import text
from utils.geometry import midpoint,distance
from rendering.compositor import alpha_composite

## Path of the model present
MODEL_PATH = 'models/face_landmarker.task'
ASSEST_PATH = 'assests/test/overlay.png'

def main():

    ## MediaPipe Face LandMarker
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    visionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options = BaseOptions(
            model_asset_path = MODEL_PATH
        ),
        running_mode=visionRunningMode.VIDEO,
        num_faces = 1,
        min_face_detection_confidence = 0.5,
        min_face_presence_confidence = 0.5,
        min_tracking_confidence = 0.5
    )

    ## Reading the Overlay Image
    overlay = cv2.imread(
        filename=ASSEST_PATH,
        flags=cv2.IMREAD_UNCHANGED
    )

    if overlay is None:
        raise Exception(f"ERROR!, Could not Load {ASSEST_PATH}")

    if overlay.shape[2] != 4:
        raise Exception("ERROR! overlay.png must contain an alpha channel")

    ## Opening the WebCam
    cap = cv2.VideoCapture(0) ## Capturing the Video from the first Source
    if not cap.isOpened():
        print("Camera is Not Opened!")
        return 

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)

    frame_count = 0
    fps = 0.0
    fps_start_time = time.perf_counter() ## perf_counter() is useful in building the low-latency applications
    timestamp_ms = 0

    with FaceLandmarker.create_from_options(options) as landmarker:
        print("Face Tracking Detected!")
        print('Press Q to Exit')


        while True:
            ## ret -> Boolean 
            ## Frame -> The Frame can be accessed only if the boolean value is true

            ret, frame = cap.read()
            if not ret:
                raise Exception("Something Went Wrong!, Failed to Read Frame")
            rgb_frame = cv2.cvtColor(
                src = frame,
                code=cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms += 1
            result = landmarker.detect_for_video(
                mp_image,timestamp_ms   
            )

            if result.face_landmarks:
                face_landmarks = result.face_landmarks[0]
                height,width = frame.shape[:2]

                ## 33,263 -> MediaPipe Face Mesh Indexing these are commonly used for approximate eye - corner landmarks

                left_eye = (
                    int(face_landmarks[33].x * width), 
                    int(face_landmarks[33].y * height)
                )

                right_eye = (
                    int(face_landmarks[263].x * width),
                    int(face_landmarks[263].y*height)
                )


                ## Finding the Approximate Face Center
                center_x,center_y = midpoint(left_eye,right_eye)

                ## Finding the approximate eye distance
                eye_distance = distance(left_eye,right_eye)

                original_height,original_width = overlay.shape[:2]
                scale = eye_distance/original_width * 2.5

                new_width = max(1,int(original_width*scale))
                new_height = max(1,int(original_height*scale))

                resized_overlay = cv2.resize(
                    src=overlay,
                    dsize=(new_width, new_height),
                    interpolation=cv2.INTER_LINEAR ## Interpolation method for resizing the image
                )

                x = int(center_x-new_width/2)
                y = int(center_y-new_height/2)

                ## Applying the Alpha Composite
                alpha_composite(
                    frame=frame,
                    overlay=resized_overlay,
                    x = x,
                    y = y
                )

                frame_count += 1
                elapsed_time = time.perf_counter() - fps_start_time

                if elapsed_time >= 1.0: 
                    fps = frame_count/elapsed_time 
                    frame_count = 0 
                    fps_start_time = time.perf_counter() 

                processing_ms = (
                    time.perf_counter() - fps_start_time
                )*1000


                cv2.putText(
                    img = frame, 
                    text = f"FPS: {fps:.1f}", 
                    org = (20, 40), 
                    fontFace = cv2.FONT_HERSHEY_SIMPLEX, 
                    fontScale = 1, 
                    color = (0, 0, 0), 
                    thickness = 2, 
                    lineType = cv2.LINE_AA
                )

                face_status = (
                    "Detected"
                    if result.face_landmarks
                    else "Not Detected"
                )


                cv2.putText(
                    img = frame,
                    text = f"Resolution: {width}x{height}",
                    org = (20, 80),
                    fontFace = cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale = 1,
                    color = (0, 0, 0),
                    thickness = 2,
                    lineType = cv2.LINE_AA
                )

                cv2.imshow(
                    "Anime AR Studio - Face Tracking",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord('q'): break
                
            

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam Stopped!...")

if __name__ == "__main__":
    main()




    
    