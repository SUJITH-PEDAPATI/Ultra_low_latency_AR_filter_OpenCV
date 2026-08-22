## Importing the Required Libraries
import cv2
import mediapipe as mp
import time

## Necessary Imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import audio
from mediapipe.tasks.python import text

## Path of the model present
MODEL_PATH = 'models/face_landmarker.task'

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
                height,width = frame.shape[:2]
                for face_landmarks in result.face_landmarks:
                    for landmark in face_landmarks:
                        x = int(landmark.x * width)
                        y = int(landmark.y * height)
                        if ( 0 <= x < width) and (0 <= y <= height):
                            cv2.circle(frame, (x, y), 1, (0, 0, 0), 1)
                frame_count += 1
                elapsed_time = time.perf_counter() - fps_start_time

                if elapsed_time >= 1.0: 
                    fps = frame_count/elapsed_time 
                    frame_count = 0 
                    fps_start_time = time.perf_counter() 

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




    
    