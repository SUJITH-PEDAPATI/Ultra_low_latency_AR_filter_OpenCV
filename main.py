## Importing the Required Libraries
import cv2
import time

def main():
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

    print("WebCam is Started: ")
    print("Press Q to Exit! ")

    while True:
        ## ret -> Boolean
        ## Frame -> The Frame can be accessed only if the boolean value is true
        
        ret,frame = cap.read()
        if not ret:
            raise Exception("Something Went Wrong!, Failed to Read Frame")

        frame_count += 1
        elapsed_time = time.perf_counter() - fps_start_time

        if elapsed_time >= 1.0:
            fps = frame_count/elapsed_time
            frame_count = 0
            fps_start_time = time.perf_counter()

        cv2.putText(
            img = frame,
            text= f"FPS: {fps:.1f}",
            org= (20,40),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1,
            color=(0,0,0),
            thickness=2,
            lineType=cv2.LINE_AA
        )

        height,width = frame.shape[:2]
        cv2.putText(
            img = frame,
            text= f"Resolution: {width}x{height}",
            org= (20,80),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1,
            color=(0,0,0),
            thickness=2,
            lineType=cv2.LINE_AA
        )

        ## Displaying the Frame
        cv2.imshow("Ultra-low-Latency Anime Filter",frame)

        ## if the key pressed is 'q' , exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam Stopped!...")

if __name__ == "__main__":
    main()




    
    