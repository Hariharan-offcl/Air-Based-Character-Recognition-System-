import cv2
import mediapipe as mp

# Setup modern MediaPipe Tasks API for Hand Landmark detection
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.7)

landmarker = HandLandmarker.create_from_options(options)

def get_index_finger(frame):
    # Convert BGR (OpenCV) to RGB (MediaPipe)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    
    # Process
    result = landmarker.detect(mp_image)
    
    h, w, _ = frame.shape
    finger_pos = None
    thumb_pos = None
    
    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            # Draw landmarks manually since mp_draw (solutions) is unavailable
            for landmark in hand_landmarks:
                cv2.circle(frame, (int(landmark.x * w), int(landmark.y * h)), 2, (0, 255, 0), -1)
            
            # Index Finger Tip is index 8
            index_finger_tip = hand_landmarks[8]
            ix = int(index_finger_tip.x * w)
            iy = int(index_finger_tip.y * h)
            finger_pos = (ix, iy)
            
            # Thumb Tip is index 4
            thumb_tip = hand_landmarks[4]
            tx = int(thumb_tip.x * w)
            ty = int(thumb_tip.y * h)
            thumb_pos = (tx, ty)
            
            # Highlight index finger and thumb tip
            cv2.circle(frame, (ix, iy), 8, (255, 0, 0), -1)
            cv2.circle(frame, (tx, ty), 8, (0, 0, 255), -1)
            
    return frame, finger_pos, thumb_pos if 'thumb_pos' in locals() else None