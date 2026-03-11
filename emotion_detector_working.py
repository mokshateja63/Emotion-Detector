import cv2
import numpy as np

# Load face cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

def detect_emotion(face_gray):
    """
    Emotion detection - optimized version
    """
    h, w = face_gray.shape
    
    # First check for smile using OpenCV's smile detector
    smiles = smile_cascade.detectMultiScale(face_gray, 1.8, 22, minSize=(w//3, h//4))
    
    if len(smiles) > 0:
        return "happy"
    
    # Apply histogram equalization for better analysis
    face_eq = cv2.equalizeHist(face_gray)
    
    # Split into regions
    upper = face_eq[:int(h*0.4), :]
    lower = face_eq[int(h*0.6):, :]
    middle = face_eq[int(h*0.4):int(h*0.6), :]
    
    upper_mean = np.mean(upper)
    lower_mean = np.mean(lower)
    middle_mean = np.mean(middle)
    
    # Sad: darker mouth area (frown/looking down)
    if lower_mean < upper_mean * 0.80:
        return "sad"
    
    # Happy: brighter mouth area (smile)
    if lower_mean > upper_mean * 1.20:
        return "happy"
    
    # Surprise: very bright eye area
    if upper_mean > middle_mean * 1.30:
        return "surprise"
    
    # Angry: check for strong asymmetry (tilted face or tense expression)
    left = face_eq[:, :w//2]
    right = face_eq[:, w//2:]
    left_mean = np.mean(left)
    right_mean = np.mean(right)
    
    if abs(left_mean - right_mean) > 45:
        return "angry"
    
    return "neutral"

# Open webcam
cap = cv2.VideoCapture(1)

print("Starting emotion detection... Press 'q' to quit.")
print("Expressions: happy, sad, angry, surprise, neutral")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        
        emotion = detect_emotion(face)
        
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Display emotion
        cv2.putText(frame, f"Emotion: {emotion}", 
                    (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.9, 
                    (0, 255, 0), 
                    2)
    
    cv2.imshow("Emotion Recognizer", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

