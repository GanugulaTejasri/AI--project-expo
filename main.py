import cv2
import numpy as np
import random
from textblob import TextBlob

# -----------------------------
# Text Emotion Analysis
# -----------------------------
def analyze_text_emotion(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0.3:
        return "😊 Happy"
    elif polarity < -0.3:
        return "😢 Sad"
    else:
        return "😐 Neutral"

# -----------------------------
# Image Emotion Detection (Demo)
# -----------------------------
def analyze_image_emotion(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return "❌ Could not load image. Check the path."

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return "😐 No face detected in image."

    demo_emotions = ['Happy', 'Sad', 'Angry', 'Neutral']
    results = [random.choice(demo_emotions) for _ in faces]

    return f"Detected {len(faces)} face(s). Emotions: {', '.join(results)}"

# -----------------------------
# Webcam Emotion Detection (Demo)
# -----------------------------
def detect_face_emotion_webcam():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    print("🎥 Camera started... Press 'c' to capture, 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        emotions_in_frame = []

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            demo_emotions = ['Happy', 'Sad', 'Angry', 'Neutral']
            emotion = random.choice(demo_emotions)
            emotions_in_frame.append(emotion)
            cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow('Live Emotion Detection', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            cv2.imwrite('capture.jpg', frame)
            print(f"📸 Captured image. Emotions: {', '.join(emotions_in_frame) if emotions_in_frame else 'No face detected'}")
        elif key == ord('q'):
            print("🛑 Webcam closed")
            break

    cap.release()
    cv2.destroyAllWindows()

# -----------------------------
# Main Program
# -----------------------------
def main():
    print("=== EMOTION DETECTION SYSTEM ===")
    choice = input("Enter 'text', 'image', or 'webcam': ").strip().lower()
    
    if choice == 'text':
        user_text = input("Enter text to analyze emotion: ")
        print("Detected Emotion:", analyze_text_emotion(user_text))
        
    elif choice == 'image':
        image_path = input("Enter image file path: ")
        print(analyze_image_emotion(image_path))
        
    elif choice == 'webcam':
        detect_face_emotion_webcam()
        
    else:
        print("Invalid choice! Please enter 'text', 'image', or 'webcam'.")

# -----------------------------
if __name__ == "__main__":
    main()
