import os
import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, render_template, Response, request
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# AI Setup
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Expert Reference Forum (Ideal Angles)
TECHNIQUE_DATA = {
    "front_foot_drive": {"target": 160, "label": "Elbow Height"},
    "bowling_action": {"target": 175, "label": "Arm Extension"},
    "stance": {"target": 145, "label": "Knee Bend"}
}

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180.0 else angle

def generate_analysis(video_path, shot_type):
    cap = cv2.VideoCapture(video_path)
    target = TECHNIQUE_DATA[shot_type]["target"]
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            
            # Extract Lead Arm Landmarks
            shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            
            angle = calculate_angle(shoulder, elbow, wrist)
            deviation = abs(target - angle)
            accuracy = max(0, 100 - (deviation * 1.5))

            # Perfection Feedback
            color = (0, 255, 0) if accuracy > 85 else (0, 0, 255)
            status = "EXCELLENT" if accuracy > 85 else f"ADJUST {TECHNIQUE_DATA[shot_type]['label'].upper()}"

            # Visual HUD Overlay
            cv2.rectangle(image, (0, 0), (650, 110), (15, 15, 15), -1)
            cv2.putText(image, f"ACCURACY: {int(accuracy)}%", (20, 45), 1, 2.5, color, 3)
            cv2.putText(image, f"FEEDBACK: {status}", (20, 90), 1, 1.8, (255, 255, 255), 2)
            
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        ret, buffer = cv2.imencode('.jpg', image)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['file']
    shot_type = request.form.get('shot_type')
    if file:
        filename = secure_filename(file.filename)
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(path)
        return render_template('index.html', video_file=filename, shot_type=shot_type)

@app.route('/video_feed/<filename>/<shot_type>')
def video_feed(filename, shot_type):
    return Response(generate_analysis(os.path.join(app.config['UPLOAD_FOLDER'], filename), shot_type),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
