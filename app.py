import streamlit as st
import cv2
import face_recognition
import numpy as np
import pandas as pd
from datetime import datetime
import os

st.set_page_config(page_title="Employee Attendance System")

st.title("👨‍💼 Face Recognition Attendance System")
st.write("Mark employee attendance using face recognition")

# Folder for known faces
KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"

if not os.path.exists(KNOWN_FACES_DIR):
    os.makedirs(KNOWN_FACES_DIR)

# Load known faces
known_face_encodings = []
known_face_names = []

for file in os.listdir(KNOWN_FACES_DIR):
    img_path = os.path.join(KNOWN_FACES_DIR, file)
    image = face_recognition.load_image_file(img_path)
    encoding = face_recognition.face_encodings(image)
    if encoding:
        known_face_encodings.append(encoding[0])
        known_face_names.append(os.path.splitext(file)[0])

# Webcam capture
run = st.checkbox("📷 Start Camera")

FRAME_WINDOW = st.image([])

camera = cv2.VideoCapture(0)

def mark_attendance(name):
    time_now = datetime.now().strftime("%H:%M:%S")
    date_now = datetime.now().strftime("%Y-%m-%d")

    if not os.path.exists(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
        df.to_csv(ATTENDANCE_FILE, index=False)

    df = pd.read_csv(ATTENDANCE_FILE)

    if not ((df["Name"] == name) & (df["Date"] == date_now)).any():
        df.loc[len(df)] = [name, date_now, time_now]
        df.to_csv(ATTENDANCE_FILE, index=False)

while run:
    ret, frame = camera.read()
    if not ret:
        st.error("Camera not working")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

        if len(face_distances) > 0:
            best_match = np.argmin(face_distances)
            if matches[best_match]:
                name = known_face_names[best_match]
                mark_attendance(name)

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    FRAME_WINDOW.image(frame, channels="BGR")

camera.release()

# Show attendance
st.subheader("📊 Attendance Records")
if os.path.exists(ATTENDANCE_FILE):
    df = pd.read_csv(ATTENDANCE_FILE)
    st.dataframe(df)
else:
    st.info("No attendance marked yet.")
