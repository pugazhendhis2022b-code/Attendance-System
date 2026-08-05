import streamlit as st
import cv2
import numpy as np
import face_recognition
from datetime import datetime
import os

# Set page configuration
st.set_page_config(page_title="Face Recognition Attendance", layout="centered")
# Initialize session state
if "teacher_marked" not in st.session_state:
    st.session_state.teacher_marked = False
if "start_time" not in st.session_state:
    st.session_state.start_time = None


# Folder with training images
path = 'ImageAteendence'
images = []
classNames = []
attendanceData = {}

# Load images
myList = [
    f for f in os.listdir(path)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]
for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0].upper())  # Make names uppercase

# First attendees (teachers)
first_attendees = ["PUGAZH"]
first_attendance_marked = False
attendance_start_time = None

# Encode known faces
def findEncodings(images):
    encodeList = []
    for img in images:
        try:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encode = face_recognition.face_encodings(img_rgb)[0]
            encodeList.append(encode)
        except:
            pass
    return encodeList

encodeListKnown = findEncodings(images)

def evaluate_accuracy():
    correct = 0
    total = len(images)

    for i, test_img in enumerate(images):
        try:
            test_img_rgb = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
            test_encode = face_recognition.face_encodings(test_img_rgb)[0]

            matches = face_recognition.compare_faces(encodeListKnown, test_encode)
            faceDis = face_recognition.face_distance(encodeListKnown, test_encode)
            matchIndex = np.argmin(faceDis)

            predicted_name = classNames[matchIndex]
            actual_name = classNames[i]

            confidence = (1 - faceDis[matchIndex]) * 100
            print(f"Actual: {actual_name}, Predicted: {predicted_name}, Confidence: {confidence:.2f}%")

            if matches[matchIndex] and predicted_name == actual_name:
                correct += 1
        except:
            pass

    accuracy = (correct / total) * 100 if total > 0 else 0
    print(f"\nOverall Accuracy: {round(accuracy, 2)}%")
    return round(accuracy, 2)




# Load attendance
def loadAttendance():
    file_name = 'Attendance.csv'
    if os.path.exists(file_name):
        with open(file_name, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split(', ')
                if len(parts) == 4:
                    name, date, first_seen, last_seen = parts
                    attendanceData[(name, date)] = [first_seen, last_seen]
                    if name in first_attendees and not st.session_state.teacher_marked:
                        st.session_state.teacher_marked = True
                        st.session_state.start_time = datetime.strptime(first_seen, "%H:%M:%S")


# Mark attendance
def markAttendance(name):
   
    now = datetime.now()
    current_date = now.strftime('%Y-%m-%d')
    dtString = now.strftime('%H:%M:%S')

    if name not in first_attendees:
        if not st.session_state.teacher_marked:
            st.warning(f"{name} cannot mark attendance until a teacher has.")
            return
        elif st.session_state.start_time and (now - st.session_state.start_time).total_seconds() > 120:
            st.warning(f"{name} cannot mark attendance after 2 minutes.")
            return

    key = (name, current_date)
    if key in attendanceData:
        attendanceData[key][1] = dtString
    else:
        attendanceData[key] = [dtString, dtString]

        # Teacher marks — update session state
        if name in first_attendees:
            st.session_state.teacher_marked = True
            st.session_state.start_time = now

    # Save to CSV
    with open('Attendance.csv', 'w') as f:
        for (person, date), times in attendanceData.items():
            f.write(f"{person}, {date}, {times[0]}, {times[1]}\n")


# Start camera and recognition
def run_recognition():
    cap = cv2.VideoCapture(0)

    FRAME_WINDOW = st.image([])

    while True:
        success, img = cap.read()
        if not success:
            st.error("Failed to open camera.")
            break

        imgS = cv2.resize(img, (0, 0), None, 0.5, 0.5)
        imgS_rgb = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

        facesCurFrame = face_recognition.face_locations(imgS_rgb)
        encodesCurFrame = face_recognition.face_encodings(imgS_rgb, facesCurFrame)

        for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
            matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
            faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
            matchIndex = np.argmin(faceDis)

            if matches[matchIndex]:
                name = classNames[matchIndex].upper()
                markAttendance(name)

                y1, x2, y2, x1 = faceLoc
                y1, x2, y2, x1 = y1*2, x2*2, y2*2, x1*2
                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.rectangle(img, (x1, y2-35), (x2, y2), (0,255,0), cv2.FILLED)
                cv2.putText(img, name, (x1+6, y2-6), cv2.FONT_HERSHEY_COMPLEX, 1, (255,255,255), 2)

        FRAME_WINDOW.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    cap.release()
    cv2.destroyAllWindows()

# Streamlit UI
st.title("📸 Face Recognition Attendance System")
st.write("Ensure at least one **Teacher**logs in before students.")

if st.button("▶ Start Camera", key="start"):
    run_recognition()

if st.button("📊 Evaluate Accuracy"):
    acc = evaluate_accuracy()
    st.success(f"Model Accuracy: {acc}%")


