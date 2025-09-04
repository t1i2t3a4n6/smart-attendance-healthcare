from flask import Flask, render_template, Response
from flask_sqlalchemy import SQLAlchemy
import face_recognition
import cv2
import numpy as np
import pickle
import os # Add this line
from datetime import datetime

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db'
db = SQLAlchemy(app)

class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    date = db.Column(db.String(100), nullable=False)
    time = db.Column(db.String(100), nullable=False)

with app.app_context():
    db.create_all()
    # Add this line to print the file location
    print(f"Database file is created at: {os.path.join(os.getcwd(), 'site.db')}")

# ... the rest of your app.py code

# Load the trained model
with open("models/face_model.pkl", "rb") as f:
    known_face_encodings, known_face_names = pickle.load(f)

# Initialize some variables
video_capture = cv2.VideoCapture(1) # IMPORTANT: Change 0 to 1 or 2 if using DroidCam
process_this_frame = True

# Function to mark attendance in the SQL database
def mark_attendance(name):
    """
    Marks the attendance of a person in the SQLite database.
    """
    now = datetime.now()
    today_date = now.strftime("%Y-%m-%d")
    timestamp = now.strftime("%H:%M:%S")

    # This is the fix: we manually set up the application context
    with app.app_context():
        # Check if attendance is already marked for today
        existing_entry = Attendance.query.filter_by(name=name, date=today_date).first()
        if existing_entry:
            print(f"Attendance for {name} already marked today.")
            return

        # Create a new attendance entry and add it to the database
        new_entry = Attendance(name=name, date=today_date, time=timestamp)
        db.session.add(new_entry)
        db.session.commit()
        print(f"Attendance marked for {name} at {timestamp}")


# Flask route to handle video streaming
def generate_frames():
    global process_this_frame
    while True:
        success, frame = video_capture.read()
        if not success:
            break
        else:
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            if process_this_frame:
                face_locations = face_recognition.face_locations(rgb_small_frame)
                face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
                face_names = []
                for face_encoding in face_encodings:
                    matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.5)
                    name = "Unknown"
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = known_face_names[best_match_index]
                        mark_attendance(name)
                    face_names.append(name)

            process_this_frame = not process_this_frame

            for (top, right, bottom, left), name in zip(face_locations, face_names):
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
                font = cv2.FONT_HERSHEY_DUPLEX
                cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/attendance_log')
def attendance_log():
    # Fetch all records from the Attendance table
    log_data = Attendance.query.all()
    return render_template('attendance.html', log_data=log_data)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)