import face_recognition
import os
import pickle

# Directory containing the images of known faces
KNOWN_FACES_DIR = "training_data/known_faces"

print("Starting model training...")

known_encodings = []
known_names = []

for name in os.listdir(KNOWN_FACES_DIR):
    # Check if the path is a directory
    if not os.path.isdir(os.path.join(KNOWN_FACES_DIR, name)):
        continue
    
    print(f"Processing images for: {name}")
    
    # Process each image in the person's directory
    for filename in os.listdir(os.path.join(KNOWN_FACES_DIR, name)):
        # Check if the file is an image
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            image_path = os.path.join(KNOWN_FACES_DIR, name, filename)
            image = face_recognition.load_image_file(image_path)
            
            # Get face encodings for the first face in the image
            face_locations = face_recognition.face_locations(image)
            if face_locations:
                encoding = face_recognition.face_encodings(image, face_locations)[0]
                known_encodings.append(encoding)
                known_names.append(name)
                print(f"  - Encoded {filename}")
            else:
                print(f"  - No face found in {filename}. Skipping.")
        else:
            print(f"  - Skipping non-image file: {filename}")

# Save the trained model
with open("models/face_model.pkl", "wb") as f:
    pickle.dump((known_encodings, known_names), f)

print("\nModel training complete.")
print(f"Found {len(known_encodings)} faces and saved the model to models/face_model.pkl")