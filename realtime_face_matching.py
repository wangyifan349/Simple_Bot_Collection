"""
face_database/
├── alice.jpg
├── bob.jpg
└── employees/
    ├── charlie.jpg
    └── david.jpg

pip install face_recognition opencv-python numpy faiss-cpu

This script scans a face image directory, builds a FAISS face index, and matches faces from a live camera feed against the indexed images. It displays the matched filename and similarity score on the video frame while printing the results to the console.
"""

from pathlib import Path

import cv2
import faiss
import numpy as np
import face_recognition


FACE_DIRECTORY = Path("face_database")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CAMERA_INDEX = 0
FRAME_SCALE = 0.25
DETECTION_MODEL = "cnn"


def extract_face_encodings(image_path):
    image = face_recognition.load_image_file(str(image_path))

    locations = face_recognition.face_locations(
        image,
        model=DETECTION_MODEL,
    )

    if not locations:
        return []

    return face_recognition.face_encodings(
        image,
        locations,
    )


def build_face_index():
    image_paths = [
        path
        for path in FACE_DIRECTORY.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    all_encodings = []
    matched_files = []

    print(f"[INFO] Scanning directory: {FACE_DIRECTORY}")
    print(f"[INFO] Found {len(image_paths)} image files")

    for image_path in image_paths:
        encodings = extract_face_encodings(image_path)

        if not encodings:
            print(f"[SKIP] No face found: {image_path}")
            continue

        file_name = str(image_path.relative_to(FACE_DIRECTORY))

        for encoding in encodings:
            all_encodings.append(encoding)
            matched_files.append(file_name)

        print(
            f"[INDEX] {file_name} - "
            f"{len(encodings)} face(s)"
        )

    if not all_encodings:
        raise RuntimeError("No face encodings were found.")

    encoding_matrix = np.asarray(
        all_encodings,
        dtype="float32",
    )

    index = faiss.IndexFlatL2(
        encoding_matrix.shape[1]
    )

    index.add(encoding_matrix)

    print(
        f"[INFO] Indexed {index.ntotal} face encoding(s)"
    )
    print("[INFO] Camera matching is ready")

    return index, matched_files


def calculate_similarity(distance):
    return 100 / (1 + distance)


index, matched_files = build_face_index()

camera = cv2.VideoCapture(CAMERA_INDEX)
scale = int(1 / FRAME_SCALE)
last_console_state = set()

while True:
    success, frame = camera.read()

    if not success:
        break

    small_frame = cv2.resize(
        frame,
        None,
        fx=FRAME_SCALE,
        fy=FRAME_SCALE,
    )

    rgb_frame = cv2.cvtColor(
        small_frame,
        cv2.COLOR_BGR2RGB,
    )

    face_locations = face_recognition.face_locations(
        rgb_frame,
        model=DETECTION_MODEL,
    )

    face_encodings = face_recognition.face_encodings(
        rgb_frame,
        face_locations,
    )

    current_console_state = set()

    if face_encodings:
        queries = np.asarray(
            face_encodings,
            dtype="float32",
        )

        squared_distances, indexes = index.search(
            queries,
            1,
        )

        for location, squared_distance, match_index in zip(
            face_locations,
            squared_distances[:, 0],
            indexes[:, 0],
        ):
            distance = float(np.sqrt(squared_distance))
            similarity = calculate_similarity(distance)
            file_name = matched_files[match_index]

            current_console_state.add(
                (file_name, round(similarity))
            )

            top, right, bottom, left = location

            top *= scale
            right *= scale
            bottom *= scale
            left *= scale

            label = (
                f"{file_name} "
                f"{similarity:.2f}%"
            )

            cv2.rectangle(
                frame,
                (left, top),
                (right, bottom),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                label,
                (left, max(top - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

    new_matches = current_console_state - last_console_state

    for file_name, similarity in new_matches:
        print(
            f"[MATCH] file={file_name}, "
            f"similarity={similarity}%"
        )

    last_console_state = current_console_state

    cv2.imshow(
        "Real-Time Face Matching",
        frame,
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
