"""
Script Purpose
--------------
This script scans the face image directory at startup, extracts face
embeddings with InsightFace, builds a FAISS index, and matches faces from
the live camera feed in real time.
Image Storage
-------------
Store all reference images inside the "face_database" directory.
Example:
    face_database/alice.jpg
    face_database/bob.jpg
    face_database/employees/charlie.jpg

The matched relative filename is displayed on the camera frame.

Color Meaning
-------------
Orange-red: the face matches the internal similarity threshold.
Green: the face does not match the internal similarity threshold.
Attendance Records
------------------
When a known face appears, the script prints an ARRIVAL record with the
current time. When the face disappears for several seconds, it prints a
DEPARTURE record with the current time.
CPU Installation
----------------
Install the CPU version with:
    pip install insightface onnxruntime opencv-python numpy faiss-cpu
GPU Installation
----------------
Install the GPU version of ONNX Runtime with:
    pip install insightface onnxruntime-gpu opencv-python numpy
For the GPU version of FAISS, use Conda:
    conda install -c pytorch faiss-gpu
GPU Configuration
-----------------
Change the InsightFace provider configuration to:
    providers=[
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
Also change the context ID to:
    ctx_id=0
Make sure the installed CUDA, cuDNN, ONNX Runtime, and GPU drivers are
compatible with each other. The InsightFace model may be downloaded
automatically on the first run.
"""

from datetime import datetime
from pathlib import Path
import time

import cv2
import faiss
import numpy as np
from insightface.app import FaceAnalysis


face_directory = Path("face_database")
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

face_app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"],
)

face_app.prepare(
    ctx_id=-1,
    det_size=(640, 640),
)


def get_face_embeddings(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return []

    faces = face_app.get(image)

    return [face.normed_embedding for face in faces]


def build_face_index():
    image_paths = [
        path
        for path in face_directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in image_extensions
    ]

    embeddings = []
    file_names = []

    print(f"[INFO] Scanning {len(image_paths)} image files...")

    for image_path in image_paths:
        image_embeddings = get_face_embeddings(image_path)

        if not image_embeddings:
            print(f"[SKIP] No face found: {image_path}")
            continue

        file_name = str(image_path.relative_to(face_directory))

        for embedding in image_embeddings:
            embeddings.append(embedding)
            file_names.append(file_name)

        print(
            f"[INDEX] {file_name} "
            f"({len(image_embeddings)} face(s))"
        )

    if not embeddings:
        raise RuntimeError("No face embeddings were found.")

    embeddings = np.asarray(
        embeddings,
        dtype="float32",
    )

    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    print(
        f"[INFO] Indexed {index.ntotal} face embeddings."
    )
    print("[INFO] Camera matching started.")

    return index, file_names


def current_time():
    return datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


index, file_names = build_face_index()

camera = cv2.VideoCapture(0)
active_employees = {}

while True:
    success, frame = camera.read()

    if not success:
        break

    detected_faces = face_app.get(frame)
    visible_employees = set()

    if detected_faces:
        queries = np.asarray(
            [
                face.normed_embedding
                for face in detected_faces
            ],
            dtype="float32",
        )

        faiss.normalize_L2(queries)

        similarities, indexes = index.search(
            queries,
            1,
        )

        for face, similarity, match_index in zip(
            detected_faces,
            similarities[:, 0],
            indexes[:, 0],
        ):
            similarity = max(
                0.0,
                min(100.0, float(similarity) * 100),
            )

            x1, y1, x2, y2 = face.bbox.astype(int)

            if similarity >= 45.0:
                file_name = file_names[match_index]
                visible_employees.add(file_name)

                if file_name not in active_employees:
                    print(
                        f"[ARRIVAL] {file_name} "
                        f"at {current_time()}"
                    )

                active_employees[file_name] = time.monotonic()

                label = (
                    f"{file_name} "
                    f"{similarity:.2f}%"
                )

                color = (0, 100, 255)

            else:
                label = (
                    f"Unknown "
                    f"{similarity:.2f}%"
                )

                color = (0, 255, 0)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2,
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

    now = time.monotonic()

    for file_name, last_seen in list(
        active_employees.items()
    ):
        if (
            file_name not in visible_employees
            and now - last_seen > 3
        ):
            print(
                f"[DEPARTURE] {file_name} "
                f"at {current_time()}"
            )

            del active_employees[file_name]

    cv2.imshow(
        "Real-Time Face Matching",
        frame,
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
