from pathlib import Path

import face_recognition


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def extract_face_encoding(image_path, model="cnn"):
    image = face_recognition.load_image_file(str(image_path))
    locations = face_recognition.face_locations(image, model=model)

    if not locations:
        return None

    largest_face = max(
        locations,
        key=lambda face: (face[2] - face[0]) * (face[1] - face[3]),
    )

    encodings = face_recognition.face_encodings(
        image,
        known_face_locations=[largest_face],
    )

    return encodings[0] if encodings else None


def calculate_similarity(encoding1, encoding2):
    distance = face_recognition.face_distance(
        [encoding1],
        encoding2,
    )[0]

    similarity = max(0.0, 1.0 - float(distance)) * 100

    return round(similarity, 2)


def compare_two_images(image1, image2):
    encoding1 = extract_face_encoding(image1)
    encoding2 = extract_face_encoding(image2)

    if encoding1 is None or encoding2 is None:
        return None

    return {
        "image1": str(image1),
        "image2": str(image2),
        "similarity": calculate_similarity(encoding1, encoding2),
    }


def find_similar_images(target_image, image_directory, recursive=True):
    target_image = Path(target_image)
    image_directory = Path(image_directory)

    target_encoding = extract_face_encoding(target_image)

    if target_encoding is None:
        return []

    image_paths = (
        image_directory.rglob("*")
        if recursive
        else image_directory.iterdir()
    )

    results = []

    for image_path in image_paths:
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        if image_path.resolve() == target_image.resolve():
            continue

        image_encoding = extract_face_encoding(image_path)

        if image_encoding is None:
            continue

        results.append({
            "image": str(image_path),
            "similarity": calculate_similarity(
                target_encoding,
                image_encoding,
            ),
        })

    return sorted(
        results,
        key=lambda result: result["similarity"],
        reverse=True,
    )


if __name__ == "__main__":
    two_image_result = compare_two_images(
        "images/person1.jpg",
        "images/person2.jpg",
    )

    print("Two-image comparison:")
    print(two_image_result)

    similar_images = find_similar_images(
        target_image="images/target.jpg",
        image_directory="images/candidates",
        recursive=True,
    )

    print("\nSimilar images:")

    for index, result in enumerate(similar_images, start=1):
        print(
            f"{index}. "
            f"{result['similarity']:.2f}% - "
            f"{result['image']}"
        )
