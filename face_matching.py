import face_recognition


def get_encoding(path):
    image = face_recognition.load_image_file(path)
    locations = face_recognition.face_locations(image, model="cnn")
    return face_recognition.face_encodings(image, locations)[0]


face1 = get_encoding("person1.jpg")
face2 = get_encoding("person2.jpg")

distance = face_recognition.face_distance([face1], face2)[0]
similarity = max(0, 1 - distance) * 100

print(f"Similarity: {similarity:.2f}%")
