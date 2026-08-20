import os
import pickle
import cv2
import face_recognition

DB_FILE = "mohsen_face.pkl"


def rotate_image(image, angle):
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def map_box_to_original(top, right, bottom, left, angle, orig_h, orig_w):
    if angle == 0:
        return top, right, bottom, left
    if angle == 90:
        return orig_w - right, top, orig_w - left, bottom
    if angle == 180:
        return orig_h - bottom, orig_w - left, orig_h - top, orig_w - right
    if angle == 270:
        return left, orig_h - top, right, orig_h - bottom


cap = cv2.VideoCapture(0)
mohsen_encoding = None

if os.path.exists(DB_FILE):
    print("[INFO] Loading saved face encoding...")
    with open(DB_FILE, "rb") as f:
        mohsen_encoding = pickle.load(f)
else:
    print("[INFO] No database found. Press SPACE to register face.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Register Face (Press SPACE)", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb_frame)

            if encodings:
                mohsen_encoding = encodings[0]
                with open(DB_FILE, "wb") as f:
                    pickle.dump(mohsen_encoding, f)
                print("[INFO] Face registered and saved successfully.")
                cv2.destroyWindow("Register Face (Press SPACE)")
                break
            else:
                print("[WARNING] No face detected. Try again.")

process_this_frame = True
face_boxes_to_draw = []

print("[INFO] Starting live face recognition...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    orig_h, orig_w, _ = small_frame.shape

    if process_this_frame:
        face_boxes_to_draw = []
        detected = False

        for angle in [0, 90, 270, 180]:
            rotated_frame = rotate_image(small_frame, angle)
            rgb_rotated = cv2.cvtColor(rotated_frame, cv2.COLOR_BGR2RGB)

            face_locations = face_recognition.face_locations(rgb_rotated)
            face_encodings = face_recognition.face_encodings(rgb_rotated, face_locations)

            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                match = face_recognition.compare_faces([mohsen_encoding], face_encoding, tolerance=0.5)

                if True in match:
                    o_top, o_right, o_bottom, o_left = map_box_to_original(
                        top, right, bottom, left, angle, orig_h, orig_w
                    )
                    face_boxes_to_draw.append((o_top * 4, o_right * 4, o_bottom * 4, o_left * 4))
                    detected = True
                    break

            if detected:
                break

    process_this_frame = not process_this_frame

    for top, right, bottom, left in face_boxes_to_draw:
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 3)
        cv2.putText(
            frame,
            "Mohsen",
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

    cv2.imshow("Detection - Mohsen Only", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()