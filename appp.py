import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Track previous position
prev_x, prev_y = None, None

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:

                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Get coordinates of the wrist (landmark 0)
                x = hand_landmarks.landmark[0].x
                y = hand_landmarks.landmark[0].y

                h, w, _ = frame.shape
                x_px, y_px = int(x * w), int(y * h)

                if prev_x is not None:
                    dx = x_px - prev_x
                    dy = y_px - prev_y

                    movement = ""
                    if abs(dx) > 10:
                        movement = "Moving Right" if dx > 0 else "Moving Left"
                    if abs(dy) > 10:
                        movement = "Moving Down" if dy > 0 else "Moving Up"

                    cv2.putText(frame, movement, (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                prev_x, prev_y = x_px, y_px

        cv2.imshow("Hand Movement Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
            break

cap.release()
cv2.destroyAllWindows()
