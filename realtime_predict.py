import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("digit_model.h5")

# Start webcam
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    # Region of Interest
    roi = frame[100:300, 100:300]

    # Draw rectangle
    cv2.rectangle(frame, (100,100), (300,300), (0,255,0), 2)

    # Convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Resize image
    resized = cv2.resize(gray, (28,28))

    # Normalize
    resized = resized / 255.0

    # Reshape for CNN
    reshaped = resized.reshape(1,28,28,1)

    # Prediction
    prediction = model.predict(reshaped)

    digit = np.argmax(prediction)

    # Display prediction
    cv2.putText(
        frame,
        f"Prediction: {digit}",
        (100,90),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Digit Prediction", frame)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()