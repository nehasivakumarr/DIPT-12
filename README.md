# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim
To write a Python program using OpenCV to perform the following image manipulations:
i) Extract ROI from an image.
ii) Perform face detection using Haar Cascades in static images.
iii) Perform eye detection in images.
iv) Perform face detection with label in real-time video from webcam.

## Software Required
- Anaconda - Python 3.7 or above
- OpenCV library (`opencv-python`)
- Matplotlib library (`matplotlib`)
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images
- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers
- Step 1: Load face and eye cascade XML files

### III) Perform Face Detection in Images
- Step 1: Define a function `detect_face()` that copies the input image
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces
- Step 3: Draw white rectangles around detected faces with thickness `10`
- Step 4: Return the processed image with rectangles

### IV) Perform Eye Detection in Images
- Step 1: Define a function `detect_eyes()` that copies the input image
- Step 2: Detect the face ROI first and restrict eye detection to the upper face region using `eye_cascade.detectMultiScale()`
- Step 3: Draw white rectangles around detected eyes with thickness `10`
- Step 4: Return the processed image with rectangles

### V) Display Detection Results on Images
- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted

### VI) Perform Face Detection on Real-Time Webcam Video
- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`
- Step 2: Loop to continuously read frames from webcam
- Step 3: Apply `detect_face()` function with label on each frame
- Step 4: Display the video frame with rectangles and text labels around detected faces
- Step 5: Exit loop and close windows when ESC key (key code `27`) is pressed or timer completes
- Step 6: Release video capture and destroy all OpenCV windows

## Program

#### Developed by

Name: NEHA S

Register number: 212225100030

```
import cv2
import matplotlib.pyplot as plt

# Load image in grayscale (flag 0) as specified in Algorithm I
img = cv2.imread('NEHA IMAGE.jpeg', 0)

# Extract a Region of Interest (adjust slice coordinates as needed)
roi = img[50:250, 50:250]

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(roi, cmap='gray')
plt.title("Extracted ROI")
plt.axis('off')

plt.show()
```

<img width="660" height="356" alt="image" src="https://github.com/user-attachments/assets/fb5ef874-54c0-402f-b402-5a17402649c5" />

```
import cv2
import matplotlib.pyplot as plt

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def detect_face(img):
    face_img = img.copy()
    faces = face_cascade.detectMultiScale(face_img, scaleFactor=1.1, minNeighbors=5)
    
    # Draw white rectangles (255) with thickness 10 as specified in Algorithm III
    for (x, y, w, h) in faces:
        cv2.rectangle(face_img, (x, y), (x + w, y + h), (255, 255, 255), 10)
        
    return face_img

# Load grayscale image and detect faces
img = cv2.imread('NEHA IMAGE.jpeg', 0)
result = detect_face(img)

plt.imshow(result, cmap='gray')
plt.title("Face Detection")
plt.axis('off')
plt.show()
```

<img width="240" height="342" alt="image" src="https://github.com/user-attachments/assets/c68ac266-674f-4800-81f1-f743cff3676b" />

```
import cv2
import matplotlib.pyplot as plt

# Load both face and eye Haar Cascades
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

def detect_eyes(img):
    eye_img = img.copy()
    
    # Step 1: Detect faces first so we only look for eyes inside the upper face region
    faces = face_cascade.detectMultiScale(eye_img, scaleFactor=1.1, minNeighbors=5)
    
    for (fx, fy, fw, fh) in faces:
        # Restrict search to the top 60% of the face (ignores nose and mouth)
        upper_face_roi = eye_img[fy : fy + int(fh * 0.6), fx : fx + fw]
        
        # Step 2: Detect eyes only inside that upper face ROI with stricter minNeighbors
        eyes = eye_cascade.detectMultiScale(
            upper_face_roi, scaleFactor=1.1, minNeighbors=10, minSize=(20, 20)
        )
        
        # Draw white rectangles (255) with thickness 10 as specified in Algorithm IV
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(
                eye_img,
                (fx + ex, fy + ey),
                (fx + ex + ew, fy + ey + eh),
                (255, 255, 255),
                10
            )
            
    return eye_img

# Load grayscale image and detect eyes
img = cv2.imread('NEHA IMAGE.jpeg', 0)
result = detect_eyes(img)

plt.imshow(result, cmap='gray')
plt.title("Eye Detection")
plt.axis('off')
plt.show()
```

<img width="248" height="341" alt="image" src="https://github.com/user-attachments/assets/3c42f147-a86f-451d-aefb-10a72e743f67" />

```
import cv2
import time
from IPython.display import display, Image, clear_output

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def detect_face_with_label(frame):
    face_frame = frame.copy()
    gray = cv2.cvtColor(face_frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    
    for (x, y, w, h) in faces:
        cv2.rectangle(face_frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(
            face_frame, "Face Detected", (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        
    return face_frame

# Capture video from webcam
cap = cv2.VideoCapture(0)
start_time = time.time()

try:
    while True:
        # Automatically stops after 15 seconds (or click the Stop ■ button in Jupyter)
        if time.time() - start_time >= 15:
            break

        ret, frame = cap.read()
        if not ret:
            print("Camera not detected")
            break

        output_frame = detect_face_with_label(frame)

        # Render live frame directly below this Jupyter cell
        _, buffer = cv2.imencode('.jpg', output_frame)
        clear_output(wait=True)
        display(Image(data=buffer.tobytes()))

except KeyboardInterrupt:
    pass

finally:
    cap.release()
    print("Webcam stopped.")
```

<img width="545" height="432" alt="image" src="https://github.com/user-attachments/assets/5a9feb75-c3e9-49a7-a43c-a3d00d3a5588" />

## Result:

Thus, Face Detection using Haar Cascades with OpenCV and Matplotlib is verified.




