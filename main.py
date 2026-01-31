import cv2
from ultralytics import YOLO

# Load the best.pt model
model = YOLO('best.pt')

# Open video file
video = cv2.VideoCapture('vid4.mp4')

# Set confidence threshold
conf_threshold = 0.4

# Define display size (e.g., 640x360 for a smaller display)
display_width, display_height = 640, 360

# Set frame skip interval (2 will process every second frame)
frame_skip = 2
frame_count = 0

while video.isOpened():
    ret, frame = video.read()
    if not ret:
        break

    # Skip frames for faster processing
    if frame_count % frame_skip != 0:
        frame_count += 1
        continue

    # Run YOLOv8 inference on the frame
    results = model(frame)

    # Loop through detections and draw bounding boxes
    for result in results[0].boxes:
        x1, y1, x2, y2 = result.xyxy[0].cpu().numpy().astype(int)  # Bounding box
        conf = result.conf.item()  # Confidence
        cls = int(result.cls.item())  # Class ID

        # Display detection if confidence is above the threshold
        if conf >= conf_threshold:
            # Get class label from model class names
            label = model.names[cls]

            # Draw bounding box and label on the frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'{label} {conf:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Resize frame for display
    frame_resized = cv2.resize(frame, (display_width, display_height))

    # Display the video with detections
    cv2.imshow('Best.pt Detection', frame_resized)

    # Press 'q' to quit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Increment frame count
    frame_count += 1

# Release the video and close windows
video.release()
cv2.destroyAllWindows()
