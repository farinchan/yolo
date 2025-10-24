from ultralytics import YOLO
import os, shutil
import cv2
import numpy as np

def object_detector():
    # Load YOLOv8 model (you can use 'yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', or 'yolov8x.pt')
    model = YOLO('yolov8n.pt')  # nano model for faster inference
    
    # Option 1: Detect objects in an image
    def detect_image(image_path, output_path='output'):
        """Detect objects in a single image"""
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        
        # Run inference
        results = model(image_path)
        
        # Process results
        for i, result in enumerate(results):
            # Plot results on image
            img_with_boxes = result.plot()
            
            # Save result
            output_file = os.path.join(output_path, f'detected_{os.path.basename(image_path)}')
            cv2.imwrite(output_file, img_with_boxes)
            print(f"Saved result to: {output_file}")
            
            # Print detected objects
            print(f"\nDetected objects in {image_path}:")
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]
                print(f"  - {class_name}: {confidence:.2f}")
        
        return results
    
    # Option 2: Detect objects in video
    def detect_video(video_path, output_path='output/video_output.mp4'):
        """Detect objects in a video"""
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        # Create output directory
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Define video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            results = model(frame)
            
            # Plot results on frame
            annotated_frame = results[0].plot()
            
            # Write frame
            out.write(annotated_frame)
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames...")
        
        cap.release()
        out.release()
        print(f"\nVideo saved to: {output_path}")
    
    # Option 3: Real-time detection from webcam
    def detect_webcam():
        """Real-time object detection from webcam"""
        cap = cv2.VideoCapture(0)  # 0 for default webcam
        
        print("Press 'q' to quit")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            results = model(frame)
            
            # Plot results on frame
            annotated_frame = results[0].plot()
            
            # Display
            cv2.imshow('YOLOv8 Detection', annotated_frame)
            
            # Break on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    # Example usage
    print("YOLOv8 Object Detection")
    print("=" * 50)
    print("Choose an option:")
    print("1. Detect in image")
    print("2. Detect in video")
    print("3. Real-time webcam detection")
    print("=" * 50)
    
    choice = input("Enter your choice (1/2/3): ")
    
    if choice == '1':
        image_path = input("Enter image path: ")
        if os.path.exists(image_path):
            detect_image(image_path)
        else:
            print(f"Error: Image not found at {image_path}")
    
    elif choice == '2':
        video_path = input("Enter video path: ")
        if os.path.exists(video_path):
            detect_video(video_path)
        else:
            print(f"Error: Video not found at {video_path}")
    
    elif choice == '3':
        detect_webcam()
    
    else:
        print("Invalid choice!")

if __name__ == "__main__":
    object_detector()