# Face Recognition System

## Features
- Detects and recognizes faces using your webcam
- GUI for capturing, training, and managing users
- Quality checks for face images (size, blur, lighting, duplicates)
- Adjustable recognition confidence threshold
- User management (add/delete users)

## Setup Instructions

### 1. Install Python
- Download and install Python 3.8 or newer from https://www.python.org/downloads/

### 2. Install Requirements
Open a terminal in this folder and run:

```
pip install -r requirements.txt
```

### 3. Run the Application

```
python face_gui.py
```

## Usage Guide

- **Capture Face**: Enter your name and number of images to capture. The system will only save good quality, unique face images.
- **Train Faces**: After capturing, click this to train the recognizer. The model is saved and loaded automatically.
- **User Dropdown**: Select a user to delete their data.
- **Delete User**: Removes all images for the selected user.
- **Conf. Threshold**: Adjust the recognition confidence threshold (lower = more strict).
- **Status Bar**: Shows real-time feedback about recognition and image quality.
- **Quit**: Closes the application.

## Notes
- Always retrain after adding or deleting users.
- For best results, capture faces in good lighting and with a neutral expression.
- All face images are stored in the `faces` folder. The model and labels are saved as `trainer.yml` and `labels.npy`.
# Face Detection & Recognition System

## How to Use

1. Run the app:
   
  python face_gui.py
   ```

2. The GUI will open and start your camera.

3. Click **Capture Face** and enter your name to save your face images. Capture several times for best results.

4. Click **Train Faces** to reload and encode all saved faces.

5. The app will recognize faces in real-time and display names on the video feed.

6. Click **Quit** to exit.

## Requirements
- Python 3.10+
- Packages: opencv-python, face_recognition, Pillow

## Notes
- All captured faces are saved in the `faces` folder.
- For best accuracy, capture multiple images in different lighting and angles.
