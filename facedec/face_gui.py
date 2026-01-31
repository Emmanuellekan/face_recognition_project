import cv2
import numpy as np
import os
import tkinter as tk
from tkinter import simpledialog, messagebox
from PIL import Image, ImageTk

# Setup face image storage
FACE_DIR = "faces"
os.makedirs(FACE_DIR, exist_ok=True)

# Load Haar Cascade for face detection
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# Load recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

class FaceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Detection & Recognition")

        self.video_capture = cv2.VideoCapture(0)
        if not self.video_capture.isOpened():
            messagebox.showerror("Camera Error", "Could not access webcam.")
            exit()

        # GUI Components
        self.panel = tk.Label(root)
        self.panel.pack(padx=10, pady=10)

        button_frame = tk.Frame(root)
        button_frame.pack(pady=5)

        self.btn_capture = tk.Button(button_frame, text="Capture Face", command=self.capture_face)
        self.btn_capture.pack(side="left", padx=5)

        self.btn_train = tk.Button(button_frame, text="Train Faces", command=self.train_faces)
        self.btn_train.pack(side="left", padx=5)

        self.user_var = tk.StringVar()
        self.user_dropdown = tk.OptionMenu(button_frame, self.user_var, "")
        self.user_dropdown.pack(side="left", padx=5)

        self.btn_delete = tk.Button(button_frame, text="Delete User", command=self.delete_user)
        self.btn_delete.pack(side="left", padx=5)

        self.btn_quit = tk.Button(button_frame, text="Quit", command=self.quit)
        self.btn_quit.pack(side="left", padx=5)

        self.confidence_threshold = tk.DoubleVar(value=70.0)
        threshold_frame = tk.Frame(root)
        threshold_frame.pack(pady=5)
        tk.Label(threshold_frame, text="Confidence Threshold:").pack(side="left")
        self.conf_entry = tk.Entry(threshold_frame, textvariable=self.confidence_threshold, width=5)
        self.conf_entry.pack(side="left")

        self.status_var = tk.StringVar(value="Status: Ready")
        self.status_label = tk.Label(root, textvariable=self.status_var, fg="blue")
        self.status_label.pack(pady=5)

        # Internal state
        self.labels = []
        self.label_ids = {}
        self.recognizer_trained = False
        self.model_path = "trainer.yml"
        self.labels_path = "labels.npy"

        self.load_trained_model()
        self.refresh_user_dropdown()
        self.update_frame()

    def get_user_list(self):
        users = set()
        for file in os.listdir(FACE_DIR):
            if file.endswith(".png"):
                users.add(file.split('_')[0])
        return sorted(users)

    def images_exist(self):
        return any(file.endswith('.png') for file in os.listdir(FACE_DIR))

    def refresh_user_dropdown(self):
        user_list = self.get_user_list()
        menu = self.user_dropdown["menu"]
        menu.delete(0, "end")
        for user in user_list:
            menu.add_command(label=user, command=lambda value=user: self.user_var.set(value))
        self.user_var.set(user_list[0] if user_list else "")

    def load_trained_model(self):
        if os.path.exists(self.model_path) and os.path.exists(self.labels_path):
            try:
                recognizer.read(self.model_path)
                self.labels = list(np.load(self.labels_path, allow_pickle=True))
                self.label_ids = {name: idx for idx, name in enumerate(self.labels)}
                self.recognizer_trained = True
            except Exception:
                self.recognizer_trained = False
                messagebox.showwarning("Model Load Failed", "Model or label file is corrupted.")
        elif self.images_exist():
            self.train_faces()
        else:
            self.recognizer_trained = False

    def capture_face(self):
        name = simpledialog.askstring("Name", "Enter your name:")
        if not name:
            return
        count = simpledialog.askinteger("Count", "Number of images to capture:", minvalue=5, maxvalue=50)
        if not count:
            return

        captured = 0
        prev_faces = []
        while captured < count:
            ret, frame = self.video_capture.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5)
            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                if np.mean(face_img) < 40:
                    continue
                if cv2.Laplacian(face_img, cv2.CV_64F).var() < 10:
                    continue
                if any(np.mean(np.abs(face_img.astype(np.float32) - f.astype(np.float32))) < 5.0 for f in prev_faces):
                    continue
                prev_faces.append(face_img.copy())
                Image.fromarray(face_img).save(os.path.join(FACE_DIR, f"{name}_{captured}.png"))
                captured += 1
                cv2.imshow("Captured Face", face_img)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        cv2.destroyAllWindows()
        messagebox.showinfo("Done", f"Captured {captured} face(s) for {name}")
        self.refresh_user_dropdown()

    def train_faces(self):
        faces, ids = [], []
        self.labels = []
        self.label_ids = {}
        label_id = 0

        for file in os.listdir(FACE_DIR):
            if file.endswith(".png"):
                name = file.split('_')[0]
                if name not in self.label_ids:
                    self.label_ids[name] = label_id
                    self.labels.append(name)
                    label_id += 1
                img = cv2.imread(os.path.join(FACE_DIR, file), cv2.IMREAD_GRAYSCALE)
                faces.append(img)
                ids.append(self.label_ids[name])

        if faces:
            recognizer.train(faces, np.array(ids))
            recognizer.save(self.model_path)
            np.save(self.labels_path, np.array(self.labels, dtype=object))
            self.recognizer_trained = True
            messagebox.showinfo("Training Complete", f"Trained model with {len(self.labels)} user(s).")
        else:
            messagebox.showwarning("Training Failed", "No face images found.")

    def update_frame(self):
        ret, frame = self.video_capture.read()
        if not ret:
            self.root.after(10, self.update_frame)
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        feedback = "Status: No face detected"
        for (x, y, w, h) in faces:
            name, conf_score = "Unknown", 0.0
            face_img = gray[y:y+h, x:x+w]
            if self.recognizer_trained:
                try:
                    id_, conf = recognizer.predict(face_img)
                    conf_score = 100 - conf
                    if conf < self.confidence_threshold.get():
                        name = self.labels[id_]
                        feedback = f"Recognized: {name} ({conf_score:.1f}%)"
                    else:
                        feedback = "Uncertain face detected"
                except:
                    feedback = "Recognition error"
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{name} ({conf_score:.1f}%)", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        self.status_var.set(feedback)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        self.panel.imgtk = imgtk
        self.panel.config(image=imgtk)
        self.root.after(10, self.update_frame)

    def delete_user(self):
        name = self.user_var.get()
        if not name:
            messagebox.showwarning("No Selection", "Select a user to delete.")
            return
        count = 0
        for file in os.listdir(FACE_DIR):
            if file.startswith(f"{name}_") and file.endswith(".png"):
                os.remove(os.path.join(FACE_DIR, file))
                count += 1
        messagebox.showinfo("Deleted", f"Deleted {count} images for '{name}'")
        self.refresh_user_dropdown()

    def quit(self):
        self.video_capture.release()
        cv2.destroyAllWindows()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceApp(root)
    root.mainloop()
