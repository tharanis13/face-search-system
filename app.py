import tkinter as tk
from tkinter import filedialog, messagebox, Frame, Label, Button, Canvas, Scrollbar, ttk
from PIL import Image, ImageTk
import os
import face_recognition
import numpy as np
import threading

class FaceSimilarityApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Similarity Finder")
        self.root.geometry("1200x800")
        self.root.configure(bg="#f0f0f0")

        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.style.configure("TButton", font=("Arial", 12, "bold"), padding=10, background="#4CAF50", foreground="white")
        self.style.configure("TLabel", font=("Arial", 14), background="#f0f0f0")
        self.style.configure("Header.TLabel", font=("Arial", 18, "bold"), foreground="#333")

        self.folder_path = ""
        self.folder_encodings = []
        self.folder_images = []
        self.tolerance = tk.DoubleVar(value=0.5)

        # Header
        header = ttk.Label(root, text="Face Similarity Finder", style="Header.TLabel")
        header.pack(pady=20)

        # Controls Frame
        controls = Frame(root, bg="#f0f0f0")
        controls.pack(pady=10)

        self.btn_select_folder = ttk.Button(controls, text="Select Folder with Images", command=self.select_folder, style="TButton")
        self.btn_select_folder.grid(row=0, column=0, padx=20)

        self.btn_select_query = ttk.Button(controls, text="Select Reference Image", command=self.select_query_image, style="TButton")
        self.btn_select_query.grid(row=0, column=1, padx=20)
        self.btn_select_query.config(state="disabled")

        # Tolerance Slider
        ttk.Label(controls, text="Tolerance (0.4-0.6):", style="TLabel").grid(row=0, column=2, padx=10)
        tolerance_slider = ttk.Scale(controls, from_=0.4, to=0.6, variable=self.tolerance, orient="horizontal", length=200)
        tolerance_slider.grid(row=0, column=3, padx=10)

        # Progress Bar
        self.progress = ttk.Progressbar(root, orient="horizontal", length=400, mode="indeterminate")
        self.progress.pack(pady=10)
        self.progress.stop()

        # Matches Frame
        self.matches_frame = Frame(root, bg="#ffffff", relief="sunken", borderwidth=2)
        self.matches_frame.pack(fill="both", expand=True, padx=20, pady=20)

        self.match_photos = []

    def select_folder(self):
        folder = filedialog.askdirectory(title="Select folder containing photos")
        if folder:
            self.folder_path = folder
            self.progress.start()
            threading.Thread(target=self.load_folder_encodings).start()

    def load_folder_encodings(self):
        self.folder_encodings.clear()
        self.folder_images.clear()

        valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
        files = [f for f in os.listdir(self.folder_path) if f.lower().endswith(valid_ext)]

        for file in files:
            path = os.path.join(self.folder_path, file)
            try:
                img = face_recognition.load_image_file(path)
                encs = face_recognition.face_encodings(img)
                if encs:
                    self.folder_encodings.append((path, encs[0]))
                    self.folder_images.append(path)
            except Exception as e:
                print(f"Error processing {file}: {e}")

        self.root.after(0, self.finish_loading)

    def finish_loading(self):
        self.progress.stop()
        messagebox.showinfo("Folder Loaded", f"Processed {len(self.folder_images)} images.")
        self.btn_select_query.config(state="normal")

    def select_query_image(self):
        path = filedialog.askopenfilename(title="Select reference image",
                                          filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return

        img = face_recognition.load_image_file(path)
        encs = face_recognition.face_encodings(img)
        if not encs:
            messagebox.showwarning("No face detected", "No faces detected in reference image.")
            return

        query_encoding = encs[0]

        self.progress.start()
        threading.Thread(target=self.process_matches, args=(query_encoding,)).start()

    def process_matches(self, query_encoding):
        matches = self.find_similar_faces(query_encoding, self.tolerance.get())
        self.root.after(0, lambda: self.show_matches(matches))

    def find_similar_faces(self, query_encoding, tolerance):
        matched_paths = []
        for (path, encoding) in self.folder_encodings:
            distance = np.linalg.norm(encoding - query_encoding)
            print(f"Distance for {os.path.basename(path)}: {distance}")  # Debug distance
            if distance <= tolerance:
                matched_paths.append((path, distance))
        return matched_paths

    def show_matches(self, matched_paths):
        self.progress.stop()
        for widget in self.matches_frame.winfo_children():
            widget.destroy()
        self.match_photos.clear()

        if not matched_paths:
            ttk.Label(self.matches_frame, text="No matching faces found.", font=("Arial", 14), background="#ffffff").pack(pady=20)
            return

        header = ttk.Label(self.matches_frame, text=f"Found {len(matched_paths)} matching images:", style="Header.TLabel", background="#ffffff")
        header.pack(pady=10)

        canvas = Canvas(self.matches_frame, bg="#ffffff")
        scrollbar = ttk.Scrollbar(self.matches_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = Frame(canvas, bg="#ffffff")

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        cols = 4
        for idx, (path, distance) in enumerate(matched_paths):
            img_frame = Frame(scrollable_frame, bg="#f0f0f0", relief="raised", borderwidth=2, padx=5, pady=5)
            img_frame.grid(row=idx // cols, column=idx % cols, padx=10, pady=10)

            img = Image.open(path)
            img.thumbnail((200, 200))
            photo = ImageTk.PhotoImage(img)
            self.match_photos.append(photo)
            img_label = Label(img_frame, image=photo, bg="#f0f0f0")
            img_label.pack()

            similarity = (1 - distance) * 100  # Convert distance to similarity percentage
            file_label = ttk.Label(img_frame, text=f"{os.path.basename(path)}\nSimilarity: {similarity:.1f}%", 
                                 font=("Arial", 10), background="#f0f0f0", wraplength=200)
            file_label.pack(pady=5)

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceSimilarityApp(root)
    root.mainloop()