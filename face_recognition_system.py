import cv2
import numpy as np
import pickle
from pathlib import Path
from collections import Counter
import time


DATA_DIR = Path("face_data")
MODEL_PATH = "pca_knn_model.pkl"

IMG_SIZE = (100,100)
N_COMPONENTS = 40
CAPTURE_COUNT = 40
K_NEIGHBORS = 5   # K value for KNN


def preprocess(face):

    face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

    face = cv2.resize(face, IMG_SIZE)

    face = cv2.equalizeHist(face)

    face = face.astype(np.float32)/255.0

    return face.flatten()

# PCA 

def manual_pca(X, k):

    mean = np.mean(X, axis=0)

    X_centered = X - mean

    cov = np.cov(X_centered, rowvar=False)

    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    idx = np.argsort(eigenvalues)[::-1]

    eigenvectors = eigenvectors[:, idx]

    components = eigenvectors[:, :k]

    X_pca = np.dot(X_centered, components)

    return X_pca, components, mean

# FACE DETECTION

def detect_face(frame):

    frontal = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml")

    profile = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_profileface.xml")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = frontal.detectMultiScale(gray,1.3,5)

    if len(faces)==0:
        faces = profile.detectMultiScale(gray,1.3,5)

    return faces

# REGISTER FACE 

def register(name):

    person_dir = DATA_DIR / name

    person_dir.mkdir(parents=True,exist_ok=True)

    cap = cv2.VideoCapture(0)

    count = 0

    print("Capturing images for:", name)

    while count < CAPTURE_COUNT:

        ret,frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame,1)

        faces = detect_face(frame)

        for x,y,w,h in faces:

            face = frame[y:y+h,x:x+w]

            vec = preprocess(face)

            np.save(person_dir/f"{count}.npy",vec)

            count += 1

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

            cv2.putText(
                frame,
                f"{count}/{CAPTURE_COUNT}",
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,255,0),
                2
            )

        frame_display = cv2.resize(frame,(900,600))

        cv2.imshow("Register Face", frame_display)

        time.sleep(0.4)

        if cv2.waitKey(1)==27:
            break

    cap.release()

    cv2.destroyAllWindows()

    print("Images saved")

#  TRAIN PCA 

def train():

    X=[]
    labels=[]

    for person in DATA_DIR.iterdir():

        if person.is_dir():

            for file in person.glob("*.npy"):

                X.append(np.load(file))

                labels.append(person.name)

    X=np.array(X)

    X_pca, components, mean = manual_pca(
        X,
        min(N_COMPONENTS,len(X)-1)
    )

    pickle.dump(
    {
        "mean":mean,
        "components":components,
        "X_pca":X_pca,
        "labels":labels
    },
    open(MODEL_PATH,"wb")
    )

    print("PCA + KNN model trained")

# KNN FUNCTION 

def knn_predict(X_train, y_train, x_test, k):

    distances = np.linalg.norm(X_train - x_test, axis=1)

    k_indices = np.argsort(distances)[:k]

    k_labels = [y_train[i] for i in k_indices]

    most_common = Counter(k_labels).most_common(1)

    return most_common[0][0]

#  RECOGNIZE FACE 

def recognize():

    data = pickle.load(open(MODEL_PATH,"rb"))

    components = data["components"]

    mean = data["mean"]

    X_pca = data["X_pca"]

    labels = data["labels"]

    cap = cv2.VideoCapture(0)

    print("Press ESC to exit")

    while True:

        ret,frame = cap.read()

        if not ret:
            break

        frame=cv2.flip(frame,1)

        faces = detect_face(frame)

        for x,y,w,h in faces:

            face = frame[y:y+h,x:x+w]

            vec = preprocess(face)

            vec_centered = vec - mean

            vec_pca = np.dot(vec_centered, components)

            # ---------- KNN USED HERE ----------
            name = knn_predict(
                X_pca,
                labels,
                vec_pca,
                K_NEIGHBORS
            )

            cv2.rectangle(
                frame,
                (x,y),
                (x+w,y+h),
                (0,255,0),
                2
            )

            cv2.putText(
                frame,
                name,
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,0),
                2
            )

        frame_display = cv2.resize(frame,(900,600))

        cv2.imshow("PCA + KNN Face Recognition", frame_display)

        if cv2.waitKey(1)==27:
            break

    cap.release()

    cv2.destroyAllWindows()

#MAIN MENU 

print("\n1 Register Face")
print("2 Train PCA Model")
print("3 Recognize Face")

choice=input("\nEnter choice: ")

if choice=="1":

    name=input("Enter person name: ")

    register(name)

elif choice=="2":

    train()

elif choice=="3":

    recognize()