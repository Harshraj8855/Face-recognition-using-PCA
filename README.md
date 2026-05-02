# PCA Face Recognition System

Face recognition using PCA (Eigenfaces).

No KNN used.

Recognition is done using distance in PCA space.

---

## Steps

### 1 Register faces

Run program:

choose option 1

Enter name

Camera will capture images.

---

### 2 Train PCA model

choose option 2

PCA learns important face features.

Each image is converted from:

100×100 pixels = 10000 values

to

50 PCA features

---

### 3 Recognize face

choose option 3

Camera opens and predicts name.

---

## How it works

image
↓
face detection
↓
convert to vector
↓
PCA reduces dimension
↓
distance comparison
↓
predicted name

---

## PCA concept

PCA finds important directions using eigenvectors.

Each face is represented using combination of eigenfaces.
