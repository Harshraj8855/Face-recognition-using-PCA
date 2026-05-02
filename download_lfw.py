import cv2
import numpy as np
from pathlib import Path
from sklearn.datasets import fetch_lfw_people

print("Downloading dataset...")

lfw = fetch_lfw_people(
    min_faces_per_person=20,
    resize=1.0,
    color=False
)

DATA_DIR = Path("face_data")

names = lfw.target_names

print(
    f"{len(lfw.images)} images",
    f"{len(names)} people"
)

for idx,(image,label) in enumerate(
    zip(lfw.images,lfw.target)
):

    name = names[label].replace(" ","_")

    person_dir = DATA_DIR/name

    person_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    img=(image*255).astype(np.uint8)

    img=cv2.resize(img,(100,100))

    img=cv2.equalizeHist(img)

    vec = img.astype(np.float32)/255.0

    np.save(
        person_dir/f"{idx}.npy",
        vec.flatten()
    )

print("Dataset ready")