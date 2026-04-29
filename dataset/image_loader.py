import os

def load_image_paths(base_path):

    data = []

    for label_name in ["fake", "real"]:

        label = 0 if label_name == "fake" else 1

        folder = os.path.join(base_path, label_name)

        for file in os.listdir(folder):

            if file.endswith((".jpg", ".jpeg", ".png")):

                data.append(
                    (os.path.join(folder, file), label)
                )

    return data