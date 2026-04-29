import pandas as pd

def load_text_dataset(fake_path, real_path):

    fake = pd.read_csv(fake_path)
    real = pd.read_csv(real_path)

    fake["label"] = 0
    real["label"] = 1

    df = pd.concat([fake, real])

    df = df[["text", "label"]]

    df = df.sample(frac=1).reset_index(drop=True)

    return df