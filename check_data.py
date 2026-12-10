from pathlib import Path

DATA_DIR = Path("data/plantvillage dataset/color")
print("Exists:", DATA_DIR.exists())

classes = [p for p in DATA_DIR.iterdir() if p.is_dir()]
print("Number of classes:", len(classes))

total = sum(len(list(c.glob("*.*"))) for c in classes)
print("Total images:", total)