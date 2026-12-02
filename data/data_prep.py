import kagglehub

path = kagglehub.dataset_download("chenshu123/vimeo-triplet", output_dir="data", force_download=True)

print("Path to dataset files:", path)