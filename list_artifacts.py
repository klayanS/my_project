import os

path = r'C:\Users\Cerebra IT Services\my_project\artifacts'
files = os.listdir(path)

print("Artifacts created:")
for f in sorted(files):
    fpath = os.path.join(path, f)
    size = os.path.getsize(fpath)
    print(f"  - {f}: {size:,} bytes")
