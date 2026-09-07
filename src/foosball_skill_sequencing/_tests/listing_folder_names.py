from pathlib import Path
import sys

path = Path(sys.argv[1])

for folder in path.iterdir():
    if folder.is_dir():
        print(folder.name)