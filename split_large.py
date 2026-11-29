import sys, os

def split_file(filepath, part_size_mb):
    part_size = part_size_mb * 1024 * 1024
    base = os.path.basename(filepath)
    dir_name = os.path.dirname(filepath)
    with open(filepath, 'rb') as f:
        idx = 0
        while True:
            chunk = f.read(part_size)
            if not chunk:
                break
            part_name = f"{filepath}.part{idx:03d}"
            with open(part_name, 'wb') as out:
                out.write(chunk)
            print(f"Created {part_name}")
            idx += 1
    print(f"Split into {idx} parts.")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python split_large.py <file> <part_size_mb>')
        sys.exit(1)
    split_file(sys.argv[1], int(sys.argv[2]))
