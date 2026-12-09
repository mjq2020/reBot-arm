"""Append the compiled control program to the native launcher using the board's Python."""
import argparse
from pathlib import Path
import py_compile
import shutil
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = Path(__file__).with_name("board_loop.py")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dst = Path(tmp) / "grasp"
        bytecode = Path(tmp) / "__main__.pyc"
        py_compile.compile(str(source), str(bytecode), dfile="board_loop.py", doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
        shutil.copyfile(args.launcher, dst)
        with zipfile.ZipFile(dst, "a", compression=zipfile.ZIP_STORED) as archive:
            archive.write(bytecode, "__main__.pyc")
        dst.chmod(0o755)
        dst.replace(args.output)


if __name__ == "__main__":
    main()
