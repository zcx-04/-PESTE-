import subprocess
import sys
from _entry import ROOT

if __name__ == "__main__":
    subprocess.run(
        [sys.executable, str(ROOT / "cart/cart_simple.py"), *sys.argv[1:]], check=True
    )
