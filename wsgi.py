import sys
import os

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Cryptography-Driven Security Framework for IoT Applications")
sys.path.insert(0, folder)
os.chdir(folder)

from app import app

if __name__ == "__main__":
    app.run()