from Crypto.Cipher import AES
import hashlib
import base64
import os

# Fixed symmetric key derived from a secret — used for encrypting stored sensor data
_KEY = hashlib.sha256(b"iot_secret_key").digest()


def encrypt_data(data: str) -> str:
    """Encrypt a string with AES-EAX using the fixed IoT secret key."""
    cipher = AES.new(_KEY, AES.MODE_EAX)
    ciphertext, tag = cipher.encrypt_and_digest(data.encode())
    return base64.b64encode(cipher.nonce + ciphertext).decode()


def decrypt_data(enc: str) -> str:
    """Decrypt a string produced by encrypt_data()."""
    raw = base64.b64decode(enc)
    nonce = raw[:16]
    ciphertext = raw[16:]
    cipher = AES.new(_KEY, AES.MODE_EAX, nonce=nonce)
    return cipher.decrypt(ciphertext).decode()


def hash_data(data: str) -> str:
    """Return a SHA-256 hex digest of any string."""
    return hashlib.sha256(data.encode()).hexdigest()


# ------------------------------------------------------------------
# Password helpers — used by app.py register / login routes
# ------------------------------------------------------------------

def hash_password(password: str) -> str:
    """Hash a plain-text password with SHA-256 before storing in DB."""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(plain: str, hashed: str) -> bool:
    """Return True if plain matches the stored hash."""
    return hashlib.sha256(plain.encode()).hexdigest() == hashed
