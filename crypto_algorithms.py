import base64
from Crypto.Cipher import AES, DES, PKCS1_OAEP
from Crypto.PublicKey import RSA
from Crypto.Random import get_random_bytes

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ec import ECDSA
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import serialization


# =====================================================
# 🔐 SYMMETRIC ALGORITHMS
# =====================================================

# ---------- AES ----------
def aes_encrypt(plaintext):
    key = get_random_bytes(16)  # 128-bit key
    cipher = AES.new(key, AES.MODE_EAX)
    ciphertext, tag = cipher.encrypt_and_digest(plaintext.encode())
    return {
        "cipher": base64.b64encode(ciphertext).decode(),
        "key": base64.b64encode(key).decode(),
        "nonce": base64.b64encode(cipher.nonce).decode()
    }

def aes_decrypt(ciphertext, key, nonce):
    cipher = AES.new(
        base64.b64decode(key),
        AES.MODE_EAX,
        nonce=base64.b64decode(nonce)
    )
    plaintext = cipher.decrypt(base64.b64decode(ciphertext))
    return plaintext.decode()


# ---------- DES ----------
def des_encrypt(plaintext):
    key = get_random_bytes(8)  # 56-bit key
    cipher = DES.new(key, DES.MODE_EAX)
    ciphertext, tag = cipher.encrypt_and_digest(plaintext.encode())
    return {
        "cipher": base64.b64encode(ciphertext).decode(),
        "key": base64.b64encode(key).decode(),
        "nonce": base64.b64encode(cipher.nonce).decode()
    }

def des_decrypt(ciphertext, key, nonce):
    cipher = DES.new(
        base64.b64decode(key),
        DES.MODE_EAX,
        nonce=base64.b64decode(nonce)
    )
    plaintext = cipher.decrypt(base64.b64decode(ciphertext))
    return plaintext.decode()


# =====================================================
# 🔑 ASYMMETRIC ALGORITHMS
# =====================================================

# ---------- RSA ----------
def rsa_encrypt(plaintext):
    key = RSA.generate(2048)
    public_key = key.publickey()
    cipher = PKCS1_OAEP.new(public_key)
    encrypted = cipher.encrypt(plaintext.encode())

    return {
        "cipher": base64.b64encode(encrypted).decode(),
        "private_key": key.export_key().decode()
    }

def rsa_decrypt(ciphertext, private_key):
    key = RSA.import_key(private_key)
    cipher = PKCS1_OAEP.new(key)
    plaintext = cipher.decrypt(base64.b64decode(ciphertext))
    return plaintext.decode()


# ---------- ECC (SIGN & VERIFY) ----------
def ecc_sign(plaintext):
    private_key = ec.generate_private_key(
        ec.SECP256R1(),
        default_backend()
    )

    signature = private_key.sign(
        plaintext.encode(),
        ECDSA(hashes.SHA256())
    )

    public_key = private_key.public_key()

    return {
        "signature": base64.b64encode(signature).decode(),
        "public_key": public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        ).decode()
    }

def ecc_verify(plaintext, signature, public_key_pem):
    from cryptography.hazmat.primitives import serialization

    public_key = serialization.load_pem_public_key(
        public_key_pem.encode(),
        backend=default_backend()
    )

    try:
        public_key.verify(
            base64.b64decode(signature),
            plaintext.encode(),
            ECDSA(hashes.SHA256())
        )
        return True
    except:
        return False
