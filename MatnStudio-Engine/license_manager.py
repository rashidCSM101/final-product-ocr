import os
import hashlib
import subprocess

SECRET_SALT = "MatnStudio_UrduOCR_Secured_2026_Key"

def get_machine_id():
    """Returns unique hardware UUID on Windows to bind the license to this machine."""
    try:
        output = subprocess.check_output('wmic csproduct get uuid', shell=True).decode()
        uuid = output.split('\n')[1].strip()
        if uuid:
            return uuid
    except Exception:
        pass
    return "MATN-DEV-MACHINE-001"

def generate_license_key(machine_id, plan_type="LIFETIME"):
    """Generates an encrypted license key matching the client's machine."""
    raw = f"{machine_id}::{plan_type}::{SECRET_SALT}"
    hashed = hashlib.sha256(raw.encode()).hexdigest().upper()
    return f"MATN-{plan_type}-{hashed[:4]}-{hashed[4:8]}-{hashed[8:12]}"

def verify_license():
    """Verifies whether a valid license.key file exists for this machine."""
    key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "license.key")
    if not os.path.exists(key_file):
        return False, "No license.key file found."
    with open(key_file, "r") as f:
        key = f.read().strip()
    mid = get_machine_id()
    expected = generate_license_key(mid, "LIFETIME")
    if key == expected:
        return True, "License valid: LIFETIME ACTIVE"
    return False, "Invalid license key for this machine."

if __name__ == "__main__":
    mid = get_machine_id()
    print("Machine Hardware ID:", mid)
    lic = generate_license_key(mid, "LIFETIME")
    print("Generated License Key:", lic)

