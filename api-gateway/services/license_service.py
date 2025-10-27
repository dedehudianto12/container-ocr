import json
from datetime import datetime

LICENSE_FILE = "licenses.json"

def load_licenses():
    with open(LICENSE_FILE, 'r') as file:
        return json.load(file)
    
def validate_license(client_id: str, api_key: str):
    licenses = load_licenses()
    for lic in licenses:
        if lic["client_id"] == client_id and lic["api_key"] == api_key:
            if not lic["is_active"]:
                return False, "License is inactive"
            expiry = datetime.fromisoformat(lic["expires_at"].replace("Z", ""))
            if expiry < datetime.utcnow():
                return False, "License expired"
            return True, "License valid"
    return False, "Invalid client_id or api_key"