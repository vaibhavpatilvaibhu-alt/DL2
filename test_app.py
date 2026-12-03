import io
from PIL import Image
def reg(c, email="a@test.com", pw="password123"):
    return c.post("/register", data={"name": "A", "email": email, "password": pw}, follow_redirects=True)
def login(c, email="a@test.com", pw="password123"):
    return c.post("/login", data={"email": email, "password": pw}, follow_redirects=True)
def png(size=(64, 64)):
    b = io.BytesIO(); Image.new("RGB", size, (120, 120, 120)).save(b, "PNG"); b.seek(0); return b

def test_register_login_logout(client):
    assert b"Account created" in reg(client).data
    assert b"Dashboard" in login(client).data
    assert client.post("/logout", follow_redirects=True).status_code == 200
    assert client.get("/dashboard").status_code == 302

def test_bad_login_and_duplicate(client):
    reg(client); assert b"Email already registered" in reg(client).data
    assert b"Invalid email or password" in login(client, pw="wrong-pass").data

def test_protected_routes_redirect(client):
    for p in ("/dashboard", "/upload", "/history", "/admin", "/report/1"):
        assert client.get(p).status_code == 302

def test_admin_forbidden_for_normal_user(client):
    reg(client); login(client); assert client.get("/admin").status_code == 403

def test_admin_allowed(client):
    reg(client, "admin@test.com"); login(client, "admin@test.com"); assert client.get("/admin").status_code == 200

def test_invalid_files_rejected(client):
    reg(client); login(client)
    r = client.post("/predict", data={"image": (io.BytesIO(b"not an image"), "x.png")}, headers={"X-Requested-With": "fetch"})
    assert r.status_code == 400
    r = client.post("/predict", data={"image": (io.BytesIO(b"hi"), "x.txt")}, headers={"X-Requested-With": "fetch"})
    assert r.status_code == 400

def test_predict_503_when_model_missing(client):
    reg(client); login(client)
    r = client.post("/predict", data={"image": (png(), "a.png")}, headers={"X-Requested-With": "fetch"})
    assert r.status_code == 503      # never a fake prediction

def test_user_isolation_and_flow(client, monkeypatch):
    import app as A
    # TEST DOUBLE ONLY: stands in for the CNN so DB/history/report logic can be tested without TensorFlow.
    monkeypatch.setattr(A, "classify", lambda img: ("Crack", 91.0, 0.91)); monkeypatch.setattr(A, "_model", object())
    reg(client); login(client)
    r = client.post("/predict", data={"image": (png(), "a.png")}, headers={"X-Requested-With": "fetch"})
    assert r.status_code == 200; aid = r.get_json()["id"]
    assert b"CRACK DETECTED" in client.get(f"/history/{aid}").data
    assert client.get(f"/report/{aid}?format=csv").status_code == 200
    assert client.get(f"/report/{aid}?format=pdf").data[:4] == b"%PDF"
    client.post("/logout"); reg(client, "b@test.com"); login(client, "b@test.com")
    assert client.get(f"/history/{aid}").status_code == 404
    assert client.get(f"/image/{aid}").status_code == 404
