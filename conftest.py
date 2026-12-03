import os, sys, tempfile
os.environ["SKIP_MODEL_LOAD"] = "1"; os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["ADMIN_EMAIL"] = "admin@test.com"; os.environ["SECRET_KEY"] = "test"
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
from app import app as flask_app, db
@pytest.fixture()
def client():
    flask_app.config.update(TESTING=True, WTF_CSRF_ENABLED=False)
    with flask_app.app_context(): db.drop_all(); db.create_all()
    return flask_app.test_client()
