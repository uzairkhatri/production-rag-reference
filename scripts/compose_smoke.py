"""Exercise a disposable Compose project with generated credentials and isolated storage."""
import json
import os
from pathlib import Path
import secrets
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


def smoke(root):
    keys = {name: secrets.token_urlsafe(32) for name in ("north", "south")}
    keyfile = root / "keys.json"
    keyfile.write_text(json.dumps(keys))
    # Compose uses a file bind mount. Host directory is private, container UID is 10001.
    keyfile.chmod(0o444)
    env = dict(os.environ, RAG_TENANT_FILE=str(keyfile), OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="")
    project = "ragcheck" + secrets.token_hex(6)

    def compose(*args):
        subprocess.run(["docker", "compose", "-f", "compose.yaml", "-p", project, *args],
                       check=True, env=env)

    def post(path, tenant, payload):
        request = Request("http://127.0.0.1:8000/" + path, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json",
                                   "Authorization": "Bearer " + keys[tenant]})
        with urlopen(request, timeout=20) as response:
            return json.load(response)

    try:
        compose("up", "--wait", "--wait-timeout", "150", "--build")
        for tenant in keys:
            post("documents", tenant, dict(id="same", source=tenant, title="Archive",
                                            text=f"The archive is in the {tenant} warehouse."))
        compose("up", "--wait", "--wait-timeout", "150", "--force-recreate")
        for tenant in keys:
            answer = post("query", tenant, {"question": "Where is the archive?"})
            if (answer["answer"] != f"The archive is in the {tenant} warehouse."
                    or [c["source"] for c in answer["citations"]] != [tenant]):
                raise RuntimeError("Incorrect tenant result after container replacement")
        print("Verified both tenant responses after container replacement")
    finally:
        compose("down", "--volumes")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        smoke(Path(directory))
