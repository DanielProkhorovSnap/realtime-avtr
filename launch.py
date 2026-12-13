# /// script
# requires-python = ">=3.12"
# dependencies = ["modal==1.7.0"]
# ///
"""uv run --python 3.12 launch.py"""

import argparse
import json
import os
import secrets
import socket
import subprocess
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    file = HERE / name
    return file.read_text().strip() if file.exists() else ""


def configure(need_hf):
    token_id = os.getenv("MODAL_TOKEN_ID") or read("modal_token.txt")
    if token_id:
        if not token_id.startswith("ak-"):
            raise SystemExit("Expected a Modal token ID in modal_token.txt")
        if not os.getenv("MODAL_TOKEN_SECRET"):
            path = Path(os.getenv("MODAL_CONFIG_PATH", "~/.modal.toml")).expanduser()
            profiles = tomllib.loads(path.read_text()) if path.exists() else {}
            for entry in profiles.values():
                if (
                    isinstance(entry, dict)
                    and entry.get("token_id") == token_id
                    and entry.get("token_secret")
                ):
                    os.environ["MODAL_TOKEN_SECRET"] = entry["token_secret"]
                    break
            else:
                raise SystemExit(
                    "The Modal ID needs its matching secret. Run modal setup or set MODAL_TOKEN_SECRET."
                )
        os.environ["MODAL_TOKEN_ID"] = token_id
    if need_hf:
        hf = os.getenv("HF_TOKEN") or read("huggingface_token.txt")
        if not hf:
            raise SystemExit("Provide huggingface_token.txt or HF_TOKEN.")
        os.environ["HF_TOKEN"] = hf
    azure()
    os.environ.setdefault("AVTR_KEY", secrets.token_urlsafe(32))
    if len(os.environ["AVTR_KEY"]) < 24:
        raise SystemExit("Use a random AVTR_KEY with at least 24 characters.")


def az(*args):
    try:
        result = subprocess.run(
            ["az", *args, "-o", "json"], capture_output=True, text=True, check=True
        )
    except FileNotFoundError:
        raise SystemExit(
            "Install the Azure CLI or set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY."
        ) from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"az {' '.join(args[:3])} failed. Run az login.\n{error.stderr}") from None
    return json.loads(result.stdout)


def azure():
    """Find the Realtime deployment through the signed-in Azure CLI unless env vars set it."""
    deployment = os.environ.setdefault("AZURE_OPENAI_DEPLOYMENT", "gpt-realtime-2.1")
    if not (os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_API_KEY")):
        accounts = az(
            "cognitiveservices",
            "account",
            "list",
            "--query",
            "[?kind=='OpenAI' || kind=='AIServices']",
        )
        for account in accounts:
            names = ("--name", account["name"], "--resource-group", account["resourceGroup"])
            listed = az(
                "cognitiveservices", "account", "deployment", "list", *names, "--query", "[].name"
            )
            if deployment in listed:
                keys = az("cognitiveservices", "account", "keys", "list", *names)
                os.environ["AZURE_OPENAI_ENDPOINT"] = account["properties"]["endpoint"]
                os.environ["AZURE_OPENAI_API_KEY"] = keys["key1"]
                break
        else:
            raise SystemExit(f"No Azure OpenAI resource in this subscription deploys {deployment}.")
    host = os.environ["AZURE_OPENAI_ENDPOINT"].split("//")[-1].rstrip("/")
    print(f"Voice: Azure OpenAI deployment {deployment} on {host}.", flush=True)


def check_access():
    # HEAD only, no weight transfer and no token in the URL or output.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    targets = {
        "avaturn-live/avtr-1": "avatars_artifacts/reference_frames/maria.png",
        "digital-avatar/ditto-talkinghead": "ditto_onnx/face_mesh.onnx",
    }
    errors = []
    for repo, filename in targets.items():
        url = f"https://huggingface.co/{repo}"
        request = urllib.request.Request(
            f"{url}/resolve/main/{filename}",
            method="HEAD",
            headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]},
        )
        try:
            opener.open(request, timeout=15).close()
        except urllib.error.HTTPError as error:
            if error.code not in (301, 302, 303, 307, 308):
                errors.append(
                    f"{url} returned HTTP {error.code}. Check account access and token permissions."
                )
        except OSError:
            errors.append(f"Could not reach {url}. Check the network connection.")
    if errors:
        raise SystemExit("\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify model and Modal access without renting a GPU"
    )
    parser.add_argument(
        "--deploy-only", action="store_true", help="Reuse a previously prepared volume"
    )
    parser.add_argument("--rebuild", action="store_true", help="Recompile TensorRT engines")
    args = parser.parse_args()
    prepare = not args.deploy_only or args.check
    configure(prepare)
    print("Configured local credentials. No values printed.", flush=True)
    if prepare:
        check_access()
    try:
        socket.getaddrinfo("api.modal.com", 443)
    except OSError:
        raise SystemExit("Cannot reach api.modal.com from this network.") from None

    import modal

    import cloud

    if args.check:
        modal.Client.from_env().hello()
        print("Model repositories, Azure OpenAI and Modal are accessible.")
        return
    with modal.enable_output():
        if prepare:
            with cloud.setup.run():
                cloud.download.remote()
                cloud.build.remote(args.rebuild)
        cloud.app.deploy()
    url = modal.Function.from_name(cloud.app.name, "site").get_web_url()
    if not url:
        raise SystemExit("No site URL returned. Check the Modal dashboard.")
    from urllib.parse import quote

    print("Open this private call link. Anyone with it can start a billed session.")
    print(url.rstrip("/") + "/#key=" + quote(os.environ["AVTR_KEY"], safe=""))


if __name__ == "__main__":
    main()
