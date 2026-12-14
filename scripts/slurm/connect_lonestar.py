"""Open a Lonestar6 session using the local dotenv file and known SSH host keys."""

import argparse
import os
from pathlib import Path
import re
import shlex
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".local-deps"))
import paramiko

HOST = "ls6.tacc.utexas.edu"
PREFLIGHT = (
    'hostname; sinfo -p gpu-a100-dev,gpu-a100 -o "%P %a %l %D %G"; '
    'squeue -u "$USER" -o "%i %P %j %T %M %R"; '
    '/usr/local/etc/taccinfo; module -t avail python3 cuda 2>&1'
)
STAGE_HF = r'''
set -e
umask 077
directory="$HOME/.config/bias-detectors"
mkdir -p -- "$directory"
[[ -d "$directory" && ! -L "$directory" && -O "$directory" ]]
chmod 700 -- "$directory"
pending=$(mktemp "$directory/.hf-token.XXXXXX")
trap 'rm -f -- "$pending"' EXIT
cat > "$pending"
test -s "$pending"
chmod 600 -- "$pending"
mv -fT -- "$pending" "$directory/hf-token"
'''


def dotenv_values(allowed):
    values = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        if separator and key in allowed:
            values[key] = value.strip().strip("\"'")
    return values


def credentials():
    values = dotenv_values({"TACC_Password", "TACC_Token"})
    password = os.environ.get("TACC_Password") or values.get("TACC_Password")
    token = os.environ.get("TACC_Token") or values.get("TACC_Token", "")
    if not password or len(token) != 6 or not token.isascii() or not token.isdigit():
        raise SystemExit("A password and fresh six-digit code are required in .env.")
    return password, token


def connect(user):
    password, token = credentials()
    keys = paramiko.HostKeys(str(Path.home() / ".ssh" / "known_hosts"))
    known = keys.lookup(HOST)
    if not known:
        raise SystemExit(f"No trusted host key for {HOST} in OpenSSH known_hosts.")

    def respond(_title, _instructions, prompts):
        answers = []
        for prompt, _echo in prompts:
            label = prompt.casefold()
            if "token" in label or "verification code" in label or "passcode" in label:
                answers.append(token)
            elif "password" in label:
                answers.append(password)
            else:
                raise ValueError("TACC requested an unfamiliar authentication prompt.")
        return answers

    transport = paramiko.Transport((HOST, 22))
    try:
        options = transport.get_security_options()
        options.digests = ("hmac-sha2-512",)
        options.key_types = tuple(kind for kind in options.key_types if kind in known)
        transport.start_client(timeout=15)
        if not keys.check(HOST, transport.get_remote_server_key()):
            raise ValueError("Lonestar6 host key does not match OpenSSH known_hosts.")
        transport.auth_interactive(user, respond)
        transport.set_keepalive(30)
        return transport
    except BaseException:
        transport.close()
        raise


def run(transport, command):
    with transport.open_session() as channel:
        channel.set_combine_stderr(True)
        channel.exec_command(command)
        with channel.makefile("rb") as output:
            for line in output:
                print(line.decode("utf-8", errors="replace").rstrip("\r\n"), flush=True)
        return channel.recv_exit_status()


def stage_hf_token(transport):
    values = dotenv_values({"HF_TOKEN"})
    token = values.get("HF_TOKEN", "")
    if not re.fullmatch(r"hf_[A-Za-z0-9]+", token):
        raise ValueError("Set HF_TOKEN in the local .env file before staging it.")
    with transport.open_session() as channel:
        channel.exec_command(STAGE_HF)
        channel.sendall((token + "\n").encode("ascii"))
        channel.shutdown_write()
        status = channel.recv_exit_status()
    if status != 0:
        raise OSError(f"Lonestar6 credential installation failed with status {status}.")
    print("Installed the Hugging Face token in the private Lonestar6 project credential file.", flush=True)


def session(transport):
    for line in sys.stdin:
        parts = shlex.split(line, posix=True)
        if not parts:
            continue
        if parts == ["exit"]:
            break
        try:
            if parts[0] == "put" and len(parts) == 3:
                with paramiko.SFTPClient.from_transport(transport) as sftp:
                    sftp.put(parts[1], parts[2])
                print("Upload complete.", flush=True)
            elif parts[0] == "get" and len(parts) == 3:
                with paramiko.SFTPClient.from_transport(transport) as sftp:
                    sftp.get(parts[1], parts[2])
                print("Download complete.", flush=True)
            elif parts[0] == "run" and len(parts) == 2:
                print(f"Exit status {run(transport, parts[1])}", flush=True)
            elif parts == ["stage-hf"]:
                stage_hf_token(transport)
            else:
                print("Use run <quoted command>, put <local> <remote>, get <remote> <local>, stage-hf, or exit.", flush=True)
        except (OSError, ValueError, paramiko.SSHException) as error:
            print(f"{type(error).__name__}: {error}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--stage-hf-token", action="store_true")
    args = parser.parse_args()
    try:
        with connect(args.username) as transport:
            print("Authenticated to Lonestar6.", flush=True)
            if args.stage_hf_token:
                stage_hf_token(transport)
            status = run(transport, PREFLIGHT)
            if args.hold:
                session(transport)
            return status
    except paramiko.AuthenticationException:
        raise SystemExit("TACC rejected keyboard-interactive authentication. Verify the password and refresh the six-digit code in .env.") from None


if __name__ == "__main__":
    raise SystemExit(main())
