"""Run a command as root on this host, feeding the sudo password on stdin.

`sudo -S` reads the password from stdin; the caller's redirection has to apply
to sudo itself, so this keeps that plumbing in one place instead of in shell
pipelines where a trailing `< file` binds to the wrong process.

Usage: sudo_run.py <logfile> <command ...>
"""

import os
import subprocess
import sys

pw = os.environ["SUDOPW"]
log = sys.argv[1]
cmd = sys.argv[2:]

with open(log, "w") as out:
    rc = subprocess.run(
        ["sudo", "-S", "-p", ""] + cmd,
        input=pw + "\n",
        text=True,
        stdout=out,
        stderr=subprocess.STDOUT,
    ).returncode

print(f"rc={rc} log={log}")
sys.exit(rc)
