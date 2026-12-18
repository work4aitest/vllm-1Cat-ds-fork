import os, subprocess, sys

pw = os.environ["SUDOPW"]
path = "/tmp/.omp-sudopw"
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
os.write(fd, (pw + "\n").encode())
os.close(fd)
print("written", oct(os.stat(path).st_mode & 0o777))
