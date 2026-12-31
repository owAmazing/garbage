import socket
import sys

HOST = "192.168.1.1"
PORT = 6000

cmd = sys.argv[1] if len(sys.argv) > 1 else "P"

with socket.create_connection((HOST, PORT), timeout=5) as client:
    client.settimeout(10)
    client.sendall((cmd + "\n").encode())

    with client.makefile("rb") as stream:
        reply = stream.readline(64)

    print("Sent:", cmd)
    print("CT1 reply:", reply.decode().strip())
