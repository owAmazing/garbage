import socket
import serial
import time
import re

HOST = "192.168.1.1"
PORT = 6000
SERIAL_PORT = "COM4"
BAUD_RATE = 115200
PWM_MIN = 500
PWM_MAX = 2500


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def receive_command(conn):
    deadline = time.monotonic() + 3
    data = bytearray()
    while len(data) < 64:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("TCP receive timeout")
        conn.settimeout(min(remaining, 0.5))
        try:
            chunk = conn.recv(1)
        except socket.timeout:
            continue
        if not chunk:
            raise ValueError("TCP closed before newline")
        if chunk == b"\n":
            return bytes(data).rstrip(b"\r")
        data.extend(chunk)
    raise ValueError("Command too long")


def valid_command(data):
    return data == b"P" or (
        re.fullmatch(rb"S[0-3]:[0-9]{4}", data) is not None
        and PWM_MIN <= int(data[3:]) <= PWM_MAX
    )


def read_reply(ser):
    deadline = time.monotonic() + 3
    data = bytearray()
    while time.monotonic() < deadline and len(data) < 128:
        chunk = ser.read(1)
        if chunk == b"\n":
            return bytes(data).rstrip(b"\r")
        data.extend(chunk)
    raise TimeoutError(f"Serial reply incomplete: {bytes(data)!r}")


def transact(ser, data):
    log("[1] Clearing Serial input buffer")
    ser.reset_input_buffer()
    log(f"[2] Serial write: {data!r}")
    payload = data + b"\n"
    if ser.write(payload) != len(payload):
        raise serial.SerialException("Incomplete Serial write")
    log("[3] Waiting for CT1 reply")
    reply = read_reply(ser)
    log(f"[4] CT1 reply: {reply!r}")
    expected = b"PONG" if data == b"P" else b"DONE"
    if reply != expected:
        raise RuntimeError(f"Expected {expected!r}, received {reply!r}")
    return reply


def main():
    try:
        with serial.Serial(SERIAL_PORT, BAUD_RATE,
                           timeout=0.1, write_timeout=3) as ser:
            time.sleep(2)
            ser.reset_input_buffer()
            log(f"CT1 Serial connected: {SERIAL_PORT}")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
                server.bind((HOST, PORT))
                server.listen(4)
                server.settimeout(0.5)
                log(f"Server listening on {HOST}:{PORT}")
                log("Press Ctrl+C to terminate.")
                while True:
                    try:
                        conn, addr = server.accept()
                    except socket.timeout:
                        continue
                    with conn:
                        log(f"TCP connected: {addr}")
                        try:
                            data = receive_command(conn)
                        except (OSError, ValueError) as exc:
                            log(f"TCP receive error: {exc}")
                            continue
                        conn.settimeout(1)
                        log(f"Received from HiFive: {data!r}")
                        if not valid_command(data):
                            try:
                                conn.sendall(b"ERROR\n")
                            except OSError as exc:
                                log(f"TCP send error: {exc}")
                            continue
                        try:
                            reply = transact(ser, data)
                        except (serial.SerialException, OSError, RuntimeError) as exc:
                            log(f"STOP: CT1 transaction failed: {exc}")
                            try:
                                conn.sendall(b"TIMEOUT\n" if isinstance(exc, TimeoutError)
                                             else b"SERIAL ERROR\n")
                            except OSError:
                                pass
                            return 1
                        conn.sendall(reply + b"\n")
                        log("[5] Reply sent to HiFive")
    except KeyboardInterrupt:
        log("Ctrl+C detected.")
        return 0
    except (serial.SerialException, OSError) as exc:
        log(f"STOP: {exc}")
        return 1
    finally:
        log("CT1 Bridge terminated. COM and TCP released.")
        log("WARNING: existing PWM may remain active.")


if __name__ == "__main__":
    raise SystemExit(main())
