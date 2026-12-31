import cv2
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

HOST = "0.0.0.0"
PORT = 5000

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 15)

print("OpenCV:", cv2.__version__)
print("Camera initialized", flush=True)


class WebcamHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        if self.path == "/":
            html = """
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="utf-8">
                <title>SiFive Webcam</title>
            </head>
            <body style="background:#151515;
                         color:white;
                         text-align:center;
                         font-family:Arial;">
                <h2>SiFive HiFive Unmatched</h2>
                <p>Logitech C310 - Live Webcam</p>
                <img src="/video"
                     style="width:90%; max-width:800px;">
            </body>
            </html>
            """

            body = html.encode("utf-8")

            self.send_response(200)
            self.send_header(
                "Content-Type", "text/html; charset=utf-8"
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/video":
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "multipart/x-mixed-replace; boundary=frame"
            )
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            try:
                while True:
                    ret, frame = cap.read()

                    if not ret:
                        print("Camera read failed")
                        break

                    ok, encoded = cv2.imencode(
                        ".jpg",
                        frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 65]
                    )

                    if not ok:
                        continue

                    data = encoded.tobytes()

                    self.wfile.write(
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(data)}\r\n\r\n".encode()
                        + data
                        + b"\r\n"
                    )

                    self.wfile.flush()
                    time.sleep(0.1)

            except (BrokenPipeError, ConnectionResetError):
                print("Client disconnected")
            return

        self.send_error(404)


server = None

try:
    server = HTTPServer((HOST, PORT), WebcamHandler)
    print(f"Webcam server listening on port {PORT}", flush=True)
    server.serve_forever()

except KeyboardInterrupt:
    print("Stopping server")

finally:
    cap.release()
    if server is not None:
        server.server_close()
