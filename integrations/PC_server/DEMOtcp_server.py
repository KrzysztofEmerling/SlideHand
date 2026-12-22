import socket
import time

HOST = "10.207.65.104"
PORT = 5000

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)

    print(f"TCP server listening on port {PORT}")
    print("Waiting for ESP32...")

    while True:
        conn, addr = server.accept()

        with conn:
            print(f"ESP32 connected from {addr[0]}:{addr[1]}")

            buffer = b""
            message_count = 0
            interval_start = time.perf_counter()

            while True:
                data = conn.recv(4096)

                if not data:
                    print("ESP32 disconnected")
                    break

                buffer += data

                # Count complete newline-terminated messages
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    message_count += 1

                # Report frequency every second
                now = time.perf_counter()
                elapsed = now - interval_start

                if elapsed >= 1.0:
                    frequency = message_count / elapsed
                    print(f"Message frequency: {frequency:.2f} Hz")

                    message_count = 0
                    interval_start = now
