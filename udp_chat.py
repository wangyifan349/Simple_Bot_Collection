#!/usr/bin/env python3

import json
import os
import socket
import struct
import sys
import threading
import time


STUN_SERVERS = [
    ("stun.l.google.com", 19302),
    ("stun1.l.google.com", 19302),
    ("stun2.l.google.com", 19302),
]

BUFFER_SIZE = 65535
PROBE_INTERVAL = 0.3
PROBE_TIMEOUT = 15


def encode_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def send_json(sock, address, value):
    sock.sendto(encode_json(value), address)


def create_stun_request():
    transaction_id = os.urandom(12)

    packet = struct.pack(
        "!HHI12s",
        0x0001,
        0,
        0x2112A442,
        transaction_id,
    )

    return packet, transaction_id


def parse_stun_response(data, transaction_id):
    if len(data) < 20:
        return None

    message_type, message_length, magic_cookie = struct.unpack(
        "!HHI",
        data[:8],
    )

    if message_type != 0x0101:
        return None

    if magic_cookie != 0x2112A442:
        return None

    if data[8:20] != transaction_id:
        return None

    offset = 20
    end = min(len(data), 20 + message_length)

    while offset + 4 <= end:
        attribute_type, attribute_length = struct.unpack(
            "!HH",
            data[offset:offset + 4],
        )

        start = offset + 4
        finish = start + attribute_length

        if finish > end:
            break

        attribute = data[start:finish]

        if attribute_type == 0x0020 and len(attribute) >= 8:
            family = attribute[1]

            if family == 0x01:
                xor_port = struct.unpack("!H", attribute[2:4])[0]
                xor_ip = struct.unpack("!I", attribute[4:8])[0]

                port = xor_port ^ (0x2112A442 >> 16)
                ip_value = xor_ip ^ 0x2112A442
                ip = socket.inet_ntoa(struct.pack("!I", ip_value))

                return ip, port

        offset = (finish + 3) & ~3

    return None


def discover_public_address(sock):
    previous_timeout = sock.gettimeout()
    sock.settimeout(3)

    try:
        for stun_host, stun_port in STUN_SERVERS:
            try:
                stun_ip = socket.gethostbyname(stun_host)
                request, transaction_id = create_stun_request()

                sock.sendto(request, (stun_ip, stun_port))

                deadline = time.monotonic() + 3

                while time.monotonic() < deadline:
                    try:
                        data, _ = sock.recvfrom(BUFFER_SIZE)
                    except socket.timeout:
                        break

                    result = parse_stun_response(data, transaction_id)

                    if result:
                        return {
                            "ip": result[0],
                            "port": result[1],
                            "server": f"{stun_host}:{stun_port}",
                        }

            except OSError:
                continue

    finally:
        sock.settimeout(previous_timeout)

    raise RuntimeError("STUN discovery failed")


def get_local_addresses():
    addresses = set()

    try:
        hostname = socket.gethostname()

        for result in socket.getaddrinfo(
            hostname,
            None,
            socket.AF_INET,
            socket.SOCK_DGRAM,
        ):
            ip = result[4][0]

            if ip:
                addresses.add(ip)

    except socket.gaierror:
        pass

    addresses.add("127.0.0.1")
    return sorted(addresses)


def create_peer_info(peer_id, sock, public_info):
    local_ip, local_port = sock.getsockname()

    candidates = []

    for ip in get_local_addresses():
        candidates.append({
            "type": "local",
            "ip": ip,
            "port": local_port,
        })

    candidates.append({
        "type": "public",
        "ip": public_info["ip"],
        "port": public_info["port"],
    })

    unique_candidates = []
    seen = set()

    for candidate in candidates:
        key = (
            candidate["ip"],
            candidate["port"],
        )

        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)

    return {
        "protocol": "udp-direct-v1",
        "peer_id": peer_id,
        "local": {
            "ip": local_ip,
            "port": local_port,
            "interfaces": get_local_addresses(),
        },
        "public": {
            "ip": public_info["ip"],
            "port": public_info["port"],
        },
        "candidates": unique_candidates,
        "stun": public_info["server"],
        "created_at": int(time.time()),
    }


def parse_peer_info(text):
    info = json.loads(text)

    if info.get("protocol") != "udp-direct-v1":
        raise ValueError("Invalid protocol")

    candidates = []

    for candidate in info.get("candidates", []):
        ip = candidate.get("ip")
        port = candidate.get("port")

        if isinstance(ip, str) and isinstance(port, int):
            if 1 <= port <= 65535:
                candidates.append((ip, port))

    public = info.get("public")

    if isinstance(public, dict):
        ip = public.get("ip")
        port = public.get("port")

        if isinstance(ip, str) and isinstance(port, int):
            address = (ip, port)

            if address not in candidates:
                candidates.append(address)

    if not candidates:
        raise ValueError("No valid candidates")

    return info, candidates


class UdpChat:
    def __init__(self, role, port):
        self.role = role
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.5)

        self.running = True
        self.connected = threading.Event()
        self.remote_candidates = set()
        self.direct_address = None
        self.lock = threading.Lock()

    def set_candidates(self, candidates):
        with self.lock:
            self.remote_candidates.update(candidates)

    def get_candidates(self):
        with self.lock:
            return list(self.remote_candidates)

    def set_direct_address(self, address):
        with self.lock:
            self.direct_address = address

        if not self.connected.is_set():
            self.connected.set()
            print(
                f"\nDirect UDP connection established: "
                f"{address[0]}:{address[1]}"
            )
            print("> ", end="", flush=True)

    def get_direct_address(self):
        with self.lock:
            return self.direct_address

    def receive_loop(self):
        while self.running:
            try:
                data, address = self.sock.recvfrom(BUFFER_SIZE)
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                message = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            message_type = message.get("type")

            if message_type == "peer_info":
                peer = message.get("peer")

                if isinstance(peer, dict):
                    try:
                        _, candidates = parse_peer_info(
                            json.dumps(peer)
                        )
                        self.set_candidates(candidates)
                    except (ValueError, json.JSONDecodeError):
                        pass

                self.set_direct_address(address)

                send_json(self.sock, address, {
                    "type": "peer_info_ack",
                    "from": self.role,
                })

            elif message_type == "probe":
                self.set_direct_address(address)

                send_json(self.sock, address, {
                    "type": "probe_ack",
                    "from": self.role,
                })

            elif message_type == "probe_ack":
                self.set_direct_address(address)

            elif message_type == "peer_info_ack":
                self.set_direct_address(address)

            elif message_type == "data":
                sender = message.get("from", "peer")
                text = message.get("message", "")

                print(f"\n{sender}: {text}")
                print("> ", end="", flush=True)

    def probe_loop(self):
        deadline = time.monotonic() + PROBE_TIMEOUT

        while (
            self.running
            and not self.connected.is_set()
            and time.monotonic() < deadline
        ):
            for address in self.get_candidates():
                try:
                    send_json(self.sock, address, {
                        "type": "probe",
                        "from": self.role,
                    })
                except OSError:
                    pass

            time.sleep(PROBE_INTERVAL)

    def send_peer_info(self, peer_info):
        message = {
            "type": "peer_info",
            "peer": peer_info,
        }

        for address in self.get_candidates():
            try:
                send_json(self.sock, address, message)
            except OSError:
                pass

    def send_message(self, text):
        address = self.get_direct_address()

        if not address:
            print("Direct UDP connection is not ready")
            return

        try:
            send_json(self.sock, address, {
                "type": "data",
                "from": self.role,
                "message": text,
            })
        except OSError:
            pass

    def close(self):
        self.running = False

        try:
            self.sock.close()
        except OSError:
            pass


def input_loop(chat):
    while chat.running:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            text = "/quit"

        if text == "/quit":
            chat.close()
            return

        if text.strip():
            chat.send_message(text)


def run_first(port):
    chat = UdpChat("first", port)

    try:
        public_info = discover_public_address(chat.sock)
        peer_info = create_peer_info(
            "first",
            chat.sock,
            public_info,
        )

        print(json.dumps(
            peer_info,
            ensure_ascii=False,
            separators=(",", ":"),
        ), flush=True)

        print("Copy the single-line JSON above to the second peer")

        threading.Thread(
            target=chat.receive_loop,
            daemon=True,
        ).start()

        threading.Thread(
            target=input_loop,
            args=(chat,),
            daemon=True,
        ).start()

        while chat.running:
            time.sleep(1)

    finally:
        chat.close()


def run_second(port):
    print("Paste the first peer's single-line JSON:")
    offer_text = input().strip()

    _, first_candidates = parse_peer_info(offer_text)

    chat = UdpChat("second", port)
    chat.set_candidates(first_candidates)

    try:
        public_info = discover_public_address(chat.sock)
        second_info = create_peer_info(
            "second",
            chat.sock,
            public_info,
        )

        threading.Thread(
            target=chat.receive_loop,
            daemon=True,
        ).start()

        chat.send_peer_info(second_info)

        threading.Thread(
            target=chat.probe_loop,
            daemon=True,
        ).start()

        threading.Thread(
            target=input_loop,
            args=(chat,),
            daemon=True,
        ).start()

        while chat.running:
            time.sleep(1)

    finally:
        chat.close()


def main():
    if len(sys.argv) != 3:
        print("Usage:")
        print("  python udp_chat.py first 10001")
        print("  python udp_chat.py second 10002")
        sys.exit(1)

    role = sys.argv[1]
    port = int(sys.argv[2])

    if role == "first":
        run_first(port)
    elif role == "second":
        run_second(port)
    else:
        print("Role must be first or second")
        sys.exit(1)


if __name__ == "__main__":
    main()
