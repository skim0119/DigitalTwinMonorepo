"""Share one NatNet unicast stream on the Pi."""
from contextlib import ExitStack
import logging
import selectors
import signal
import struct
import socket
import time

from natnet import Link, addresses
from stream_mocap import address, same_user, settings


class Channel:
    def __init__(self, selector, kind):
        self.selector = selector
        self.kind = kind
        self.clients = set()
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.listener.bind(address(kind))
        self.listener.listen()
        selector.register(self.listener, selectors.EVENT_READ, self.accept)

    def accept(self, listener):
        client, _ = listener.accept()
        if not same_user(client):
            client.close()
            return
        client.setblocking(False)
        self.clients.add(client)
        self.selector.register(client, selectors.EVENT_READ, self.drop)

    def drop(self, client):
        self.selector.unregister(client)
        self.clients.remove(client)
        client.close()

    def forward(self, data):
        for client in tuple(self.clients):
            try:
                client.send(data)
            except OSError:
                # A slow reader must reconnect and resume with fresh data.
                self.drop(client)

    def close(self):
        for client in tuple(self.clients):
            self.drop(client)
        self.selector.unregister(self.listener)
        self.listener.close()


class Receiver:
    def __init__(self, selector, host, poses, cloud):
        self.selector, self.host = selector, host
        self.poses, self.cloud = poses, cloud
        self.links = {}
        self.retry = {}
        self.active = self.sequence = None
        self.refresh = 0

    def stop(self, dev, failed=False):
        link = self.links.pop(dev)
        self.selector.unregister(link.sock)
        link.sock.close()
        if self.active == dev:
            self.active = None
        if failed:
            self.retry[dev] = time.monotonic() + 2
            logging.warning("NatNet unavailable on %s, retrying", dev)

    def receive(self, link):
        try:
            packet = link.receive()
        except BlockingIOError:
            return
        except (ValueError, OSError, struct.error) as exc:
            logging.warning("NatNet on %s: %s", link.dev, exc)
            self.stop(link.dev, failed=True)
            return
        if packet is None:
            return
        seq, poses, cloud = packet
        if link.dev == "wlan0" and self.active == "eth0":
            return
        if self.active and self.sequence is not None:
            delta = (seq - self.sequence) & 0xffffffff
            if delta == 0 or delta >= 2**31:
                return
        # Only advancing frames keep the path alive. A server frame-counter
        # reset will time out and reconnect with a fresh model description.
        link.last = time.monotonic()
        if self.active != link.dev:
            logging.warning("NatNet unicast receiving on %s (%s)", link.dev, link.ip)
            self.active = link.dev
        self.sequence = seq
        self.poses.forward(poses)
        self.cloud.forward(cloud)

    def update(self):
        if not (self.poses.clients or self.cloud.clients):
            self.close()
            return
        now = time.monotonic()
        if now >= self.refresh:
            self.ips = addresses()
            self.refresh = now + 1
        for dev, link in list(self.links.items()):
            if self.ips.get(dev) != link.ip or (dev == "wlan0" and self.active == "eth0"):
                self.stop(dev)
            elif now - (link.last or link.started) > (.3 if link.last else 1):
                self.stop(dev, failed=True)
            elif now >= link.beat:
                try:
                    link.send(10)
                    link.beat = now + .5
                except OSError:
                    self.stop(dev, failed=True)
        for dev in ("eth0", "wlan0"):
            if dev == "wlan0" and (self.active == "eth0" or
                                   (self.active is None and "eth0" in self.links)):
                continue
            if dev not in self.ips or dev in self.links or now < self.retry.get(dev, 0):
                continue
            try:
                link = Link(dev, self.ips[dev], self.host)
            except OSError as exc:
                logging.warning("Cannot open %s: %s", dev, exc)
                self.retry[dev] = now + 2
                continue
            self.links[dev] = link
            self.selector.register(link.sock, selectors.EVENT_READ,
                                   lambda sock, source=link: self.receive(source))

    def close(self):
        for dev in list(self.links):
            self.stop(dev)
        self.refresh = 0


def main():
    with selectors.DefaultSelector() as selector, ExitStack() as stack:
        poses = Channel(selector, "poses")
        stack.callback(poses.close)
        cloud = Channel(selector, "cloud")
        stack.callback(cloud.close)
        receiver = Receiver(selector, settings()["host"], poses, cloud)
        stack.callback(receiver.close)
        while True:
            for key, _ in selector.select(.05):
                key.data(key.fileobj)
            receiver.update()


if __name__ == "__main__":
    def shutdown(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    main()
