"""Share one native receiver per subscribed stream on the Pi."""
from contextlib import ExitStack
import logging
import selectors
import signal
import socket
import time

from stream_mocap import address, publisher, same_user, settings


class Channel:
    def __init__(self, selector, kind, config):
        self.selector = selector
        self.kind = kind
        self.config = config
        self.clients = set()
        self.receiver = ExitStack()
        self.source = None
        self.retry = 0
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

    def forward(self, source):
        data = source.recv(262144)
        self.last = time.monotonic()
        for client in tuple(self.clients):
            try:
                client.send(data)
            except OSError:
                # A slow reader must reconnect and resume with fresh data.
                self.drop(client)

    def update(self):
        now = time.monotonic()
        if self.source is not None:
            if self.clients and self.process.poll() is None and now - self.last < 10:
                return
            if self.clients:
                logging.warning("%s receiver stopped or stalled, reconnecting", self.kind)
                self.retry = now + 1
            # NatNet may block waiting for a datagram. Do not delay pose delivery.
            self.process.kill()
            self.receiver.close()
            self.source = None
        if self.clients and now >= self.retry:
            cloud = self.kind == "cloud"
            interface = self.config["interface_ip"] if cloud else None
            self.source, self.process = self.receiver.enter_context(
                publisher(self.config["host"], natnet_interface=interface, cloud=cloud))
            self.selector.register(self.source, selectors.EVENT_READ, self.forward)
            self.receiver.callback(self.selector.unregister, self.source)
            self.last = now

    def close(self):
        self.receiver.close()
        for client in tuple(self.clients):
            self.drop(client)
        self.listener.close()


def main():
    config = settings()
    with selectors.DefaultSelector() as selector, ExitStack() as stack:
        channels = []
        for kind in ("poses", "cloud"):
            channel = Channel(selector, kind, config)
            stack.callback(channel.close)
            channels.append(channel)
        while True:
            for key, _ in selector.select(.25):
                key.data(key.fileobj)
            for channel in channels:
                channel.update()


if __name__ == "__main__":
    def shutdown(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    main()
