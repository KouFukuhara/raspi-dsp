"""Minimal read-only localhost CamillaDSP diagnostic client."""
import base64
import hashlib
import json
import os
import socket
import struct

class Camilla:
    def __init__(self, port=1234):
        self.sock = socket.create_connection(('127.0.0.1', port), timeout=2)
        self.file = self.sock.makefile('rb')
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(f'GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n'.encode())
        try:
            status = self.file.readline()
            if b' 101 ' not in status:
                raise ConnectionError('WebSocket handshake rejected')
            headers = {}
            while True:
                line = self.file.readline()
                if line == b'\r\n':
                    break
                if not line:
                    raise ConnectionError('WebSocket handshake ended unexpectedly')
                name, value = line.split(b':', 1)
                headers[name.lower()] = value.strip()
            expected = base64.b64encode(hashlib.sha1((key+'258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest())
            if headers.get(b'sec-websocket-accept') != expected:
                raise ConnectionError('WebSocket handshake response invalid')
        except BaseException:
            self.close()
            raise

    def command(self, name):
        if name not in {'GetState', 'GetVolume', 'GetMute', 'GetClippedSamples', 'GetPlaybackSignalPeak', 'GetCaptureSignalPeak', 'GetConfigJson', 'GetProcessingLoad'}:
            raise ValueError('Read-only command required')
        return self._request(name, name)

    def validate_config(self, config):
        """Validate and normalize a configuration without changing the DSP."""
        result = self._request('ValidateConfigJson', {'ValidateConfigJson': json.dumps(config, allow_nan=False)})
        return json.loads(result)

    def _request(self, name, message):
        payload = json.dumps(message, allow_nan=False).encode()
        if len(payload) > 1024*1024:
            raise ValueError('WebSocket request too long')
        mask = os.urandom(4)
        size = len(payload)
        if size < 126:
            header = bytes([0x81, 0x80 | size])
        elif size <= 65535:
            header = bytes([0x81, 0x80 | 126]) + struct.pack('!H', size)
        else:
            header = bytes([0x81, 0x80 | 127]) + struct.pack('!Q', size)
        self.sock.sendall(header + mask + bytes(v ^ mask[i % 4] for i, v in enumerate(payload)))
        head = self.file.read(2)
        if len(head) != 2 or head[0] != 0x81 or head[1] & 0x80:
            raise ConnectionError('Unexpected WebSocket response')
        size = head[1] & 0x7f
        if size == 126:
            size = struct.unpack('!H', self.file.read(2))[0]
        elif size == 127:
            size = struct.unpack('!Q', self.file.read(8))[0]
        if size > 1024*1024:
            raise ValueError('WebSocket response too large')
        response = json.loads(self.file.read(size))[name]
        if response['result'] != 'Ok':
            raise ValueError(f'CamillaDSP command failed: {name}')
        return response.get('value')

    def close(self):
        self.file.close()
        self.sock.close()

