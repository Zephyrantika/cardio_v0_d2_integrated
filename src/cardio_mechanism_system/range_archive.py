"""Bounded, immutable HTTP range archives for public large-file subsets."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, ProxyHandler, build_opener


class RangeArchive(io.RawIOBase):
    """Seek over a pinned source, archiving and checking every fetched block."""

    def __init__(self, url: str, directory: Path, size: int, last_modified: str, *,
                 block_size: int = 1_048_576, maximum_bytes: int = 400_000_000,
                 offline: bool = False) -> None:
        self.url, self.directory, self.size = url, directory, size
        self.last_modified = last_modified
        self.block_size, self.maximum_bytes, self.offline = block_size, maximum_bytes, offline
        self.position = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        directory.mkdir(parents=True, exist_ok=True)
        identity = {'url': url, 'size': size, 'last_modified': last_modified, 'block_size': block_size}
        path = directory/'source_identity.json'
        if path.exists():
            if json.loads(path.read_text(encoding='utf-8')) != identity:
                raise ValueError('Source identity differs from archived ranges')
        else:
            if offline:
                raise ValueError('Missing offline source identity')
            with path.open('x', encoding='utf-8') as stream:
                json.dump(identity, stream, indent=2)
        self.archived_bytes = sum(path.stat().st_size for path in directory.glob('block_*.bin'))
        self.opener = build_opener(ProxyHandler({}))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        new = offset if whence == 0 else self.position+offset if whence == 1 else self.size+offset if whence == 2 else -1
        if new < 0:
            raise ValueError('Invalid seek')
        self.position = new
        return new

    def _block(self, number: int) -> bytes:
        if number in self.cache:
            self.cache.move_to_end(number)
            return self.cache[number]
        begin = number*self.block_size
        end = min(self.size, begin+self.block_size)-1
        path = self.directory/f'block_{number:08d}.bin'
        receipt = path.with_suffix('.json')
        if path.exists():
            record = json.loads(receipt.read_text(encoding='utf-8'))
            data = path.read_bytes()
            if record['begin'] != begin or record['end'] != end or hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError('Range receipt mismatch')
        else:
            if self.offline:
                raise FileNotFoundError('Unarchived byte range: '+str(number))
            if self.archived_bytes+end-begin+1 > self.maximum_bytes:
                raise ValueError('Bounded range acquisition budget exceeded')
            request = Request(self.url, headers={'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={begin}-{end}',
                                                 'If-Range': self.last_modified})
            with self.opener.open(request, timeout=30) as response:
                expected = f'bytes {begin}-{end}/{self.size}'
                if response.status != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError('Server did not honor exact pinned range')
                if response.headers.get('Last-Modified') != self.last_modified:
                    raise ValueError('Remote source changed')
                data = response.read(end-begin+2)
                if len(data) != end-begin+1:
                    raise ValueError('Truncated or oversized range')
            record = {'url': self.url, 'begin': begin, 'end': end, 'source_size': self.size,
                      'last_modified': self.last_modified, 'sha256': hashlib.sha256(data).hexdigest()}
            with path.open('xb') as stream:
                stream.write(data)
            with receipt.open('x', encoding='utf-8') as stream:
                json.dump(record, stream, indent=2)
            self.archived_bytes += len(data)
        self.cache[number] = data
        if len(self.cache) > 8:
            self.cache.popitem(last=False)
        return data

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            raise ValueError('Unbounded reads are forbidden')
        end = min(self.size, self.position+size)
        pieces = []
        while self.position < end:
            number, offset = divmod(self.position, self.block_size)
            block = self._block(number)
            count = min(len(block)-offset, end-self.position)
            pieces.append(block[offset:offset+count])
            self.position += count
        return b''.join(pieces)

    def readinto(self, buffer: bytearray) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)
