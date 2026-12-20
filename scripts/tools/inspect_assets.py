import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROMFS = ROOT / 'resources' / 'romfs_extracted'


def font_sections(b):
    assert b[:8] == b'TNOF1nfb'
    size, count = struct.unpack_from('<II', b, 8)
    assert size == len(b)
    pos = 32
    blocks = {}
    for _ in range(count):
        tag = b[pos:pos + 4][::-1]
        size = struct.unpack_from('<I', b, pos + 4)[0]
        assert 8 <= size <= len(b) - pos
        blocks.setdefault(tag, []).append(b[pos:pos + size])
        pos += size
    assert pos == len(b)
    return blocks


def yaz_decode(b):
    if b[:4] != b'Yaz0': return b
    size = struct.unpack_from('>I', b, 4)[0]
    out = bytearray(); p = 16
    while len(out) < size:
        flags = b[p]; p += 1
        for bit in range(8):
            if len(out) >= size: break
            if flags & (128 >> bit): out.append(b[p]); p += 1
            else:
                a,c = b[p:p+2]; p += 2
                distance = ((a & 15) << 8) + c + 1
                count = a >> 4
                if count == 0: count = b[p] + 18; p += 1
                else: count += 2
                assert distance <= len(out)
                for _ in range(count): out.append(out[-distance])
    assert len(out) == size
    return bytes(out)

def rarc(b):
    assert b[:4] == b'CRAR'
    base = struct.unpack_from('<I',b,8)[0]
    data = base + struct.unpack_from('<I', b,12)[0]
    n, entries = struct.unpack_from('<II', b,base+8)
    strings = base + struct.unpack_from('<I',b,base+20)[0]
    files = []
    for i in range(n):
        p = base+entries+i*24
        _fid, _h, name, _pad, flags, off, size = struct.unpack_from('<HHHBBII', b, p)
        name = b[strings+name:b.index(0,strings+name)].decode('ascii')
        if flags & 1: files.append((name,b[data+off:data+off+size],p,off))
    return files

def sections(b):
    endian = '<' if b[:8] == b'MESG1gmb' else '>'
    assert b[:8] in (b'MESG1gmb',b'MESGbmg1')
    size,n = struct.unpack_from(endian+'II',b,8)
    assert size == len(b), (size,len(b))
    result = {}; p = 32
    for _ in range(n):
        tag = b[p:p+4]; size=struct.unpack_from(endian+'I',b,p+4)[0]
        if endian == '<': tag=tag[::-1]
        assert size >= 8 and p+size <= len(b)
        result[tag] = b[p:p+size]; p += size
    assert p == len(b)
    return endian,result

def messages(b):
    e,s=sections(b); inf=s[b'INF1']; dat=s[b'DAT1'][8:]; mid=s[b'MID1']
    n,step=struct.unpack_from(e+'HH',inf,8)
    result=[]
    for i in range(n):
        p=16+i*step; off=struct.unpack_from(e+'I',inf,p)[0]
        raw=bytearray(); q=off
        while dat[q]:
            if dat[q]==26:
                count=dat[q+1]; assert count>=2
                raw.extend(dat[q:q+count]); q+=count
            else: raw.append(dat[q]); q+=1
        midval=struct.unpack_from(e+'I',mid,16+i*4)[0]
        result.append((midval,bytes(raw),inf[p+4:p+step]))
    return result
