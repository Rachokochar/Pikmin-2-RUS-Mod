"""Switch BMG, RARC, Yaz0 and font texture helpers."""
import re
import struct
from PIL import Image
from inspect_assets import sections, rarc, yaz_decode

def align(n,a=32): return (n+a-1)//a*a

def yaz_encode(b):
    # A legal literal-only Yaz0 stream; no ambiguous third-party compressor.
    out=bytearray(b'Yaz0'+struct.pack('>I',len(b))+bytes(8))
    for p in range(0,len(b),8):out.append(255);out.extend(b[p:p+8])
    assert yaz_decode(out)==b
    return bytes(out)

def replace_archive(archive,replacements):
    files=rarc(archive)
    base=struct.unpack_from('<I',archive,8)[0]
    data_start=base+struct.unpack_from('<I',archive,12)[0]
    head=bytearray(archive[:data_start]);payload=bytearray()
    for name,old,entry,oldoff in files:
        b=replacements.get(name,old);off=len(payload)
        struct.pack_into('<II',head,entry+8,off,len(b))
        payload.extend(b);payload.extend(bytes(align(len(payload))-len(payload)))
    struct.pack_into('<I',head,4,len(head)+len(payload))
    # All the archives used here have MRAM-loaded files (flag 0x10).
    assert all(head[p+7]&0x10 for n,b,p,o in files)
    struct.pack_into('<III',head,16,len(payload),len(payload),0)
    result=bytes(head+payload)
    check={name:b for name,b,p,o in rarc(result)}
    for name,old,p,o in files:assert check[name]==replacements.get(name,old)
    return result

def decode_i8(src,width,height):
    assert len(src)==width*height
    out=bytearray(width*height)
    for y in range(height):
        for x in range(width):
            off=((y//4)*(width//8)+(x//8))*32+(y%4)*8+x%8
            out[y*width+x]=src[off]
    return Image.frombytes('L',(width,height),bytes(out))

def encode_i8(image):
    width,height=image.size;src=image.tobytes();out=bytearray(len(src))
    for y in range(height):
        for x in range(width):
            off=((y//4)*(width//8)+(x//8))*32+(y%4)*8+x%8
            out[off]=src[y*width+x]
    result=bytes(out)
    assert decode_i8(result,width,height).tobytes()==src
    return result

def glyph_box(index):
    sheet,index=divmod(index,81)
    row,col=divmod(index,9)
    return sheet,(col*28,row*28,col*28+28,row*28+28)

def encode_text(text):
    out=bytearray()
    for piece in re.split(r'(\{[0-9a-fA-F]+\})',text):
        if re.fullmatch(r'\{[0-9a-fA-F]+\}',piece):
            b=bytes.fromhex(piece[1:-1]);assert b[0]==26 and b[1]==len(b)
            out.extend(b)
        else:out.extend(piece.encode('cp1251'))
    return bytes(out)

def make_bmg(original,newtexts):
    e,s=sections(original);assert e=='<'
    inf=bytearray(s[b'INF1']);dat=bytearray(b'\0');cache={b'':0}
    n,step=struct.unpack_from('<HH',inf,8);assert n==len(newtexts)
    for i,text in enumerate(newtexts):
        raw=encode_text(text)
        if raw not in cache:cache[raw]=len(dat);dat.extend(raw+b'\0')
        struct.pack_into('<I',inf,16+i*step,cache[raw])
    datsec=b'1TAD'+struct.pack('<I',align(len(dat)+8))+bytes(dat)
    datsec+=bytes(align(len(datsec))-len(datsec))
    body=bytes(inf)+datsec+s[b'MID1']
    header=bytearray(original[:32]);struct.pack_into('<I',header,8,len(body)+32)
    result=bytes(header)+body
    assert sections(result)[1][b'MID1']==s[b'MID1']
    return result
