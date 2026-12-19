import zipfile,struct,zlib,subprocess
filename="SpiRob-R3.f3d"
z=zipfile.ZipFile(filename)
with open(filename,'rb') as f:
    for info in z.infolist():
        if info.compress_type==0: buf=z.read(info)
        else:
            assert info.compress_type==93
            f.seek(info.header_offset)
            data=f.read(30)
            l1,l2=struct.unpack_from('<HH',data,26)
            f.seek(l1+l2,1)
            buf=subprocess.run(['zstd','-qdc'],input=f.read(info.compress_size),stdout=subprocess.PIPE,check=True).stdout
        assert zlib.crc32(buf)==info.CRC and len(buf)==info.file_size
print("Validated",len(z.infolist()),"Fusion archive entries including zstd compressed data.")
