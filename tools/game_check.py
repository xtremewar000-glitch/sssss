import struct, zlib, sys, os
from unicorn import *
from unicorn.arm64_const import *
from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection
LIB=None   # set by game_check.py
BASE=0x40000000; STUB=0x70000000; RET=0x7ffe0000; HEAP=0x50000000; HEAPSZ=0x10000000; STK=0x60000000; STKSZ=0x800000; TLS=0x68000000
class Game:
    def __init__(s, files):
        s.files=files            # path-suffix -> real path
        s.log=[]
        s.fds={}; s.nextfd=10
        s.uc=uc=Uc(UC_ARCH_ARM64,UC_MODE_ARM)
        f=open(LIB,'rb'); s.data=f.read(); f.seek(0); elf=ELFFile(f)
        for seg in elf.iter_segments():
            if seg['p_type']!='PT_LOAD': continue
            va=seg['p_vaddr']; lo=BASE+(va&~0xfff); hi=(BASE+va+seg['p_memsz']+0xfff)&~0xfff
            try: uc.mem_map(lo,hi-lo)
            except UcError: pass
            uc.mem_write(BASE+va,s.data[seg['p_offset']:seg['p_offset']+seg['p_filesz']])
        uc.mem_map(HEAP,HEAPSZ); s.brk=HEAP+0x1000
        uc.mem_map(STK,STKSZ); uc.mem_map(TLS,0x10000); uc.mem_map(STUB,0x10000); uc.mem_map(RET,0x1000)
        uc.mem_write(TLS+0x28,struct.pack('<Q',0x1122334455667788))
        uc.reg_write(UC_ARM64_REG_TPIDR_EL0,TLS)
        uc.reg_write(UC_ARM64_REG_CPACR_EL1,3<<20)
        dynsym=elf.get_section_by_name('.dynsym'); s.stubs={}; s.names={}
        def sym_addr(i):
            sy=dynsym.get_symbol(i)
            if sy['st_shndx']!='SHN_UNDEF': return BASE+sy['st_value']
            n=sy.name
            if n not in s.stubs:
                a=STUB+16*len(s.stubs); s.stubs[n]=a; s.names[a]=n
            return s.stubs[n]
        for secname in ('.rela.dyn','.rela.plt'):
            sec=elf.get_section_by_name(secname)
            for r in sec.iter_relocations():
                t=r['r_info_type']; off=BASE+r['r_offset']
                if t==1027: uc.mem_write(off,struct.pack('<Q',BASE+r['r_addend']))          # RELATIVE
                elif t in (1025,1026,1024): 
                    i=r['r_info_sym']
                    if i: uc.mem_write(off,struct.pack('<Q',sym_addr(i)+(r['r_addend'] if t==257 or t==1025 else 0)))
        for a in s.names: uc.mem_write(a,b'\x1f\x20\x03\xd5')   # nop
        uc.hook_add(UC_HOOK_CODE,s.on_code,begin=STUB,end=STUB+0x10000)
        uc.hook_add(UC_HOOK_CODE,lambda u,a,sz,d:u.emu_stop(),begin=RET,end=RET+4)
    # ---- helpers
    def cstr(s,p):
        out=b''
        while True:
            c=bytes(s.uc.mem_read(p,1)); 
            if c==b'\0': return out
            out+=c; p+=1
    def malloc(s,n):
        a=(s.brk+15)&~15; s.brk=a+max(n,1)+16
        assert s.brk<HEAP+HEAPSZ,'heap exhausted'; return a
    def on_code(s,uc,addr,size,_):
        n=s.names[addr]; x=lambda i: uc.reg_read(UC_ARM64_REG_X0+i)
        ret=0
        if n=='malloc': ret=s.malloc(x(0))
        elif n=='calloc': ret=s.malloc(x(0)*x(1))
        elif n=='free': ret=0
        elif n in('memcpy','memmove','__memcpy_chk','__memmove_chk'): uc.mem_write(x(0),bytes(uc.mem_read(x(1),x(2)))); ret=x(0)
        elif n in('memset','__memset_chk'): uc.mem_write(x(0),bytes([x(1)&255])*x(2)); ret=x(0)
        elif n in('open','open64','__open_2'):
            p=s.cstr(x(0)).decode(); real=None
            for suf,rp in s.files.items():
                if p.endswith(suf): real=rp
            if real is None: ret=0xffffffffffffffff
            else: s.fds[s.nextfd]=open(real,'rb'); ret=s.nextfd; s.nextfd+=1
        elif n in('pread','pread64','__pread_chk','__pread64_chk'):
            f=s.fds[x(0)]; f.seek(x(3)); b=f.read(x(2)); uc.mem_write(x(1),b); ret=len(b)
        elif n in('fstat','fstat64'):
            f=s.fds[x(0)]; f.seek(0,2); uc.mem_write(x(1)+0x30,struct.pack('<Q',f.tell())); ret=0
        elif n=='close': ret=0
        elif n in('strlen','__strlen_chk'): ret=len(s.cstr(x(0)))
        elif n in('strchr','__strchr_chk','strrchr','__strrchr_chk'):
            st=s.cstr(x(0)); c=x(1)&255
            i=(st+b'\0').find(bytes([c])) if 'rchr' not in n else (st+b'\0').rfind(bytes([c]))
            ret=0 if i<0 else x(0)+i
        elif n=='strstr':
            h=s.cstr(x(0)); i=h.find(s.cstr(x(1))); ret=0 if i<0 else x(0)+i
        elif n=='memcmp':
            a=bytes(uc.mem_read(x(0),x(2))); b=bytes(uc.mem_read(x(1),x(2))); ret=0 if a==b else (1 if a>b else 0xffffffff)
        elif n=='strcmp':
            a=s.cstr(x(0)); b=s.cstr(x(1)); ret=0 if a==b else (1 if a>b else 0xffffffff)
        elif n=='__errno': ret=TLS+0x100
        elif n=='uncompress':
            s.log.append('zlib uncompress')
            src=bytes(uc.mem_read(x(2),x(3))); out=zlib.decompress(src); uc.mem_write(x(0),out); uc.mem_write(x(1),struct.pack('<Q',len(out))); ret=0
        elif n=='__stack_chk_fail': raise RuntimeError('stack check failed')
        else: raise RuntimeError('unhandled import '+n)
        uc.reg_write(UC_ARM64_REG_X0,ret & 0xffffffffffffffff); uc.reg_write(UC_ARM64_REG_PC,uc.reg_read(UC_ARM64_REG_X30))
    def call(s,fn,*args):
        uc=s.uc
        for i,a in enumerate(args): uc.reg_write(UC_ARM64_REG_X0+i,a)
        uc.reg_write(UC_ARM64_REG_SP,STK+STKSZ-0x1000); uc.reg_write(UC_ARM64_REG_X30,RET)
        uc.emu_start(BASE+fn,RET)
        return uc.reg_read(UC_ARM64_REG_X0)


# ---------------------------------------------------------------------------------------------------------------
# usage: python3 game_check.py <libwmmt.so> <pack.wpk> [pool] [--vs <reference.wpk3>]
# Runs the GAME's own WPKZ opener (0x77af7c) and block reader (0x77c774) from the Android library on an emulated
# ARM64 CPU (libc is replaced by Python), decodes the whole pack and compares it with wpkz.unpack() (or a reference).
# Addresses are for the libwmmt.so these were found in (BuildID 40fb53b7...); another build needs them re-found.
# needs: pip install unicorn pyelftools zstandard
if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2: sys.exit(__doc__ if __doc__ else "usage: game_check.py <libwmmt.so> <pack.wpk> [pool] [--vs ref.wpk3]")
    ref = None
    if "--vs" in a: i = a.index("--vs"); ref = a[i + 1]; del a[i:i + 2]
    LIB, PACK = a[0], a[1]; POOL = a[2] if len(a) > 2 else None
    files = {os.path.basename(PACK): PACK}
    if POOL: files["pool"] = POOL
    g = Game(files)
    path = b"/data/" + os.path.basename(PACK).encode() + b"\0"; pp = g.malloc(len(path)); g.uc.mem_write(pp, path)
    g.fds[3] = open(PACK, "rb"); out = g.malloc(8); g.uc.mem_write(out, bytes(8))
    r = g.call(0x77af7c, 3, pp, out) & 0xffffffff; obj = struct.unpack("<Q", bytes(g.uc.mem_read(out, 8)))[0]
    if r or not obj: sys.exit("the game's opener REJECTS this pack")
    total = struct.unpack("<Q", bytes(g.uc.mem_read(obj, 8)))[0]; print("game opener accepts it; logical size", total)
    dst = g.malloc(total)
    for off in range(0, total, 1 << 20):
        m = min(1 << 20, total - off)
        if g.call(0x77c774, obj, 3, dst + off, m, off) & 0xffffffff: sys.exit("the game's reader FAILED at offset %d" % off)
    game = bytes(g.uc.mem_read(dst, total)); print("game decoded all", total, "bytes")
    if ref: want = open(ref, "rb").read()
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        import wpkz; want = wpkz.unpack(PACK, POOL)
    print("matches", "the reference" if ref else "wpkz.unpack()", ":", game == want)
    sys.exit(0 if game == want else 1)
