import struct,urllib.request,sys,collections
def get(url,a,b):
    r=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b}'}); q=urllib.request.urlopen(r,timeout=120); return q.read(), q.headers.get('Content-Range')
T=['F32','F16','Q4_0','Q4_1','','','Q5_0','Q5_1','Q8_0','Q8_1','Q2_K','Q3_K_S','Q3_K_M','Q3_K_L','Q4_K_S','Q4_K_M']
TT={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',30:'BF16'}
BPW={0:32,1:16,2:4.5,3:5,6:5.5,8:8.5,10:2.625,11:3.4375,12:4.5,13:5.5,14:6.5625,30:16}
def run(url):
    buf,cr=get(url,0,40_000_000); print(url.split('/')[-1],cr)
    p=4; ver,nt,nk=struct.unpack_from('<IQQ',buf,p); p+=20
    def s():
        nonlocal p
        n=struct.unpack_from('<Q',buf,p)[0]; p+=8; r=buf[p:p+n]; p+=n; return r.decode('utf8','replace')
    F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def val(t):
        nonlocal p
        if t==8: return s()
        if t==9:
            et,n=struct.unpack_from('<IQ',buf,p); p+=12
            if et==8:
                for _ in range(n): s()
                return f'[{n} strings]'
            z=struct.calcsize(F[et]); v=struct.unpack_from('<'+str(min(n,60))+F[et],buf,p); p+=z*n; return list(v) if n<=60 else f'[{n}] {v[:5]}'
        z=struct.calcsize(F[t]); v=struct.unpack_from('<'+F[t],buf,p)[0]; p+=z; return v
    for _ in range(nk):
        k=s(); t=struct.unpack_from('<I',buf,p)[0]; p+=4; v=val(t); print('  ',k,'=',str(v)[:160])
    C=collections.OrderedDict(); rows=[]; tot=collections.Counter()
    for _ in range(nt):
        n=s(); nd=struct.unpack_from('<I',buf,p)[0]; p+=4; d=struct.unpack_from(f'<{nd}Q',buf,p); p+=8*nd; t,o=struct.unpack_from('<IQ',buf,p); p+=12
        m=1
        for x in d: m*=x
        rows.append((n,d,TT.get(t,t),m)); tot[TT.get(t,t)]+=m*BPW.get(t,0)/8
    import re
    g=collections.OrderedDict()
    for n,d,t,m in rows: g.setdefault((re.sub(r'\.(\d+)\.','.N.',n),d),collections.Counter())[t]+=1
    for k,v in g.items(): print('  ',k,dict(v))
    print({k:round(v/1e9,2) for k,v in tot.items()}, sum(tot.values())/1e9)
    return rows
if __name__=='__main__':
    b='https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF/resolve/main/'
    for f in ['Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf','Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf','dflash-Muse-Glimmer-30B-Q4_K_M.gguf']:
        try: run(b+f)
        except Exception as e: print(f,repr(e))
