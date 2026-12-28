"""Restricted reader for the MTEF 5 records encountered in the Hunan papers.
The original OLE streams stay in the source file. Unknown layouts fail closed.
"""
import re

def group(s):
    return s if len(s)==1 or s.isdigit() or (s.startswith('(') and s.endswith(')') and s.count('(')==1) else '('+s+')'

def index(s, raised):
    if not s:return ''
    if re.fullmatch(r"[-+0-9]+",s):
        return s.translate(str.maketrans("0123456789-+","⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺" if raised else "₀₁₂₃₄₅₆₇₈₉₋₊"))
    return ("^" if raised else "_")+group(s)

class MTEF:
    def __init__(self,b):
        if b[0]!=5:raise ValueError("version")
        self.b=b
        self.i=re.search(rb'\x0a(?:\x01[\x00\x02]|\x10\x04)',b[170:]).start()+170
    def get(self,n=1):
        j=self.i
        self.i+=n
        return int.from_bytes(self.b[j:self.i],"little")
    def parse(self,depth=0):
        if depth>40:raise ValueError("nesting")
        parts=[]
        while self.i<len(self.b):
            t=self.get()
            if not t:return parts
            if t in (10,11,12,13,14):continue
            if t==8:self.get(2);continue
            if t==9 and self.b[self.i]==101:self.get(3);continue
            if t==15:self.get();continue
            if t==16:
                opt=self.get()
                self.get(8 if opt&1 else 6)
                if opt&4:self.i=self.b.index(0,self.i)+1
                continue
            if t==17:
                self.get()
                self.i=self.b.index(0,self.i)+1
                continue
            opt=self.get()
            if opt&8 and t in (1,2,3,4,5):
                if self.get(2)==0x8080:self.get(4)
            if t==1:
                if opt&2:
                    self.get(2)
                    if self.b[self.i-2]==1:self.get(2)
                if opt&4:raise ValueError("ruler")
                s="" if opt&1 else "".join(self.parse(depth+1))
            elif t==2:
                family=self.get()
                ch=self.get(2) if not opt&32 else 0
                alt=self.get() if opt&4 else self.get(2) if opt&16 else 0
                if family==150:continue
                s=chr(ch or alt)
                if opt&1:
                    if self.get(4)!=0x00050006:raise ValueError('embellishment')
                    s+="′"
            elif t==5:
                self.get(3)
                nr,nc=self.get(),self.get()
                self.get((nr+4)//4+(nc+4)//4)
                a=self.parse(depth+1)
                if len(a)!=nr*nc:raise ValueError("cells")
                s="；".join("".join(a[k:k+nc]) for k in range(0,len(a),nc))
            elif t==4:
                self.get(2)
                s="；".join(self.parse(depth+1))
            elif t==3:
                typ,var=self.get(),self.get()
                if var&128:self.get()
                self.get()
                a=self.parse(depth+1)
                s=self.template(typ,var,a)
            else:raise ValueError(f'record {t}')
            parts.append(s)
        raise ValueError("missing end")
    def template(self,t,v,a):
        if t in [0,1,2,3,4]:
            l,r=["⟨⟩","()","{}","[]","||"][t]
            return (l if v&1 else '')+a[0]+(r if v&2 else '')
        if t==10:return "√"+group(a[0]) if not a[1] else "root("+a[1]+","+a[0]+")"
        if t==11:return group(a[0])+"/"+group(a[1])
        if t in (27,28,29):return index(a[0],False)+index(a[1],True)
        if t==34:return "弧"+a[0]
        raise ValueError(f"template {t}")
    def text(self):
        s="".join(self.parse()).replace("−","-").replace("∕","/")
        if not s or self.i!=len(self.b):raise ValueError('extra data')
        return s.replace("\uef02"," ").replace("\uef05"," ")
