"""Grid construction, packet selection and fixed wire format for cached routing."""
import hashlib, heapq, random, struct
from collections import deque

def grid(n):
    es=[]
    for r in range(n):
        for c in range(n):
            u=r*n+c
            if c+1<n: es.append((u,u+1))
            if r+1<n: es.append((u,u+n))
    return es

def reachable(n,es,opens):
    adj=[[] for _ in range(n*n)]
    for (u,v),p in zip(es,opens):
        if p: adj[u].append(v);adj[v].append(u)
    seen={0};q=deque([0])
    while q:
        u=q.popleft()
        if u==n*n-1:return True
        for v in adj[u]:
            if v not in seen:seen.add(v);q.append(v)
    return False

def decide(n,es,values,ids):
    known=set(ids)
    if reachable(n,es,[i in known and values[i] for i in range(len(es))]):return 'YES'
    if not reachable(n,es,[i not in known or values[i] for i in range(len(es))]):return 'NO'
    return 'UNKNOWN'

def generate_world(n,seed,gold,p):
    rng=random.Random(seed);es=grid(n)
    for attempt in range(1,100001):
        truth=[int(rng.random()<p) for _ in es]
        if ('YES' if reachable(n,es,truth) else 'NO')==gold:
            return truth,attempt
    raise RuntimeError('World generator rejection cap reached')

def priority(n,seed):
    es=grid(n)
    def key(i):
        a,b=es[i];ra,ca=divmod(a,n);rb,cb=divmod(b,n)
        return (abs(ra+rb-ca-cb),hashlib.sha256(f'{seed}:{n}:{i}'.encode()).digest(),i)
    return sorted(range(len(es)),key=key)

def morton(x,y):
    v=0
    for b in range(16):v|=((x>>b)&1)<<(2*b);v|=((y>>b)&1)<<(2*b+1)
    return v

def allocate(n,w,assignment,seed,block):
    es=grid(n)
    if assignment=='morton':
        order=sorted(range(len(es)),key=lambda i:(morton(es[i][0]//n+es[i][1]//n,es[i][0]%n+es[i][1]%n),i))
    else:
        order=list(range(len(es)));random.Random(seed+10000*block+n).shuffle(order)
    q,r=divmod(len(es),w);groups=[];pos=0
    for i in range(w):
        size=q+(i<r);groups.append(order[pos:pos+size]);pos+=size
    assert pos==len(es) and all(groups)
    return groups

def graph(w,shape):
    children={};next_id=w
    if shape=='star':children[w]=list(range(w));root=w
    elif shape=='balanced_binary':
        layer=list(range(w))
        while len(layer)>1:
            nxt=[]
            for j in range(0,len(layer),2):
                children[next_id]=layer[j:j+2];nxt.append(next_id);next_id+=1
            layer=nxt
        root=layer[0]
    elif shape=='modules8':
        assert w>=16 and w%8==0
        layer=[]
        for j in range(0,w,8):children[next_id]=list(range(j,j+8));layer.append(next_id);next_id+=1
        root=next_id;children[root]=layer
    elif shape=='binary_chain':
        prev=0
        for j in range(1,w):children[next_id]=[prev,j];prev=next_id;next_id+=1
        root=prev
    else:raise ValueError(shape)
    depths={i:0 for i in range(w)}
    for node,ch in children.items():
        assert len(ch)>=2 and len(set(ch))==len(ch)
        depths[node]=1+max(depths[x] for x in ch)
    return {'workers':w,'shape':shape,'root':root,'children':children,'agents':root+1,'thinkers':len(children),'edges':sum(map(len,children.values())),'depth':depths[root],'root_fanin':len(children[root])}

def traffic(g,groups,k):
    counts={i:min(k,len(xs)) for i,xs in enumerate(groups)};total=0;maximum=0
    for node,ch in g['children'].items():
        for c in ch:total+=4+5*counts[c]
        incoming=sum(counts[c] for c in ch);maximum=max(maximum,incoming)
        counts[node]=min(k,incoming)
    return total,maximum,sum(counts[c] for c in g['children'][g['root']])

def choose_cap(g,groups,ceiling,e):
    if traffic(g,groups,1)[0]>ceiling:return None
    lo,hi=1,e
    while lo<hi:
        mid=(lo+hi+1)//2
        if traffic(g,groups,mid)[0]<=ceiling:lo=mid
        else:hi=mid-1
    return lo

def route(g,groups,k,rank_order):
    rank={i:j for j,i in enumerate(rank_order)}
    packet={i:sorted(xs,key=rank.__getitem__)[:k] for i,xs in enumerate(groups)}
    origin={edge:i for i,xs in enumerate(groups) for edge in xs}
    nodes=[];total=0;max_in=0;max_packet=0
    for node,ch in g['children'].items():
        incoming=list(heapq.merge(*(packet[c] for c in ch),key=rank.__getitem__))
        assert len(incoming)==len(set(incoming))
        origins={origin[i] for i in incoming}
        assert len(ch)>=2 and all(packet[c] for c in ch) and len(origins)>=2
        for c in ch:
            size=4+5*len(packet[c]);total+=size;max_packet=max(max_packet,size)
        max_in=max(max_in,len(incoming))
        nodes.append([node,len(ch),len(incoming),len(origins)])
        packet[node]=incoming if node==g['root'] else incoming[:k]
    final=packet[g['root']]
    assert final[:k]==rank_order[:k]
    return {'packets':packet,'final':final,'origin':origin,'nodes':nodes,'total_bytes':total,'max_incoming_facts':max_in,'max_packet_bytes':max_packet}

def transcript_digest(g,r,values):
    h=hashlib.sha256();total=0
    for _,ch in g['children'].items():
        for sender in ch:
            ids=r['packets'][sender]
            b=bytearray(struct.pack('<HH',sender,len(ids)))
            for i in ids:b.extend(struct.pack('<HBH',i,values[i],r['origin'][i]))
            h.update(b);total+=len(b)
    assert total==r['total_bytes']
    return h.hexdigest()
