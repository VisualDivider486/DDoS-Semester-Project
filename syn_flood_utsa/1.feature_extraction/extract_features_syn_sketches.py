"""Offline IPv4 Ethernet measurement replay. The full path is checked against saved columns."""
import math, struct
from collections import Counter, namedtuple
from statistics import median, pstdev

from sketches import FrequencySketch, HyperLogLog, estimate_entropy_from_sketch
from handshake import Handshakes
from cumulative_ablation import PATHS

IP=namedtuple('IP','src dst length')
TCP=namedtuple('TCP','sport dport seq ack flags')
Flags=namedtuple('Flags','S A R')
BITS=[Flags(bool(v&2),bool(v&16),bool(v&4)) for v in range(256)]
MODES=('exact','sketch','operation')
E=PATHS['E']
assert E==['syn_count','pkt_rate','completed_handshake_rate','unanswered_syn_count',
           'incomplete_handshakes','retransmitted_syn_rate']

class Window:
    def __init__(self,mode):
        self.mode=mode
        self.syns=self.n=self.expired=self.completed=self.unanswered=self.repeats=0
        if mode=='operation':
            return
        self.acks=self.replies=0
        self.sizes=[]
        self.times=[]
        if mode=='exact':
            self.sources=Counter()
            self.syn_sources=Counter()
            self.ports=set()
        else:
            self.card=[HyperLogLog(12,42,key) for key in ('ip','syn','port')]
            self.freq=[FrequencySketch(2048,4,128,42,key) for key in ('ip','syn')]

    def observe(self,t,ip,tcp,inbound,tracker):
        if inbound:
            self.n+=1
            if self.mode=='exact':
                self.sources[ip.src]+=1
            elif self.mode=='sketch':
                self.card[0].update(ip.src)
                self.freq[0].update(ip.src)
        if tcp is None:
            return
        f=tcp.flags
        if inbound and f.S and not f.A:
            self.syns+=1
            if self.mode!='operation':
                self.sizes.append(ip.length)
                self.times.append(t)
                if self.mode=='exact':
                    self.syn_sources[ip.src]+=1
                    self.ports.add(tcp.dport)
                else:
                    self.card[1].update(ip.src)
                    self.freq[1].update(ip.src)
                    self.card[2].update(struct.pack('!H',tcp.dport))
        elif self.mode!='operation':
            if inbound and f.A and not f.S:self.acks+=1
            elif not inbound and f.S and f.A:self.replies+=1
        tracker.observe(t,ip,tcp,inbound,self)

    def finish(self,size,tracker):
        core=[self.syns,self.n/size,self.completed/max(1,self.expired),self.unanswered,
              len(tracker.pending),self.repeats/max(1,self.syns)]
        if self.mode=='operation':
            return core
        def exact(counts):
            total=sum(counts.values())
            return len(counts),-sum((v/total)*math.log2(v/total) for v in counts.values())
        def approximate(i):
            if not self.freq[i].cms.total:return 0,0
            return self.card[i].estimate(),estimate_entropy_from_sketch(self.freq[i],self.card[i])
        if self.mode=='exact':
            n,h=exact(self.sources)
            ns,hs=exact(self.syn_sources)
            ports=len(self.ports)
        else:
            n,h=approximate(0)
            ns,hs=approximate(1)
            ports=self.card[2].estimate() if self.syns else 0
        gaps=[(b-a)*1000 for a,b in zip(self.times,self.times[1:])]
        return [core[0],self.syns/max(self.acks,1),n,h,core[1],self.syns/max(self.replies,1),
                core[2],core[3],ns,hs,ports,median(self.sizes) if self.sizes else 0,
                median(gaps) if gaps else 0,pstdev(gaps) if gaps else 0,core[4],core[5]]

def measure(events,size,duration,mode):
    window=Window(mode)
    tracker=Handshakes(3)
    end=size
    def close(at):
        tracker.expire(at,window,inclusive=False)
        return window.finish(size,tracker)
    for t,ip,tcp,inbound in events:
        while t>=end:
            yield close(end)
            window=Window(mode)
            end+=size
        tracker.expire(t,window)
        window.observe(t,ip,tcp,inbound,tracker)
    while end<=duration:
        yield close(end)
        window=Window(mode)
        end+=size

def decode(buf,hosts):
    if len(buf)<34:return
    off=14
    while buf[off-2:off] in (b'\x81\x00',b'\x88\xa8'):
        off+=4
    if buf[off-2:off]!=b'\x08\x00' or len(buf)<off+20:return
    src,dst=buf[off+12:off+16],buf[off+16:off+20]
    if dst not in hosts and src not in hosts:return
    ip=IP(src,dst,int.from_bytes(buf[off+2:off+4],'big'))
    tcp=None
    j=off+4*(buf[off]&15)
    if buf[off+9]==6 and not (int.from_bytes(buf[off+6:off+8],'big')&8191) and len(buf)>=j+20:
        tcp=TCP(*struct.unpack_from('!HHII',buf,j),BITS[buf[j+13]])
    return ip,tcp,dst in hosts
